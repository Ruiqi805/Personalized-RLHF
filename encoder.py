"""Extract last-token features with the frozen reward backbone."""

import math
from functools import cache

import torch
from policy import BASE
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
from transformers.integrations.sdpa_attention import repeat_kv, sdpa_attention_forward
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    l2norm,
)

DIM = 32
LONG_SEQUENCE = 4096


def bounded_sdpa(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    if query.shape[-2] <= LONG_SEQUENCE:
        return sdpa_attention_forward(
            module, query, key, value, attention_mask, dropout, scaling, **kwargs
        )
    # PyTorch's memory-efficient backend expects the same number of Q and KV heads.
    # Explicit repetition retains Qwen's grouped-query attention without using the
    # math backend, which materializes the quadratic FP32 attention matrix.
    key = repeat_kv(key, module.num_key_value_groups)
    value = repeat_kv(value, module.num_key_value_groups)
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        result = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=dropout,
            scale=scaling,
            is_causal=attention_mask is None,
        )
    return result.transpose(1, 2).contiguous(), None


def chunk_delta_rule(
    query,
    key,
    value,
    g,
    beta,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    cu_seqlens=None,
):
    """PyTorch fallback using a triangular solve for each chunk's delta recurrence."""
    if cu_seqlens is not None:
        raise ValueError("The fallback expects padded inputs")
    dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query, key = (l2norm(x, dim=-1, eps=1e-6) for x in (query, key))
    query, key, value, beta, g = (
        x.transpose(1, 2).contiguous().float() for x in (query, key, value, beta, g)
    )
    batch, heads, length, width = key.shape
    value_width = value.shape[-1]
    size = 64
    pad = (-length) % size

    def chunks(x):
        return F.pad(x, (0, 0, 0, pad)).reshape(batch, heads, -1, size, x.shape[-1])

    query, key, value = (chunks(x) for x in (query / math.sqrt(width), key, value))
    beta = F.pad(beta, (0, pad)).reshape(batch, heads, -1, size, 1)
    g = F.pad(g, (0, pad)).reshape(batch, heads, -1, size).cumsum(-1)
    decay = (g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().tril()
    key_beta = key * beta
    lower = ((key_beta @ key.transpose(-1, -2)) * decay).tril(-1)
    rhs = torch.cat((value * beta, key_beta * g.exp().unsqueeze(-1)), dim=-1)
    solved = torch.linalg.solve_triangular(lower, rhs, upper=False, unitriangular=True)
    value, accumulated_key = solved.split((value_width, width), dim=-1)
    state = (
        key.new_zeros((batch, heads, width, value_width))
        if initial_state is None
        else initial_state.float()
    )
    output = []
    for i in range(query.shape[2]):
        q, k, time = query[:, :, i], key[:, :, i], g[:, :, i]
        new_value = value[:, :, i] - accumulated_key[:, :, i] @ state
        scores = (q @ k.transpose(-1, -2)) * decay[:, :, i]
        output.append((q * time.exp().unsqueeze(-1)) @ state + scores @ new_value)
        last_time = time[..., -1:]
        state = (
            state * last_time.exp().unsqueeze(-1)
            + (k * (last_time - time).exp().unsqueeze(-1)).transpose(-1, -2) @ new_value
        )
    result = torch.cat(output, dim=2)[:, :, :length].transpose(1, 2).contiguous().to(dtype)
    return result, state if output_final_state else None


class RewardFeatures(nn.Module):
    def __init__(self, backbone, pad_token, users=1):
        super().__init__()
        self.backbone = backbone
        self.pad_token = pad_token
        self.projection = nn.Linear(backbone.config.hidden_size, DIM, bias=False)

    def last_token_hidden(self, rows):
        device = self.projection.weight.device
        lengths = torch.tensor([len(row) for row in rows], device=device)
        ids = nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=self.pad_token).to(
            device
        )
        attention_mask = torch.arange(ids.shape[1], device=device) < lengths[:, None]
        hidden = self.backbone(
            ids, attention_mask=attention_mask, use_cache=False
        ).last_hidden_state
        return hidden[torch.arange(len(rows), device=device), lengths - 1].float()

    def forward(self, rows):
        return self.projection(self.last_token_hidden(rows))


def features_for(model, rows, ids, token_budget):
    features = []
    start = 0
    while start < len(ids):
        count = max(1, min(8, token_budget // len(rows[ids[start]])))
        features.append(model([rows[i] for i in ids[start : start + count]]))
        start += count
    return torch.cat(features)


def encode(tokenizer, texts):
    @cache
    def prompt_tokens(context):
        messages = [{"role": role, "content": content} for role, content in context]
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return tokenizer.encode(rendered, add_special_tokens=False, verbose=False)

    return [
        torch.tensor(
            prompt_tokens(context)
            + tokenizer.encode(answer, add_special_tokens=False, verbose=False)
            + [tokenizer.eos_token_id]
        )
        for context, answer in texts
    ]


def make_model(base_path, users):
    ALL_ATTENTION_FUNCTIONS.register("sdpa", bounded_sdpa)
    tokenizer = AutoTokenizer.from_pretrained(base_path, local_files_only=True)
    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        base_path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    backbone = base.model.language_model
    del base
    for layer in backbone.layers:
        if hasattr(layer, "linear_attn"):
            layer.linear_attn.chunk_gated_delta_rule = chunk_delta_rule
    backbone.requires_grad_(False).eval()
    return RewardFeatures(backbone, tokenizer.pad_token_id, users), tokenizer


def load_frozen_map(rm):
    model, tok = make_model(BASE, 1)
    with torch.no_grad():
        model.projection.weight.copy_(torch.from_numpy(rm.projection))
    return model.requires_grad_(False).cuda().eval(), tok
