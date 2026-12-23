"""Qwen policy with trainable FP32 low-rank updates."""

import json
import os
from contextlib import contextmanager
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "experiment.json").read_text())
BASE = Path(os.environ.get("QWEN_DIR", ROOT / "models/Qwen3.5-0.8B"))
MODEL_ID, REVISION = CFG["policy"], CFG["revision"]


def render(tokenizer, messages):
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


RANK, ALPHA = CFG["lora_rank"], CFG["lora_alpha"]


class Delta(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.down = torch.nn.Linear(base.in_features, RANK, bias=False, device=base.weight.device)
        self.up = torch.nn.Linear(RANK, base.out_features, bias=False, device=base.weight.device)
        torch.nn.init.zeros_(self.up.weight)
        self.enabled = True

    def forward(self, x):
        z = self.base(x)
        if self.enabled:
            z = z + (self.up(self.down(x.float())) * (ALPHA / RANK)).to(z.dtype)
        return z


def attach_adapters(layers):
    assert CFG["lora_dropout"] == 0
    adapters = {}
    for name, layer in list(layers.named_modules()):
        if name.split(".")[-1] not in CFG["target_modules"]:
            continue
        parent, attr = name.rsplit(".", 1)
        adapters[name] = Delta(layer)
        setattr(layers.get_submodule(parent), attr, adapters[name])
    assert len(adapters) == 96
    return adapters


def adapter_parameters(adapters):
    return {f"{k}.{m}": getattr(v, m).weight for k, v in adapters.items() for m in ["up", "down"]}


@contextmanager
def without_adapters(adapters):
    try:
        for a in adapters.values():
            a.enabled = False
        yield
    finally:
        for a in adapters.values():
            a.enabled = True


def load_policy(arm):
    method, _ = CFG["arms"][arm]
    assert (MODEL_ID, REVISION, RANK, ALPHA) == tuple(
        CFG[k] for k in ("policy", "revision", "lora_rank", "lora_alpha")
    )
    assert not CFG["thinking"]
    torch.manual_seed(CFG["seed"])
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True, padding_side="left")
    dtype = getattr(torch, CFG["compute_dtype"])
    if CFG["quantization"] is not None or dtype != torch.bfloat16:
        raise ValueError("Both policy modes require unquantized BF16 weights")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 support required")
    actor = (
        Qwen3_5ForConditionalGeneration.from_pretrained(
            BASE, local_files_only=True, dtype=dtype, attn_implementation="sdpa"
        )
        .to("cuda:0")
        .eval()
    )
    actor.requires_grad_(False)
    if getattr(actor, "is_quantized", False) or any(p.dtype != dtype for p in actor.parameters()):
        raise RuntimeError("Unexpected policy base precision")
    eos = actor.generation_config.eos_token_id
    actor.generation_config.eos_token_id = sorted(
        set((eos if isinstance(eos, list) else [eos]) + [tok.eos_token_id])
    )
    layers = actor.model.language_model.layers
    adapters = {}
    if method == "grpo":
        torch.manual_seed(CFG["seed"])
        adapters = attach_adapters(layers)
        actor.model.language_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    elif method != "base":
        raise ValueError(method)
    return actor, tok, adapters, adapter_parameters(adapters)
