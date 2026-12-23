"""Sampling, reference log probabilities and the single-update GRPO loss."""

import numpy as np
from policy import CFG, torch, without_adapters
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

G = CFG["grpo"]
torch.set_num_threads(4)


def mem():
    return round(torch.cuda.max_memory_allocated() / 2**20)


@torch.inference_mode()
def generate(actor, tok, p, n, seed, cap=None):
    actor.eval()
    ends = actor.generation_config.eos_token_id
    torch.manual_seed(seed)
    ids = torch.tensor([p], device="cuda")
    sampling = n > 1
    options = (
        {"temperature": G["temperature"], "top_p": G["top_p"], "top_k": G["top_k"]}
        if sampling
        else {"temperature": None, "top_p": None, "top_k": None}
    )
    assert len(p) + G["max_completion"] <= actor.config.text_config.max_position_embeddings
    z = actor.generate(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        num_return_sequences=n,
        do_sample=sampling,
        **options,
        max_new_tokens=cap or G["max_completion"],
        use_cache=True,
        repetition_penalty=1.0,
        pad_token_id=tok.pad_token_id,
        eos_token_id=ends,
    )
    ans = []
    for row in z[:, len(p) :].tolist():
        end = next((i + 1 for i, v in enumerate(row) if v in ends), len(row))
        ans.append(row[:end])
    return ans


def answers(tok, ys):
    return [tok.decode(y, skip_special_tokens=True).strip() for y in ys]


def logp(actor, ids, mask, n):
    h = actor.model.language_model(
        input_ids=ids, attention_mask=mask, use_cache=False
    ).last_hidden_state[:, n - 1 : -1]

    def head(a, b):
        return -F.cross_entropy(actor.lm_head(a).float().transpose(1, 2), b, reduction="none")

    return torch.cat(
        [
            checkpoint(head, a, b, use_reentrant=False) if torch.is_grad_enabled() else head(a, b)
            for a, b in zip(h.split(64, 1), ids[:, n:].split(64, 1))
        ],
        1,
    )


def update_one(actor, tok, ads, x, rewards, count, *, token_budget=4096, max_replies=4):
    p = x["p"]
    n = len(p)
    ys = x["ys"]
    v = np.asarray(rewards, dtype="float64")
    assert len(v) == len(ys) and np.isfinite(v).all()
    std = float(v.std())
    adv = (v - v.mean()) / std if std > 1e-10 else np.zeros_like(v)
    stats = []
    # Accumulate exact mean over replies, irrespective of padding or last partial prompt batch.
    micro = max(1, min(max_replies, token_budget // (n + max(map(len, ys)))))
    for j in range(0, len(ys), micro):
        replies = ys[j : j + micro]
        ids = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(p + y) for y in replies], batch_first=True, padding_value=tok.pad_token_id
        ).cuda()
        mask = (
            torch.arange(ids.shape[1], device="cuda")[None, :]
            < torch.tensor([n + len(y) for y in replies], device="cuda")[:, None]
        ).long()
        valid = mask[:, n:]
        actor.eval()
        with torch.no_grad(), without_adapters(ads):
            ref = logp(actor, ids, mask, n)
        actor.train()
        lp = logp(actor, ids, mask, n)
        # Single on-policy update per batch. No optimizer step between sampling and gradient accumulation.
        ratio = (lp - lp.detach()).exp()
        a = torch.as_tensor(adv[j : j + micro], dtype=torch.float32, device="cuda")[:, None]
        clip = ratio.clamp(1 - G["clip"], 1 + G["clip"])
        delta = ref - lp
        kl = torch.expm1(delta) - delta
        obj = -torch.minimum(a * ratio, a * clip) + G["kl"] * kl
        loss = ((obj * valid).sum(1) / valid.sum(1)).sum() / (count * len(ys))
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite loss")
        loss.backward()
        stats.extend(((kl.detach() * valid).sum(1) / valid.sum(1)).cpu().tolist())
    return {
        "kl": float(np.mean(stats)),
        "std": std,
        "reward": float(v.mean()),
        "tokens": sum(map(len, ys)),
        "capped": sum(len(y) == G["max_completion"] for y in ys),
    }


def restore(w, weights):
    assert w.keys() == weights.keys()
    with torch.no_grad():
        for k, p in w.items():
            p.copy_(weights[k])
