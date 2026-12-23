"""Static single-token replay for the frozen-per-step Qwen3.5 LoRA policy."""

import time
from types import SimpleNamespace

import torch
from torch.nn import functional as F


class Buffers:
    def __init__(self, batch, limit, cache, pos):
        self.pos = pos
        self.layers = []
        for layer in cache.layers:
            if hasattr(layer, "conv_states"):
                state = SimpleNamespace()
                for name in ("conv_states", "recurrent_states"):
                    t = getattr(layer, name)
                    setattr(state, name, t.new_zeros(batch, *t.shape[1:]))
            else:
                t = layer.keys
                state = SimpleNamespace(
                    keys=t.new_zeros(batch, t.size(1), limit, t.size(-1)),
                    values=t.new_zeros(batch, t.size(1), limit, t.size(-1)),
                )
            self.layers.append(state)

    def put(self, sl, cache):
        for dst, src in zip(self.layers, cache.layers):
            if hasattr(dst, "keys"):
                n = src.keys.shape[2]
                dst.keys[sl, :, :n].copy_(src.keys)
                dst.values[sl, :, :n].copy_(src.values)
            else:
                dst.conv_states[sl].copy_(src.conv_states)
                dst.recurrent_states[sl].copy_(src.recurrent_states)

    def has_previous_state(self, *args):
        return True

    def update_recurrent_state(self, state, idx):
        return self.layers[idx].recurrent_states.copy_(state)

    def update(self, k, v, idx):
        out = self.layers[idx]
        index = self.pos[:, None, :, None].expand_as(k)
        out.keys.scatter_(2, index, k)
        out.values.scatter_(2, index, v)
        return out.keys, out.values


def grouped_attention(module, q, k, v, attention_mask, scaling=None, **kwargs):
    # Equivalent to expanding each KV head to its group, without copying the long cache.
    b, h, _, d = q.shape
    y = F.scaled_dot_product_attention(
        q.reshape(b, k.shape[1], -1, d),
        k,
        v,
        attn_mask=attention_mask,
        is_causal=False,
        dropout_p=0.0,
        scale=scaling,
    )
    return y.reshape(b, h, 1, d).transpose(1, 2).contiguous(), None


class Replay:
    @torch.inference_mode()
    def __init__(self, actor, batch, limit=6144):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        self.actor = actor.eval()
        self.m = actor.model.language_model
        self.limit = limit
        self.batch = batch
        self.id = torch.zeros((batch, 1), device="cuda", dtype=torch.long)
        self.pos = torch.zeros_like(self.id)
        self.arange = torch.arange(limit, device="cuda")
        _, seed = self.prefill([10, 20, 30])
        self.cache = Buffers(batch, limit, seed, self.pos)
        self.cache.put(slice(None), seed)
        self.pos.fill_(3)
        self.graph = torch.cuda.CUDAGraph()
        configs = {
            id(l.self_attn.config): l.self_attn.config
            for l in self.m.layers
            if hasattr(l, "self_attn")
        }
        implementations = {i: c._attn_implementation for i, c in configs.items()}
        ALL_ATTENTION_FUNCTIONS.register("prism_replay", grouped_attention)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        try:
            for config in configs.values():
                config._attn_implementation = "prism_replay"
            with torch.cuda.stream(side):
                for _ in range(3):
                    self.forward()
            torch.cuda.current_stream().wait_stream(side)
            with torch.cuda.graph(self.graph, stream=side):
                self.logits = self.forward()
        finally:
            for i, c in configs.items():
                c._attn_implementation = implementations[i]
        torch.cuda.synchronize()

    def forward(self):
        x = self.m.embed_tokens(self.id)
        emb = self.m.rotary_emb(x, self.pos)
        mask = (self.arange[None, :] <= self.pos)[:, None, None, :]
        for layer in self.m.layers:
            x = layer(
                x,
                position_embeddings=emb,
                attention_mask=mask if layer.layer_type == "full_attention" else None,
                position_ids=self.pos,
                past_key_values=self.cache,
                use_cache=True,
            )
        return self.actor.lm_head(self.m.norm(x)[:, 0]).float()

    @torch.inference_mode()
    def prefill(self, p):
        ids = torch.tensor([p], device="cuda")
        result = self.m(input_ids=ids, use_cache=True)
        return self.actor.lm_head(result.last_hidden_state[:, -1]).float(), result.past_key_values

    @torch.inference_mode()
    def start(self, p, sl):
        logits, cache = self.prefill(p)
        self.cache.put(sl, cache)
        self.pos[sl] = len(p)
        return logits

    @torch.inference_mode()
    def next(self, token):
        self.id.copy_(token.view(-1, 1))
        self.graph.replay()
        self.pos.add_(1)
        return self.logits

    @torch.inference_mode()
    def batches(self, work, cap, ends):
        """Yield a completed prompt at a time. Each slot samples 8 replies with its original RNG seed."""
        self.actor.eval()
        assert self.batch % 8 == 0 and cap % 8 == 0
        waiting = iter(work)
        slots = {}
        finished = torch.zeros(self.batch, dtype=torch.bool, device="cuda")
        eos = torch.tensor(ends, device="cuda")
        self.id.zero_()
        self.pos.zero_()
        history = torch.empty((cap, self.batch), dtype=torch.long, device="cuda")

        def add(slot):
            item = next(waiting, None)
            if item is None:
                return
            idx, p, seed = item
            assert len(p) + cap <= self.limit
            sl = slice(8 * slot, 8 * slot + 8)
            rng = torch.Generator(device="cuda").manual_seed(seed)
            start = time.perf_counter()
            logits = self.start(p, sl)
            history[0, sl] = torch.multinomial(
                logits.expand(8, -1).softmax(-1), 1, generator=rng
            ).flatten()
            self.id[sl, 0] = history[0, sl]
            finished[sl] = (history[0, sl, None] == eos).any(1)
            slots[slot] = [sl, idx, rng, 1, start]

        for j in range(self.batch // 8):
            add(j)
        while slots:
            count = min(8, cap - max(z[3] for z in slots.values()))
            for _ in range(count):
                logits = self.next(self.id)
                for sl, idx, rng, n, start in slots.values():
                    token = torch.multinomial(logits[sl].softmax(-1), 1, generator=rng).flatten()
                    self.id[sl, 0] = token
                    history[n, sl] = token
                finished.logical_or_((self.id == eos).any(1))
                for slot in slots.values():
                    slot[3] += 1
                # Finished slots without replacements must never index past the allocated cache.
                self.pos.clamp_max_(self.limit - 1)
            done = finished.view(-1, 8).all(1).tolist()
            for j in list(slots):
                sl, idx, rng, n, start = slots[j]
                if n == cap or done[j]:
                    seqs = history[:n, sl].T.tolist()
                    ys = [
                        row[: next((i + 1 for i, v in enumerate(row) if v in ends), len(row))]
                        for row in seqs
                    ]
                    del slots[j]
                    self.pos[sl].zero_()
                    self.id[sl].zero_()
                    yield idx, ys, time.perf_counter() - start
                    add(j)
