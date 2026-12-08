"""Huginn R32 verification with per-recurrence KV and separate shallow and final coda banks."""

import torch

from ..models.backbones.huginn import apply_rotary_emb_complex_like
from ..models.huginn import huginn_initial_states
from .attention import attend


class _PrefillCache:
    def __init__(self, pair):
        self.pair = pair

    def update(self, keys, values, block_idx):
        self.pair[0, :, :keys.size(2)].copy_(keys[0])
        self.pair[1, :, :values.size(2)].copy_(values[0])
        return keys, values


class HuginnDecoder:
    def __init__(self, model, drafter, shallow_depth=8):
        if shallow_depth not in (1, 2, 4, 8, 16, 24):
            raise ValueError("Unsupported Huginn shallow verification depth")
        self.model, self.drafter = model, drafter
        self.layers = model.transformer
        self.shallow_depth = shallow_depth
        self.context = model.config.block_size
        self.device = self.layers.wte.weight.device
        self.positions = torch.arange(self.context, device=self.device)
        self.initial_states = (drafter.initial_states[:self.context] if drafter is not None
                               else huginn_initial_states(model))
        self.stages = torch.arange(32, device=self.device)[:, None].expand(-1, 16).contiguous()
        self.include_cutoff_ties = True
        self.capacity = 0

    def reserve(self, capacity):
        if capacity <= self.capacity:
            return
        self.banks, self.capacity = {}, 0
        cfg = self.model.config
        self.banks = {
            name: [self.initial_states.new_empty((2, stages, cfg.num_key_value_heads, capacity, cfg.head_dim))
                   for _ in self.layers[name]]
            for name, stages in (("prelude", 1), ("core_block", 32), ("coda", 2))
        }
        self.capacity = capacity

    def _attention(self, attn, hidden, bank, stage, start, *, drafting):
        rows = hidden.size(1)
        end = start + rows
        qkv = attn.Wqkv(hidden)
        keys, values = bank[:, stage].unbind()
        if drafting and hidden.is_cuda:
            from .huginn_kernels import _huginn_rotate_store

            positions = self.positions[start:end]
            query = hidden.new_empty((rows, attn.n_head, attn.head_dim))
            _huginn_rotate_store[(rows, attn.n_head)](
                qkv, attn.qk_bias, self.model.freqs_cis, positions, positions, self.stages[stage],
                bank, query, keys.size(1), attn.n_head, attn.head_dim, bank.size(1),
                STAGE_MAJOR=True, num_warps=1, enable_fp_fusion=False)
            query = query[None].transpose(1, 2)
        else:
            shape = (1, rows, attn.n_head, attn.head_dim)
            query, key, value = (part.reshape(shape) for part in qkv.split(attn.chunks, dim=-1))
            qb, kb = attn.qk_bias.split(1)
            query, key = apply_rotary_emb_complex_like((query + qb).to(query.dtype), (key + kb).to(key.dtype),
                                     self.model.freqs_cis[:, start:end])
            keys[:, start:end].copy_(key[0].transpose(0, 1))
            values[:, start:end].copy_(value[0].transpose(0, 1))
            query = query.transpose(1, 2)
        output = attend(query, keys[None, :, :end], values[None, :, :end], causal=not drafting)
        return attn.proj(output.transpose(1, 2).reshape_as(hidden))

    def _stack(self, name, hidden, stage, start, *, prefill=False, drafting=False):
        blocks = self.layers[name]
        offset = {"prelude": 0, "core_block": 2, "coda": 6}[name]
        if prefill:
            freqs = self.model.freqs_cis[:, :hidden.size(1)]
            for block, bank in zip(blocks, self.banks[name], strict=True):
                hidden = block(hidden, freqs, 0, None, _PrefillCache(bank[:, stage]))
            return hidden

        normalized = blocks[0].norm_1(hidden)
        for i, block in enumerate(blocks):
            attention = self.drafter.attentions[offset + i] if drafting else block.attn
            update = self._attention(attention, normalized, self.banks[name][i], stage, start, drafting=drafting)
            next_norm = blocks[i + 1].norm_1 if i + 1 < len(blocks) else None
            if hidden.is_cuda:
                from .huginn_kernels import _normalize

                shape = hidden.shape
                residual, mlp_input = _normalize(update.flatten(0, 1), block.norm_2, hidden.flatten(0, 1), block.norm_3)
                residual, carried = _normalize(block.mlp(mlp_input), block.norm_4, residual, next_norm)
                hidden, normalized = residual.view(shape), carried.view(shape)
            else:
                hidden = block.norm_2(update + hidden)
                hidden = block.norm_4(block.mlp(block.norm_3(hidden)) + hidden)
                if next_norm is not None:
                    normalized = next_norm(hidden)
        return hidden

    def _core(self, hidden, injected, start, first, stop, prefill=False):
        for depth in range(first, stop):
            hidden = self.layers.adapter(torch.cat((hidden, injected), dim=-1))
            hidden = self._stack("core_block", hidden, depth, start, prefill=prefill)
        return hidden

    def _readout(self, hidden, stage, start, prefill=False):
        post = self._stack("coda", self.layers.ln_f(hidden), stage, start, prefill=prefill)
        return self.layers.ln_f(post)

    def shallow(self, ids, start, *, prefill=False):
        injected = self._stack("prelude", self.layers.wte(ids) * self.model.emb_scale, 0, start, prefill=prefill)
        hidden = self._core(self.initial_states[None, start:start + ids.size(1)], injected, start,
                            0, self.shallow_depth, prefill)
        return (hidden, injected), self._readout(hidden, 0, start, prefill)

    def finish(self, states, start, *, prefill=False):
        hidden, injected = states
        hidden = self._core(hidden, injected, start, self.shallow_depth, 32, prefill)
        post = self._readout(hidden, 1, start, prefill)
        return self.model.lm_head(post[:, -1:] if prefill else post)

    def prefill(self, ids):
        states, _ = self.shallow(ids, 0, prefill=True)
        return self.finish(states, 0, prefill=True)

    def stage_prefix(self, start, stop):
        for name, shallow, full in (("core_block", self.shallow_depth - 1, 31), ("coda", 0, 1)):
            for bank in self.banks[name]:
                bank[:, full, :, start:stop].copy_(bank[:, shallow, :, start:stop])

    def draft(self, block, start):
        injected = self._stack("prelude", self.layers.wte(block) * self.model.emb_scale, 0, start, drafting=True)
        hidden = self.initial_states[None, start:start + block.size(1)]
        for _ in range(self.drafter.draft_loops):
            hidden = self.layers.adapter(torch.cat((hidden, injected), dim=-1))
            hidden = self._stack("core_block", hidden, 31, start, drafting=True)
        post = self._stack("coda", self.layers.ln_f(hidden), 1, start, drafting=True)
        return self.drafter.project(self.layers.ln_f(post[:, 1:]))[0]
