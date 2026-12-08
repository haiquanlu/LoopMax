"""Ouro R1 draft expansion and grouped R2–R4 verification."""
import torch

from ..models.attention import apply_rope
from .attention import attend


class _PrefillCache:
    """Write native post-RoPE prompt KV into the same banks used during decoding."""

    def __init__(self, banks):
        self.banks = banks

    def update(self, keys, values, layer_idx, cache_kwargs=None):
        key, value = self.banks[layer_idx].unbind()
        key[:, :, :keys.size(2)].copy_(keys)
        value[:, :, :values.size(2)].copy_(values)
        return keys, values


class OuroDecoder:
    def __init__(self, model, drafter):
        self.model = model
        self.layers = model.model.layers
        self.drafter = drafter
        self.device = model.model.embed_tokens.weight.device
        self.context = model.config.max_position_embeddings
        self.positions = torch.arange(self.context, device=self.device)[None]
        self.include_cutoff_ties = False
        self.capacity = 0

    def reserve(self, capacity):
        if capacity <= self.capacity:
            return
        self.banks, self.capacity = None, 0
        cfg = self.model.config
        weight = self.model.model.embed_tokens.weight
        self.banks = weight.new_empty((4 * len(self.layers), 2, 1, cfg.num_key_value_heads, capacity, cfg.head_dim))
        self.capacity = capacity

    def _attention(self, attention, hidden, rotary, bank, start, *, causal):
        shape = (*hidden.shape[:-1], -1, attention.head_dim)
        query = attention.q_proj(hidden).view(shape).transpose(1, 2)
        key = attention.k_proj(hidden).view(shape).transpose(1, 2)
        value = attention.v_proj(hidden).view(shape).transpose(1, 2)
        keys, values = bank.unbind()
        end = start + hidden.size(1)
        if query.is_cuda:
            from .ouro_kernels import rotate_qk

            query, _ = rotate_qk(query, key, rotary, value=value, key_out=keys[:, :, start:end],
                                 value_out=values[:, :, start:end])
        else:
            query, key = apply_rope(query, key, *rotary)
            keys[:, :, start:end].copy_(key)
            values[:, :, start:end].copy_(value)
        attended = attend(query, keys[:, :, :end], values[:, :, :end], causal=causal, scale=attention.scaling)
        return attention.o_proj(attended.transpose(1, 2).reshape_as(hidden))

    def _interval(self, hidden, start, first, stop):
        decoder = self.model.model
        pos = self.positions[:, start:start + hidden.size(1)]
        rotary = decoder.rotary_emb(hidden, pos)
        for depth in range(first, stop):
            for index, layer in enumerate(self.layers):
                bank = self.banks[depth * len(self.layers) + index]
                update = self._attention(layer.self_attn, layer.input_layernorm(hidden), rotary, bank,
                                         start, causal=True)
                hidden = hidden + layer.input_layernorm_2(update)
                hidden = hidden + layer.post_attention_layernorm_2(layer.mlp(layer.post_attention_layernorm(hidden)))
            hidden = decoder.norm(hidden)
        return hidden

    def prefill(self, ids):
        decoder = self.model.model
        hidden = decoder.embed_tokens(ids)
        positions = self.positions[:, :ids.size(1)]
        rotary = decoder.rotary_emb(hidden, positions)
        cache = _PrefillCache(self.banks)
        # Native SDPA uses is_causal for a full prompt, including the single-token case.
        for depth in range(4):
            for layer in self.layers:
                hidden = layer(hidden, attention_mask=None, position_ids=positions,
                               position_embeddings=rotary, use_cache=True, past_key_value=cache,
                               cache_position=positions[0], current_ut=depth)
            hidden = decoder.norm(hidden)
        return self.model.lm_head(hidden[:, -1:])

    def shallow(self, ids, start):
        hidden = self._interval(self.model.model.embed_tokens(ids), start, 0, 1)
        return (hidden,), hidden

    def finish(self, states, start):
        return self.model.lm_head(self._interval(states[0], start, 1, 4))

    def stage_prefix(self, start, stop):
        # The committed prefix remains at R4. Only new R1 rows supply a refill.
        layers = len(self.layers)
        self.banks[-layers:, ..., start:stop, :].copy_(self.banks[:layers, ..., start:stop, :])

    def draft(self, block, start):
        decoder = self.model.model
        residual = decoder.embed_tokens(block)
        rotary = decoder.rotary_emb(residual, self.positions[:, start:start + block.size(1)])
        normalized = self.layers[0].input_layernorm(residual)
        for index, (layer, attention) in enumerate(zip(self.layers, self.drafter.attentions, strict=True)):
            bank = self.banks[3 * len(self.layers) + index]
            update = self._attention(attention, normalized, rotary, bank, start, causal=False)
            next_norm = self.layers[index + 1].input_layernorm if index + 1 < len(self.layers) else decoder.norm
            if residual.is_cuda:
                from .ouro_kernels import norm_update

                residual, mlp_input = norm_update(update, layer.input_layernorm_2, residual, layer.post_attention_layernorm)
                residual, normalized = norm_update(layer.mlp(mlp_input), layer.post_attention_layernorm_2, residual, next_norm)
            else:
                residual = residual + layer.input_layernorm_2(update)
                residual = residual + layer.post_attention_layernorm_2(layer.mlp(layer.post_attention_layernorm(residual)))
                normalized = next_norm(residual)
        return self.drafter.project(normalized[:, 1:])[0]
