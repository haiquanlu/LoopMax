"""Native per-loop KV extraction and the attention-copy Ouro drafter."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .attention import apply_rope, build_layout, shared_memory_attention


@dataclass(frozen=True)
class LayerKV:
    """Native post-RoPE K and unrotated V, shaped [batch, heads, sequence, dim]."""

    key: Tensor
    value: Tensor


@dataclass(frozen=True)
class TeacherMemory:
    layers: tuple[LayerKV, ...]
    loop: int
    sequence_length: int
    final_hidden: Tensor | None = None
    sequence_lengths: Tensor | None = None


class _SelectedLoopCache:
    """Only implements the cache operation native OuroAttention actually calls.

    Each full-sequence layer sees its own current K/V. Earlier loops are never
    appended to a persistent cache. Thus only the selected loop occupies memory.
    """

    def __init__(self, loop: int, num_layers: int):
        self.loop = loop
        self.num_layers = num_layers
        self.layers: list[LayerKV | None] = [None] * num_layers

    def update(self, key: Tensor, value: Tensor, layer_idx: int, cache_kwargs=None):
        loop_index, physical_layer = divmod(layer_idx, self.num_layers)
        if loop_index + 1 == self.loop:
            if self.layers[physical_layer] is not None:
                raise RuntimeError("Teacher layer KV was collected twice")
            self.layers[physical_layer] = LayerKV(key.detach(), value.detach())
        return key, value


def freeze_base(base_model: nn.Module) -> None:
    base_model.requires_grad_(False)
    base_model.eval()


def validate_base(base_model: nn.Module) -> None:
    decoder = base_model.model
    if len(decoder.layers) != base_model.config.num_hidden_layers:
        raise ValueError("Ouro physical layer count does not match configuration")
    if any(getattr(layer.self_attn, "sliding_window", None) for layer in decoder.layers):
        raise ValueError("LoopMax supports Ouro full-attention layers only")
    for layer in decoder.layers:
        for name in ("input_layernorm", "input_layernorm_2", "post_attention_layernorm",
                     "post_attention_layernorm_2", "mlp", "self_attn"):
            if not hasattr(layer, name):
                raise TypeError(f"Expected native Ouro layer component: {name}")


class OuroTeacher:
    """Read-only wrapper around the *same* frozen base used by the drafter.

    Inputs are right-padded dialogues. Explicit lengths keep genuine token ID 0
    distinct from padding and ensure valid positions never attend to pad keys.
    """

    def __init__(self, base_model: nn.Module):
        validate_base(base_model)
        freeze_base(base_model)
        self.base_model = base_model

    def _prepare_inputs(self, input_ids: Tensor, sequence_lengths: Tensor | None):
        if input_ids.ndim != 2 or min(input_ids.shape) == 0:
            raise ValueError("Teacher requires nonempty [batch, sequence] input IDs")
        batch_size, length = input_ids.shape
        if sequence_lengths is None:
            sequence_lengths = torch.full((batch_size,), length, device=input_ids.device, dtype=torch.long)
        if sequence_lengths.shape != (batch_size,) or sequence_lengths.dtype != torch.long:
            raise ValueError("sequence_lengths must be int64 [batch]")
        sequence_lengths = sequence_lengths.to(input_ids.device)
        if torch.any(sequence_lengths < 1) or torch.any(sequence_lengths > length):
            raise ValueError("Invalid teacher sequence length")
        self.base_model.eval()
        decoder = self.base_model.model
        hidden = decoder.embed_tokens(input_ids)
        cache_position = torch.arange(length, device=input_ids.device)
        position_ids = cache_position.unsqueeze(0).expand(batch_size, -1)
        position_embeddings = decoder.rotary_emb(hidden, position_ids)
        # An additive mask works with native eager and SDPA implementations and
        # is explicit about causality. Token ID 0 is a valid token, never padding.
        blocked = (cache_position[None, :] > cache_position[:, None])[None]
        blocked = blocked | (cache_position[None, None, :] >= sequence_lengths[:, None, None])
        causal_mask = hidden.new_zeros((batch_size, length, length)).masked_fill_(
            blocked, torch.finfo(hidden.dtype).min
        )[:, None]
        return hidden, sequence_lengths, cache_position, position_ids, position_embeddings, causal_mask

    @torch.no_grad()
    def extract(self, input_ids: Tensor, memory_loop: int = 4,
                return_hidden: bool = False, *,
                sequence_lengths: Tensor | None = None) -> TeacherMemory:
        if memory_loop not in (1, 4):
            raise ValueError("memory_loop must be 1 or 4")
        (hidden, sequence_lengths, cache_position, position_ids,
         position_embeddings, causal_mask) = self._prepare_inputs(input_ids, sequence_lengths)
        decoder = self.base_model.model
        cache = _SelectedLoopCache(memory_loop, len(decoder.layers))
        for loop_index in range(memory_loop):
            for layer in decoder.layers:
                hidden = layer(
                    hidden,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    past_key_value=cache,
                    use_cache=True,
                    cache_position=cache_position,
                    position_embeddings=position_embeddings,
                    current_ut=loop_index,
                )
                if not isinstance(hidden, Tensor):
                    raise TypeError("Expected native OuroDecoderLayer tensor output")
            # Ouro applies this norm after *every* loop, before entering the next.
            hidden = decoder.norm(hidden)
        if any(layer is None for layer in cache.layers):
            raise RuntimeError("Not every selected-loop physical layer produced KV")
        return TeacherMemory(
            layers=tuple(cache.layers),  # type: ignore[arg-type]
            loop=memory_loop,
            sequence_length=input_ids.shape[1],
            final_hidden=hidden.detach() if return_hidden else None,
            sequence_lengths=sequence_lengths,
        )

class CopiedAttention(nn.Module):
    def __init__(self, native_attention: nn.Module):
        super().__init__()
        self.head_dim = native_attention.head_dim
        self.scaling = native_attention.scaling
        self.dropout = native_attention.attention_dropout
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            projection = deepcopy(getattr(native_attention, name))
            projection.requires_grad_(True)
            setattr(self, name, projection)

    def forward(self, hidden, position_embeddings, memory, layout):
        shape = (*hidden.shape[:-1], -1, self.head_dim)
        query = self.q_proj(hidden).view(shape).transpose(1, 2)
        key = self.k_proj(hidden).view(shape).transpose(1, 2)
        value = self.v_proj(hidden).view(shape).transpose(1, 2)
        query, key = apply_rope(query, key, *position_embeddings)
        attended = shared_memory_attention(
            query, key, value, memory.key, memory.value, layout,
            scale=self.scaling, dropout_p=self.dropout if self.training else 0.0,
        )
        return self.o_proj(attended.transpose(1, 2).reshape(*hidden.shape[:-1], -1))


class OuroDrafter(nn.Module):
    """Registers only copied attention parameters for the parallel backend.

    The caller owns/moves the base model. It is held here without re-registering
    shared modules, preventing state_dict/checkpoints from duplicating 2.6B
    frozen parameters. Frozen FFN, norms and head still participate in autograd.
    """

    _no_split_modules = ["CopiedAttention"]

    def __init__(self, base_model: nn.Module, checkpoint_layers: bool = True,
                 attention_backend: str = "sdpa"):
        super().__init__()
        validate_base(base_model)
        freeze_base(base_model)
        object.__setattr__(self, "base_model", base_model)
        self.attentions = nn.ModuleList(
            CopiedAttention(layer.self_attn) for layer in base_model.model.layers
        )
        self.checkpoint_layers = checkpoint_layers
        self.attention_backend = attention_backend

    def train(self, mode: bool = True):
        super().train(mode)
        self.base_model.eval()
        return self

    def forward(self, block_input_ids: Tensor, positions: Tensor,
                memory: TeacherMemory, anchors: Tensor) -> Tensor:
        if block_input_ids.ndim not in (2, 3) or positions.shape != block_input_ids.shape:
            raise ValueError("Block IDs and positions must share [N,W] or [batch,N,W] shape")
        if anchors.shape != block_input_ids.shape[:-1]:
            raise ValueError("Anchor shape must match the block dimensions")
        if len(memory.layers) != len(self.attentions):
            raise ValueError("Memory and drafter physical layers differ")
        width = block_input_ids.shape[-1]
        expected_positions = anchors.clamp_min(0)[..., None] + torch.arange(
            width, device=positions.device
        )
        if not torch.equal(positions, expected_positions):
            raise ValueError("Draft positions must be anchor + [0, ..., B-1]")
        decoder = self.base_model.model
        hidden = decoder.embed_tokens(block_input_ids.reshape(-1, width))
        if hidden.device != next(self.attentions.parameters()).device:
            raise ValueError("Caller must move the shared base and copied attention to the same device")
        position_embeddings = decoder.rotary_emb(hidden, positions.reshape(-1, width))
        layout = build_layout(anchors, width, memory.sequence_length,
                              self.attention_backend)
        for layer_index, (native_layer, attention) in enumerate(zip(decoder.layers, self.attentions)):
            def run_layer(x, layer=native_layer, attn=attention, kv=memory.layers[layer_index]):
                residual = x
                x = layer.input_layernorm(x)
                x = attn(x, position_embeddings, kv, layout)
                x = residual + layer.input_layernorm_2(x)
                residual = x
                x = layer.post_attention_layernorm(x)
                x = layer.mlp(x)
                return residual + layer.post_attention_layernorm_2(x)

            if self.checkpoint_layers and self.training and torch.is_grad_enabled():
                hidden = checkpoint(run_layer, hidden, use_reentrant=False)
            else:
                hidden = run_layer(hidden)
        return decoder.norm(hidden).reshape(*block_input_ids.shape, hidden.shape[-1])

    def project(self, hidden: Tensor) -> Tensor:
        """Frozen LM head; caller can chunk positions before this operation."""
        return self.base_model.lm_head(hidden)
