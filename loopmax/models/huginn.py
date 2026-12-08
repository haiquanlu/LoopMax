"""Huginn R32 teacher and its attention-copy parallel drafter."""
from __future__ import annotations

from copy import deepcopy

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .backbones.huginn import apply_rotary_emb_complex_like, precompute_freqs_cis
from .attention import build_layout, shared_memory_attention
from .ouro import LayerKV, TeacherMemory

HUGINN_DRAFT_LOOPS = (1, 2, 4, 8)


@torch.no_grad()
def huginn_initial_states(base_model, latent_seed=0):
    """Generate the same absolute-position draws as HuginnTarget, even for a short prompt."""
    weight = base_model.transformer.wte.weight
    states = weight.new_empty((base_model.config.block_size, weight.shape[1]))
    if states.is_meta:
        return states
    generator = torch.Generator(device=weight.device).manual_seed(latent_seed)
    std = base_model.config.init_values["std"]
    torch.nn.init.trunc_normal_(states, std=std, a=-3*std, b=3*std, generator=generator)
    return states.mul_(base_model.emb_scale)


class _PrefixKV:
    """Observe native post-RoPE K/V; full-sequence causal attention uses its original tensors."""

    def __init__(self):
        self.layers = []

    def update(self, key, value, block_idx):
        # In particular, V is a view into the much larger fused QKV allocation.
        # Keep compact copies of just the eight K/V pairs used by the drafter.
        self.layers.append(LayerKV(key.contiguous(), value.contiguous()))
        return key, value


class HuginnTeacher:
    def __init__(self, base_model, *, latent_seed=0):
        self.base_model = base_model.eval().requires_grad_(False)
        config = base_model.config
        if config.block_class_name != "SandwichBlock" or config.test_time_noise:
            raise ValueError("The Huginn teacher requires SandwichBlock and zero test-time noise")
        self.initial_states = huginn_initial_states(base_model, latent_seed)

    def _sequence_lengths(self, input_ids, sequence_lengths):
        if input_ids.ndim != 2 or min(input_ids.shape) < 1:
            raise ValueError("Huginn teacher expects nonempty [batch, sequence] input IDs")
        batch, length = input_ids.shape
        if length > self.base_model.config.block_size:
            raise ValueError("Invalid Huginn target context length")
        if sequence_lengths is None:
            sequence_lengths = input_ids.new_full((batch,), length)
        if (sequence_lengths.shape != (batch,) or sequence_lengths.dtype != torch.long
                or torch.any((sequence_lengths < 1) | (sequence_lengths > length))):
            raise ValueError("Huginn sequence_lengths must give the valid length of each dialogue")
        return sequence_lengths.to(input_ids.device)

    def _forward(self, input_ids, total_loops, memory):
        model, layers = self.base_model, self.base_model.transformer
        batch, length = input_ids.shape
        freqs = model.freqs_cis[:, :length]
        index = 0

        def run(blocks, hidden, cache=None):
            nonlocal index
            for block in blocks:
                # Native SDPA is causal. Right padding cannot affect a valid prefix.
                # With full-sequence input each depth computes its own complete K/V.
                hidden = block(hidden, freqs, index, None, cache)
                index += 1
            return hidden

        injected = run(layers.prelude, layers.wte(input_ids) * model.emb_scale, memory)
        hidden = self.initial_states[:length].expand(batch, -1, -1)
        for step in range(1, total_loops + 1):
            hidden = layers.adapter(torch.cat((hidden, injected), dim=-1))
            hidden = run(layers.core_block, hidden, memory if step == total_loops else None)
        return run(layers.coda, layers.ln_f(hidden), memory)

    @torch.no_grad()
    def extract(self, input_ids, memory_loop=32, return_hidden=False, *, sequence_lengths=None):
        """Keep prelude, R32 core and final coda KV, in physical execution order."""
        if type(memory_loop) is not int or memory_loop != 32:
            raise ValueError("Huginn LoopMax requires R32 prefix memory")
        lengths = self._sequence_lengths(input_ids, sequence_lengths)
        cache = _PrefixKV()
        hidden = self._forward(input_ids, memory_loop, cache)
        layers = self.base_model.transformer
        if len(cache.layers) != len(layers.prelude) + len(layers.core_block) + len(layers.coda):
            raise RuntimeError("Huginn teacher did not capture one KV pair per physical block")
        return TeacherMemory(tuple(cache.layers), memory_loop, input_ids.shape[1],
                             final_hidden=layers.ln_f(hidden) if return_hidden else None,
                             sequence_lengths=lengths)

class HuginnCopiedAttention(nn.Module):
    def __init__(self, native, rotate):
        super().__init__()
        self.chunks = tuple(native.chunks)
        self.head_dim = native.head_dim
        self.n_head = native.n_head
        self.n_kv_heads = native.n_kv_heads
        self.rotate = rotate
        self.Wqkv = deepcopy(native.Wqkv).requires_grad_(True)
        self.proj = deepcopy(native.proj).requires_grad_(True)
        self.qk_bias = nn.Parameter(native.qk_bias.detach().clone())

    def forward(self, hidden, freqs, memory, layout):
        n, width, _ = hidden.shape
        q, k, v = self.Wqkv(hidden).split(self.chunks, dim=-1)
        q = q.view(n, width, self.n_head, self.head_dim)
        k = k.view(n, width, self.n_kv_heads, self.head_dim)
        v = v.view(n, width, self.n_kv_heads, self.head_dim)
        q_bias, k_bias = self.qk_bias.split(1, dim=0)
        q, k = self.rotate((q + q_bias).to(q.dtype), (k + k_bias).to(k.dtype), freqs)
        # Native prefix keys already include the key bias and RoPE.
        y = shared_memory_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            memory.key, memory.value, layout, scale=self.head_dim ** -0.5,
        )
        return self.proj(y.transpose(1, 2).reshape_as(hidden))


class HuginnDrafter(nn.Module):
    """Eight trainable attention copies. The caller owns and places the frozen target."""

    _no_split_modules = ["HuginnCopiedAttention"]
    block_size = 16
    memory_loop = 32

    def __init__(self, base_model, *, initial_states=None, checkpoint_layers=False,
                 attention_backend="flex", draft_loops=1):
        super().__init__()
        layers = base_model.transformer
        cfg = base_model.config
        if ((len(layers.prelude), len(layers.core_block), len(layers.coda)) != (2, 4, 2)
                or cfg.block_class_name != "SandwichBlock" or not cfg.qk_bias
                or cfg.test_time_noise):
            raise ValueError("Expected Huginn 2+4+2 SandwichBlocks with Q/K bias and no recurrent noise")
        if attention_backend not in ("flex", "sdpa"):
            raise ValueError("Huginn attention backend must be flex or sdpa")
        if type(draft_loops) is not int or draft_loops not in HUGINN_DRAFT_LOOPS:
            raise ValueError(f"Huginn draft_loops must be in {HUGINN_DRAFT_LOOPS}")
        self.draft_loops = draft_loops
        base_model.eval().requires_grad_(False)
        object.__setattr__(self, "base_model", base_model)
        blocks = [*layers.prelude, *layers.core_block, *layers.coda]
        self.attentions = nn.ModuleList(
            HuginnCopiedAttention(block.attn, apply_rotary_emb_complex_like) for block in blocks
        )
        self.checkpoint_layers = checkpoint_layers
        self.attention_backend = attention_backend
        if initial_states is None:
            initial_states = huginn_initial_states(base_model)
        if initial_states.shape != (cfg.block_size, cfg.n_embd) or initial_states.requires_grad:
            raise ValueError("Expected Huginn's detached, position-coupled native latent table")

        # Keep Ouro's full bidirectional B16 even at the native context boundary.
        # A valid last label can share its block with unsupervised mask slots past
        # that boundary. Extend only those slots and preserve every native value.
        extra = self.block_size - 1
        std = cfg.init_values["std"]
        tail = initial_states.new_empty((extra, cfg.n_embd))
        if not tail.is_meta:
            generator = torch.Generator(device=tail.device).manual_seed(1)
            nn.init.trunc_normal_(tail, std=std, a=-3*std, b=3*std, generator=generator)
            tail.mul_(base_model.emb_scale)
        # Like the externally owned target, both tables keep native dtype and
        # device even when FSDP or module.to() casts the trainable copies.
        self.initial_states = torch.cat((initial_states, tail))
        freqs = base_model.freqs_cis
        tail_freqs = precompute_freqs_cis(blocks[0].attn.head_dim, cfg.block_size + extra,
                                                cfg.rope_base)[:, cfg.block_size:].to(freqs)
        self.freqs = torch.cat((freqs, tail_freqs), dim=1)[0]

    def train(self, mode=True):
        super().train(mode)
        self.base_model.eval()
        return self

    def architecture_config(self):
        return {
            "draft_arch": "huginn_attention", "block_size": self.block_size,
            "prelude_layers": 2, "core_layers": 4, "coda_layers": 2, "draft_loops": self.draft_loops,
            "memory_loop": self.memory_loop, "per_loop_kv": "full",
            "prefix_kv": "native_post_rope", "prefix_visibility": "strict_before_anchor",
            "in_block_attention": "bidirectional", "mask_token_id": 0,
            "latent_init": "position_matched_truncated_normal_v1", "latent_seed": 0,
            "tail_latent_seed": 1, "tail_rope": "native_extrapolation",
            "hidden_size": self.base_model.config.n_embd, "head_dim": self.attentions[0].head_dim,
            "num_attention_heads": self.attentions[0].n_head,
            "trainable": ["Wqkv.weight", "proj.weight", "qk_bias"],
        }

    def forward(self, block_input_ids: Tensor, positions: Tensor, memory: TeacherMemory,
                anchors: Tensor) -> Tensor:
        if (block_input_ids.ndim not in (2, 3) or positions.shape != block_input_ids.shape
                or anchors.shape != positions.shape[:-1]):
            raise ValueError("Block IDs/positions must have [N,W] or [batch,N,W] shape and one anchor per block")
        if not isinstance(memory, TeacherMemory) or memory.loop != self.memory_loop or len(memory.layers) != 8:
            raise ValueError("Huginn needs 2 prelude, 4 R32 core and 2 R32 coda native KV pairs")
        width = positions.shape[-1]
        if not 2 <= width <= self.block_size or memory.sequence_length > self.base_model.config.block_size:
            raise ValueError("Huginn block width or target memory exceeds configured capacity")
        expected = anchors.clamp_min(0)[..., None] + torch.arange(width, device=positions.device)
        if not torch.equal(positions, expected):
            raise ValueError("Draft positions must be anchor + [0, ..., B-1]")
        if memory.sequence_lengths is not None:
            batched_anchors = torch.atleast_2d(anchors)
            if (memory.sequence_lengths.shape != (batched_anchors.shape[0],)
                    or torch.any(batched_anchors >= memory.sequence_lengths[:, None])):
                raise ValueError("Anchor lies outside its teacher dialogue")
        layout = build_layout(anchors, width, memory.sequence_length, self.attention_backend)
        pos = positions.reshape(-1, width)
        freqs = self.freqs[pos]
        layers = self.base_model.transformer
        hidden = layers.wte(block_input_ids.reshape(-1, width)) * self.base_model.emb_scale

        def run_group(group, offset, x):
            for i, native in enumerate(group, start=offset):
                def run(h, block=native, attn=self.attentions[i], kv=memory.layers[i]):
                    h = block.norm_2(attn(block.norm_1(h), freqs, kv, layout) + h)
                    return block.norm_4(block.mlp(block.norm_3(h)) + h)

                if self.checkpoint_layers and self.training and torch.is_grad_enabled():
                    x = checkpoint(run, x, use_reentrant=False)
                else:
                    x = run(x)
            return x

        injected = run_group(layers.prelude, 0, hidden)
        hidden = self.initial_states[pos]
        for _ in range(self.draft_loops):
            hidden = layers.adapter(torch.cat((hidden, injected), dim=-1))
            hidden = run_group(layers.core_block, 2, hidden)
        hidden = run_group(layers.coda, 6, layers.ln_f(hidden))
        return layers.ln_f(hidden).reshape(*block_input_ids.shape, hidden.shape[-1])

    def project(self, hidden: Tensor) -> Tensor:
        return self.base_model.lm_head(hidden)
