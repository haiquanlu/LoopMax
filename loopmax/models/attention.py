"""Block attention over the strict target prefix and the bidirectional draft block."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F


def rotate_half(x: Tensor) -> Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def apply_rope(query: Tensor, key: Tensor, cos: Tensor, sin: Tensor):
    """Rotate only newly projected draft Q/K; teacher memory is already rotated."""
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    return query * cos + rotate_half(query) * sin, key * cos + rotate_half(key) * sin


@cache
def _flex_kernels():
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention

    return torch.compile(create_block_mask), torch.compile(flex_attention)


@dataclass(frozen=True)
class BlockAttentionLayout:
    anchors: Tensor
    block_size: int
    memory_length: int
    backend: str
    mask: Any

    @property
    def batch_size(self) -> int:
        return 1 if self.anchors.ndim == 1 else self.anchors.shape[0]

    @property
    def blocks_per_sample(self) -> int:
        return self.anchors.shape[-1]


def build_layout(anchors: Tensor, block_size: int, memory_length: int,
                 backend: str = "sdpa") -> BlockAttentionLayout:
    """Build a strict prefix and an isolated bidirectional mask for each block.

    A vector preserves the single-dialogue API. A [batch, blocks] matrix uses
    -1 only for padded blocks; target sequence padding is unreachable because
    valid anchors always precede the sample's actual end.
    """
    if anchors.ndim not in (1, 2) or anchors.numel() == 0:
        raise ValueError("Expected nonempty [blocks] or [batch, blocks] anchors")
    if block_size < 2 or memory_length < 1:
        raise ValueError("A block needs an anchor and candidates, and nonempty memory")
    minimum = 0 if anchors.ndim == 1 else -1
    if torch.any(anchors < minimum) or torch.any(anchors >= memory_length):
        raise ValueError("Anchor lies outside the teacher sequence")
    batched_anchors = anchors[None] if anchors.ndim == 1 else anchors
    batch, blocks = batched_anchors.shape
    query_length = blocks * block_size
    key_length = memory_length + query_length

    def visible(batch_index, head, query, key):
        block = query // block_size
        anchor = batched_anchors[batch_index, block.clamp_max(blocks - 1)]
        prefix = key < anchor
        same_block = (key >= memory_length) & ((key - memory_length) // block_size == block)
        return (block < blocks) & (anchor >= 0) & (prefix | same_block)

    if backend == "sdpa":
        queries = torch.arange(query_length, device=anchors.device)[None, :, None]
        keys = torch.arange(key_length, device=anchors.device)[None, None, :]
        rows = torch.arange(batch, device=anchors.device)[:, None, None]
        mask = visible(rows, None, queries, keys)[:, None]
    elif backend == "flex":
        if anchors.device.type != "cuda":
            raise ValueError("Flex Attention training requires CUDA")
        create_mask, _ = _flex_kernels()
        mask = create_mask(visible, B=batch, H=None, Q_LEN=query_length,
                           KV_LEN=key_length, device=anchors.device)
    else:
        raise ValueError(f"Unknown attention backend: {backend}")
    return BlockAttentionLayout(anchors, block_size, memory_length, backend, mask)


def shared_memory_attention(query: Tensor, block_key: Tensor, block_value: Tensor,
                            memory_key: Tensor, memory_value: Tensor,
                            layout: BlockAttentionLayout, *, scale: float,
                            dropout_p: float = 0.0) -> Tensor:
    """Return [batch * blocks, heads, block_size, dim] with shared prefix KV.

    Each query sees its own dialogue before the anchor and its own draft block.
    Neither teacher KV nor other dialogues are copied once per anchor.
    """
    n, heads, width, dim = query.shape
    batch, blocks = layout.batch_size, layout.blocks_per_sample
    if width != layout.block_size or n != batch * blocks:
        raise ValueError("Query shape and attention layout differ")
    if memory_key.shape[0] != batch or memory_key.shape[-2] != layout.memory_length:
        raise ValueError("Teacher memory shape and attention layout differ")
    if memory_key.shape != memory_value.shape or block_key.shape != block_value.shape:
        raise ValueError("Key and value shapes must match")
    if memory_key.requires_grad or memory_value.requires_grad:
        raise ValueError("Teacher memory must be detached")
    kv_heads = block_key.shape[1]

    def flatten_blocks(value, num_heads):
        return value.reshape(batch, blocks, num_heads, width, dim).permute(
            0, 2, 1, 3, 4
        ).reshape(batch, num_heads, blocks * width, dim)

    q = flatten_blocks(query, heads)
    k = torch.cat((memory_key, flatten_blocks(block_key, kv_heads)), dim=-2)
    v = torch.cat((memory_value, flatten_blocks(block_value, kv_heads)), dim=-2)
    if layout.backend == "sdpa":
        attended = F.scaled_dot_product_attention(
            q, k, v, attn_mask=layout.mask, dropout_p=dropout_p,
            scale=scale, enable_gqa=heads != kv_heads,
        )
    elif layout.backend == "flex":
        if dropout_p:
            raise ValueError("Flex training requires attention_dropout=0")
        _, flex_attention = _flex_kernels()
        attended = flex_attention(q, k, v, block_mask=layout.mask, scale=scale,
                                  enable_gqa=heads != kv_heads, kernel_options={"BACKEND": "TRITON"})
    else:
        raise ValueError(f"Unknown attention backend: {layout.backend}")
    return attended.reshape(batch, heads, blocks, width, dim).permute(
        0, 2, 1, 3, 4
    ).reshape(n, heads, width, dim)
