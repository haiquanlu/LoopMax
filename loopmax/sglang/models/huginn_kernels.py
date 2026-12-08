"""Triton kernels of the Huginn block (checkpoint rounding) and its per-position initial state."""

import torch
import triton
import triton.language as tl
from torch import nn

@triton.jit
def _bias_rope(qkv, bias, freqs, positions, HEADS: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr):
    """Apply the checkpoint's Q/K bias and adjacent-pair RoPE in one launch."""
    token, qk_head = tl.program_id(0), tl.program_id(1)
    pair = tl.arange(0, BLOCK)
    valid = pair < D // 2
    channel = qk_head * D + pair * 2
    row = token * (3 * HEADS * D) + channel
    angle = tl.load(positions + token) * D + pair * 2
    cos = tl.load(freqs + angle, mask=valid, other=0.).to(tl.float32)
    sin = tl.load(freqs + angle + 1, mask=valid, other=0.).to(tl.float32)
    r = tl.load(qkv + row, mask=valid, other=0.).to(tl.float32)
    i = tl.load(qkv + row + 1, mask=valid, other=0.).to(tl.float32)
    br = tl.load(bias + channel, mask=valid, other=0.).to(tl.float32)
    bi = tl.load(bias + channel + 1, mask=valid, other=0.).to(tl.float32)
    # The checkpoint rounds the biased query/key before float32 rotation.
    r = (r + br).to(qkv.dtype.element_ty).to(tl.float32)
    i = (i + bi).to(qkv.dtype.element_ty).to(tl.float32)
    tl.store(qkv + row, r * cos - i * sin, mask=valid)
    tl.store(qkv + row + 1, i * cos + r * sin, mask=valid)


def position_matched_hidden(weight, context_length, std, scale):
    """Use the same seed-0, per-position truncated normal as the reference backend."""
    hidden = weight.new_empty((context_length, weight.shape[-1]))
    generator = torch.Generator(device=hidden.device).manual_seed(0)
    # Written out so that every PyTorch version draws the same table: rejection sampling at
    # 3 sigma, as torch.nn.init.trunc_normal_ of the training and Transformers environments does.
    low = hidden.new_tensor(-3 * std, device="cpu").item()
    high = hidden.new_tensor(3 * std, device="cpu").item()
    hidden.normal_(0, std, generator=generator)
    reject = (hidden < low) | (hidden > high)
    while reject.any():
        candidates = torch.empty_like(hidden).normal_(0, std, generator=generator)
        hidden = torch.where(reject, candidates, hidden)
        reject = (hidden < low) | (hidden > high)
    return hidden.mul_(scale)


@triton.jit
def _silu_mul(x, out, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    index = row * (2 * WIDTH) + col
    gate = tl.load(x + index, mask=col < WIDTH, other=0.).to(tl.float32)
    up = tl.load(x + index + WIDTH, mask=col < WIDTH, other=0.).to(tl.float32)
    # HF uses a separate SiLU module, rounding its result before multiplication.
    activated = (gate * tl.sigmoid(gate)).to(x.dtype.element_ty).to(tl.float32)
    tl.store(out + row * WIDTH + col, activated * up, mask=col < WIDTH)


class HuginnSiluAndMul(nn.Module):
    def forward(self, gate_up):
        rows, doubled_width = gate_up.shape
        width = doubled_width // 2
        out = gate_up.new_empty((rows, width))
        if rows:
            _silu_mul[(rows, triton.cdiv(width, 256))](gate_up, out, width, 256)
        return out


@triton.jit
def _norm_weighted(x, w, N: tl.constexpr, EPS: tl.constexpr, dtype: tl.constexpr):
    scale = tl.rsqrt(tl.sum(x * x, axis=0) / N + EPS)
    return ((x * scale).to(dtype).to(tl.float32) * w).to(dtype)


@triton.jit
def _sandwich_norm(x, residual, weight, next_weight, out, next_out, N: tl.constexpr, BLOCK: tl.constexpr,
                   EPS: tl.constexpr, ADD: tl.constexpr, CHAIN: tl.constexpr):
    col = tl.arange(0, BLOCK)
    ix = tl.program_id(0) * N + col
    valid = col < N
    dtype = x.dtype.element_ty
    values = tl.load(x + ix, mask=valid, other=0.).to(tl.float32)
    if ADD:
        skip = tl.load(residual + ix, mask=valid, other=0.).to(tl.float32)
        values = (values + skip).to(dtype).to(tl.float32)
    w = tl.load(weight + col, mask=valid, other=0.).to(tl.float32)
    y = _norm_weighted(values, w, N, EPS, dtype)
    tl.store(out + ix, y, mask=valid)
    if CHAIN:
        w = tl.load(next_weight + col, mask=valid, other=0.).to(tl.float32)
        z = _norm_weighted(y.to(tl.float32), w, N, EPS, dtype)
        tl.store(next_out + ix, z, mask=valid)


class HuginnRMSNorm(nn.Module):
    """Checkpoint rounding at width 5280, including the adjacent sandwich norms."""

    def __init__(self, config):
        super().__init__()
        self.eps = config.norm_eps
        self.weight = nn.Parameter(torch.ones(config.hidden_size))

    def forward(self, x, residual=None, next_norm=None):
        y = torch.empty_like(x)
        z = y if next_norm is None else torch.empty_like(x)
        if x.shape[0]:
            _sandwich_norm[(x.shape[0],)](
                x, residual if residual is not None else x, self.weight,
                self.weight if next_norm is None else next_norm.weight, y, z,
                x.shape[-1], triton.next_power_of_2(x.shape[-1]), self.eps,
                residual is not None, next_norm is not None,
                num_warps=4, enable_fp_fusion=False,
            )
        return y if next_norm is None else (y, z)


def rotate_qk_in_place(qkv, bias, freqs, positions):
    heads, dim = bias.shape[-2:]
    if qkv.shape[0]:
        _bias_rope[(qkv.shape[0], 2 * heads)](
            qkv, bias, freqs, positions, heads, dim, triton.next_power_of_2(dim // 2),
            num_warps=2, enable_fp_fusion=False,
        )
