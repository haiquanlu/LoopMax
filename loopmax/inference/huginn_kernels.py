"""Fused Huginn sandwich normalization and adjacent-pair rotary KV writes."""
import torch
import triton
import triton.language as tl



@triton.jit
def _rms_row(x, weight, eps: tl.constexpr, width: tl.constexpr, dtype: tl.constexpr):
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / width + eps)
    return ((x * inv).to(dtype).to(tl.float32) * weight).to(dtype)


@triton.jit
def _sandwich_norm(X, RESIDUAL, W, NEXT_W, OUT, NEXT_OUT,
                   WIDTH: tl.constexpr, BLOCK: tl.constexpr, EPS: tl.constexpr,
                   NEXT_EPS: tl.constexpr, ADD: tl.constexpr, CHAIN: tl.constexpr):
    col = tl.arange(0, BLOCK)
    index = tl.program_id(0) * WIDTH + col
    valid = col < WIDTH
    dtype = X.dtype.element_ty
    x = tl.load(X + index, mask=valid, other=0.).to(tl.float32)
    if ADD:
        residual = tl.load(RESIDUAL + index, mask=valid, other=0.).to(tl.float32)
        x = (x + residual).to(dtype).to(tl.float32)
    weight = tl.load(W + col, mask=valid, other=0.).to(tl.float32)
    result = _rms_row(x, weight, EPS, WIDTH, dtype)
    tl.store(OUT + index, result, mask=valid)
    if CHAIN:
        weight2 = tl.load(NEXT_W + col, mask=valid, other=0.).to(tl.float32)
        onward = _rms_row(result.to(tl.float32), weight2, NEXT_EPS, WIDTH, dtype)
        tl.store(NEXT_OUT + index, onward, mask=valid)


def _normalize(x, norm, residual=None, next_norm=None):
    rows, width = x.shape
    result = torch.empty_like(x)
    onward = torch.empty_like(x) if next_norm is not None else result
    _sandwich_norm[(rows,)](
        x, x if residual is None else residual, norm.weight,
        norm.weight if next_norm is None else next_norm.weight, result, onward,
        width, triton.next_power_of_2(width), norm.eps,
        0. if next_norm is None else next_norm.eps, residual is not None,
        next_norm is not None, num_warps=4, enable_fp_fusion=False)
    return result, onward


@triton.jit(do_not_specialize=["capacity"], do_not_specialize_on_alignment=["capacity"])
def _huginn_rotate_store(QKV, BIAS, FREQS, POSITIONS, SLOTS, STAGES, BANK, QOUT,
                         capacity, HEADS: tl.constexpr, D: tl.constexpr, DEPTHS: tl.constexpr,
                         STAGE_MAJOR: tl.constexpr = False):
    row, head = tl.program_id(0), tl.program_id(1)
    dim = tl.arange(0, triton.next_power_of_2(D))
    valid = dim < D
    partner = dim ^ 1
    sign = tl.where((dim % 2) == 0, -1., 1.)
    # The released checkpoint pairs adjacent channels and stores cos/sin
    # interleaved. fetch the angle for this lane's actual token position.
    angle = tl.load(POSITIONS + row) * D + (dim // 2) * 2
    cos = tl.load(FREQS + angle, mask=valid, other=0.).to(tl.float32)
    sin = tl.load(FREQS + angle + 1, mask=valid, other=0.).to(tl.float32)
    width = HEADS * D
    qbase = row * 3 * width + head * D
    bias_base = head * D
    dtype = QKV.dtype.element_ty
    x = tl.load(QKV + qbase + dim, mask=valid, other=0.).to(tl.float32)
    partner_x = tl.load(QKV + qbase + partner, mask=valid, other=0.).to(tl.float32)
    bias = tl.load(BIAS + bias_base + dim, mask=valid, other=0.).to(tl.float32)
    partner_bias = tl.load(BIAS + bias_base + partner, mask=valid, other=0.).to(tl.float32)
    x = (x + bias).to(dtype).to(tl.float32)
    partner_x = (partner_x + partner_bias).to(dtype).to(tl.float32)
    tl.store(QOUT + (row * HEADS + head) * D + dim, x * cos + sign * partner_x * sin, mask=valid)
    slot = tl.load(SLOTS + row)
    if slot >= 0:
        x = tl.load(QKV + qbase + width + dim, mask=valid, other=0.).to(tl.float32)
        partner_x = tl.load(QKV + qbase + width + partner, mask=valid, other=0.).to(tl.float32)
        bias = tl.load(BIAS + width + bias_base + dim, mask=valid, other=0.).to(tl.float32)
        partner_bias = tl.load(BIAS + width + bias_base + partner, mask=valid, other=0.).to(tl.float32)
        x = (x + bias).to(dtype).to(tl.float32)
        partner_x = (partner_x + partner_bias).to(dtype).to(tl.float32)
        stage = tl.load(STAGES + row)
        stride = capacity.to(tl.int64)
        if STAGE_MAJOR:
            dest = ((stage * HEADS + head) * stride + slot) * D + dim
        else:
            dest = ((head * stride + slot) * DEPTHS + stage) * D + dim
        tl.store(BANK + dest, x * cos + sign * partner_x * sin, mask=valid)
        v = tl.load(QKV + qbase + 2 * width + dim, mask=valid, other=0.)
        tl.store(BANK + HEADS * stride * DEPTHS * D + dest, v, mask=valid)
