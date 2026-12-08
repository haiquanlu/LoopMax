"""Noncausal attention of sixteen draft rows over a request's KV prefix and the rows themselves.

The prefix is read in place through the request's page table. Committed positions come from the
target's full-depth KV, positions that are only shallow-verified so far from its shallow KV.
A head width that is not a power of two is padded to one (PAD) with masked loads.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _accumulate(q, k, v, mask, prev_max, denom, acc, SCALE: tl.constexpr):
    scores = tl.dot(q, k) * SCALE
    scores = tl.where(mask[None, :], scores, -float("inf"))
    new_max = tl.maximum(tl.max(scores, 1), prev_max)
    alpha = tl.exp(prev_max - new_max)
    weights = tl.exp(scores - new_max[:, None])
    return (new_max, denom * alpha + tl.sum(weights, 1),
            acc * alpha[:, None] + tl.dot(weights.to(v.dtype), v))


@triton.jit
def _dual_attention(qp, kp, vp, kf, vf, ks, vs, slots, visible, committed, out,
                    partial, maxima, denominators,
                    Q_STRIDE: tl.constexpr, K_STRIDE: tl.constexpr, V_STRIDE: tl.constexpr,
                    KF_STRIDE: tl.constexpr, VF_STRIDE: tl.constexpr,
                    KS_STRIDE: tl.constexpr, VS_STRIDE: tl.constexpr,
                    QHEADS: tl.constexpr, KVHEADS: tl.constexpr, DIM: tl.constexpr, PAD: tl.constexpr,
                    WIDTH: tl.constexpr, TILE: tl.constexpr, SCALE: tl.constexpr,
                    SPLITS: tl.constexpr, ALIGNED_ROWS: tl.constexpr):
    head = tl.program_id(0)
    split = tl.program_id(1)
    kv_head = head // (QHEADS // KVHEADS)
    m = tl.arange(0, WIDTH)
    d = tl.arange(0, PAD)
    live = d < DIM
    n = tl.arange(0, TILE)
    q = tl.load(qp + m[:, None] * Q_STRIDE + head * DIM + d[None, :], mask=live[None, :], other=0)

    end = tl.load(visible).to(tl.int32)
    boundary = tl.load(committed).to(tl.int32)
    prev_max = tl.full((WIDTH,), -float("inf"), tl.float32)
    denom = tl.zeros((WIDTH,), tl.float32)
    acc = tl.zeros((WIDTH, PAD), tl.float32)
    if SPLITS == 1:
        begin = 0
        stop = end
    else:
        tiles = tl.cdiv(end, TILE)
        begin = (tiles * split // SPLITS) * TILE
        stop = (tiles * (split + 1) // SPLITS) * TILE
    for start in range(begin, stop, TILE):
        pos = start + n
        valid = pos < end
        physical = tl.load(slots + pos, mask=valid, other=0).to(tl.int64)
        # A native cache can pad each physical row. The head coordinates
        # stay contiguous, but the row strides come from the actual views.
        history = pos < boundary
        kbase = tl.where(history, kf + physical * KF_STRIDE, ks + physical * KS_STRIDE)
        vbase = tl.where(history, vf + physical * VF_STRIDE, vs + physical * VS_STRIDE)
        if ALIGNED_ROWS:
            # Selecting per-token full/shallow pointers hides their common alignment
            # from Triton. Preserve it for vectorized, asynchronous KV loads.
            kbase = tl.multiple_of(kbase, 16)
            vbase = tl.multiple_of(vbase, 16)
        keys = tl.load(kbase[None, :] + kv_head * DIM + d[:, None],
                       mask=valid[None, :] & live[:, None], other=0)
        values = tl.load(vbase[:, None] + kv_head * DIM + d[None, :],
                         mask=valid[:, None] & live[None, :], other=0)
        prev_max, denom, acc = _accumulate(q, keys, values, valid, prev_max, denom, acc, SCALE)
    # Same-position training exposes all 16 local draft rows to every query.
    if SPLITS == 1 or split == SPLITS - 1:
        k = tl.load(kp + m[None, :] * K_STRIDE + kv_head * DIM + d[:, None], mask=live[:, None], other=0)
        v = tl.load(vp + m[:, None] * V_STRIDE + kv_head * DIM + d[None, :], mask=live[None, :], other=0)
        prev_max, denom, acc = _accumulate(q, k, v, m < WIDTH, prev_max, denom, acc, SCALE)
    if SPLITS == 1:
        tl.store(out + (m[:, None] * QHEADS + head) * DIM + d[None, :], acc / denom[:, None], mask=live[None, :])
    else:
        idx = (head * WIDTH + m) * SPLITS + split
        tl.store(maxima + idx, prev_max)
        tl.store(denominators + idx, denom)
        tl.store(partial + idx[:, None] * PAD + d[None, :], acc)


@triton.jit
def _combine(partial, maxima, denominators, output, HEADS: tl.constexpr, WIDTH: tl.constexpr,
             DIM: tl.constexpr, PAD: tl.constexpr, SPLITS: tl.constexpr):
    head = tl.program_id(0)
    row = tl.program_id(1)
    split = tl.arange(0, SPLITS)
    d = tl.arange(0, PAD)
    idx = (head * WIDTH + row) * SPLITS + split
    mx = tl.load(maxima + idx)
    alpha = tl.exp(mx - tl.max(mx, 0))
    den = tl.sum(alpha * tl.load(denominators + idx), 0)
    values = tl.load(partial + idx[:, None] * PAD + d[None, :])
    result = tl.sum(alpha[:, None] * values, 0) / den
    tl.store(output + (row * HEADS + head) * DIM + d, result, mask=d < DIM)


@triton.jit
def _batch_dual(q, k, v, kf, vf, ks, vs, slots, visible, committed, out,
                partial, maxima, denoms,
                QB: tl.constexpr, KB: tl.constexpr, VB: tl.constexpr,
                QR: tl.constexpr, KR: tl.constexpr, VR: tl.constexpr,
                KF: tl.constexpr, VF: tl.constexpr, KS: tl.constexpr, VS: tl.constexpr,
                SLOT_ROW: tl.constexpr, VIS_STRIDE: tl.constexpr, COM_STRIDE: tl.constexpr,
                HEADS: tl.constexpr, KVHEADS: tl.constexpr, DIM: tl.constexpr, PAD: tl.constexpr,
                WIDTH: tl.constexpr, SPLITS: tl.constexpr, CUTOFF: tl.constexpr,
                SCALE: tl.constexpr, ALIGNED: tl.constexpr):
    row = tl.program_id(2)
    q, k, v = q + row * QB, k + row * KB, v + row * VB
    visible = visible + row * VIS_STRIDE
    committed = committed + row * COM_STRIDE
    slots = slots + row * SLOT_ROW
    out = out + row * WIDTH * HEADS * DIM
    base = row * HEADS * WIDTH * SPLITS
    partial, maxima, denoms = partial + base * PAD, maxima + base, denoms + base
    if tl.load(visible) < CUTOFF:
        if tl.program_id(1) == 0:
            _dual_attention(q, k, v, kf, vf, ks, vs, slots, visible, committed, out,
                            partial, maxima, denoms, QR, KR, VR, KF, VF, KS, VS,
                            HEADS, KVHEADS, DIM, PAD, WIDTH, 64, SCALE, 1, ALIGNED)
    else:
        _dual_attention(q, k, v, kf, vf, ks, vs, slots, visible, committed, out,
                        partial, maxima, denoms, QR, KR, VR, KF, VF, KS, VS,
                        HEADS, KVHEADS, DIM, PAD, WIDTH, 64, SCALE, SPLITS, ALIGNED)


@triton.jit
def _batch_combine(partial, maxima, denoms, out, visible, VIS_STRIDE: tl.constexpr,
                   HEADS: tl.constexpr, DIM: tl.constexpr, PAD: tl.constexpr, WIDTH: tl.constexpr,
                   SPLITS: tl.constexpr, CUTOFF: tl.constexpr):
    row = tl.program_id(2)
    if tl.load(visible + row * VIS_STRIDE) >= CUTOFF:
        base = row * HEADS * WIDTH * SPLITS
        _combine(partial + base * PAD, maxima + base, denoms + base,
                 out + row * WIDTH * HEADS * DIM, HEADS, WIDTH, DIM, PAD, SPLITS)


def _aligned(cache):
    # Check actual view addresses (including storage offsets). Both the base
    # and every row offset must preserve the hint for either source of K and V.
    return all(t.data_ptr() % (16 * t.element_size()) == 0 and t.stride(0) % 16 == 0 for t in cache)


def split_scratch(device, heads, dim, *, batch=None, splits=8):
    """Partial sums of a prefix read in `splits` parts: (values, maxima, denominators)."""
    layout = (heads, 16, splits) if batch is None else (batch, heads, 16, splits)
    return (torch.empty((*layout, triton.next_power_of_2(dim)), device=device, dtype=torch.float32),
            torch.empty(layout, device=device, dtype=torch.float32),
            torch.empty(layout, device=device, dtype=torch.float32))


def attend_block(q, k, v, full, shallow, slots, visible, committed, scaling, *, scratch=None):
    """One request: q is [16, heads, dim]; `full` and `shallow` are the (K, V) planes of the prefix."""
    width, heads, dim = q.shape
    kv_heads = k.shape[1]
    if width != 16 or heads % kv_heads:
        raise ValueError("Expected 16 draft rows with ordinary grouped-query attention")
    output = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    splits = scratch[1].shape[-1] if scratch is not None else 1
    buffers = scratch if scratch is not None else (output, output, output)
    cache = (*full, *shallow)
    pad = triton.next_power_of_2(dim)
    _dual_attention[(heads, splits)](
        q, k, v, *cache, slots, visible, committed, output, *buffers,
        q.stride(0), k.stride(0), v.stride(0), *(t.stride(0) for t in cache),
        heads, kv_heads, dim, pad, width, 64, scaling, splits, _aligned(cache), num_warps=4,
    )
    if scratch is not None:
        _combine[(heads, width)](*buffers, output, heads, width, dim, pad, splits, num_warps=4)
    return output


def attend_blocks(q, k, v, full, shallow, slots, visible, committed, scaling, scratch, cutoff):
    """One block per lane: q is [lanes, 16, heads, dim]. A prefix of `cutoff` rows or more is read in parts."""
    batch, width, heads, dim = q.shape
    splits = scratch[1].shape[-1]
    out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    cache = (*full, *shallow)
    pad = triton.next_power_of_2(dim)
    _batch_dual[(heads, splits, batch)](
        q, k, v, *cache, slots, visible, committed, out, *scratch,
        q.stride(0), k.stride(0), v.stride(0), q.stride(1), k.stride(1), v.stride(1),
        *(t.stride(0) for t in cache), slots.stride(0), visible.stride(0), committed.stride(0),
        heads, k.shape[2], dim, pad, width, splits, cutoff, scaling, _aligned(cache), num_warps=4,
    )
    _batch_combine[(heads, width, batch)](*scratch, out, visible, visible.stride(0),
                                         heads, dim, pad, width, splits, cutoff, num_warps=4)
    return out
