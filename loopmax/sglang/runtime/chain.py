"""Several blocks per lane in one round.

Block j+1 of a lane is computed in the sixteen KV slots after block j's. Its logical prefix is
the committed history plus the rows each earlier block keeps (its anchor and the drafts the
shallow stage matched), so its page table skips a gap of unkept slots after every earlier block.

The full stage then verifies every block at once and walks each lane's chain: it leaves a block
for the next one only where it accepted exactly the shallow-matched prefix and predicts the next
block's anchor. A round therefore never commits fewer tokens than its first block alone. After
the walk, the lane's slot map is reordered once so that the rows it committed are contiguous.
"""

import torch
import triton
import triton.language as tl

from .packed import Stage


@triton.jit
def _bind_chain(table, req_rows, prefixes, cuts, gaps, widths, starts, pages, positions, locations, ends,
                row_stride: tl.constexpr, context: tl.constexpr, seqs: tl.constexpr, levels: tl.constexpr,
                tile: tl.constexpr, q_tile: tl.constexpr):
    """The packed binder for sequences that skip `gaps[l]` slots from logical position `cuts[l]` on."""
    seq, chunk = tl.program_id(0), tl.program_id(1)
    row = tl.load(req_rows + seq).to(tl.int64)
    prefix = tl.load(prefixes + seq)
    width = tl.load(widths + seq)
    col = chunk * tile + tl.arange(0, tile)
    source = col
    own = prefix
    for level in tl.static_range(levels):
        cut = tl.load(cuts + level * seqs + seq)
        gap = tl.load(gaps + level * seqs + seq)
        source += tl.where(col >= cut, gap, 0)
        own += gap
    live = col < prefix + width
    physical = tl.load(table + row * row_stride + source, live, 0)
    tl.store(pages + seq * context + col, physical, live)
    if chunk == 0:
        j = tl.arange(0, q_tile)
        slot = tl.load(table + row * row_stride + own + j, j < width, 0)
        start = tl.load(starts + seq)
        tl.store(positions + start + j, prefix + j, j < width)
        tl.store(locations + start + j, slot, j < width)
        tl.store(ends + seq, prefix + width)


class ChainStage(Stage):
    """A packed stage whose sequences may skip the slot gaps of earlier blocks in their chain."""

    def __init__(self, rt, widths, levels, max_width=None):
        super().__init__(rt, widths, max_width)
        self.levels = levels
        self.cuts = torch.full((levels, len(widths)), rt.context, dtype=torch.int32, device=rt.device)
        self.gaps = torch.zeros((levels, len(widths)), dtype=torch.int32, device=rt.device)

    def bind(self):
        b, rt = self.batch, self.rt
        seqs = self.rows.numel()
        _bind_chain[(seqs, triton.cdiv(rt.context, 128))](
            rt.table, self.rows, self.prefix, self.cuts, self.gaps, b.extend_seq_lens, b.extend_start_loc,
            self.pages, b.positions, b.out_cache_loc, b.seq_lens, rt.table.stride(0), rt.context, seqs,
            self.levels, 128, triton.next_power_of_2(self.meta.max_seq_len_q))


@triton.jit
def _walk(ids, predictions, blocks, match, limits, lengths, output, accepted, anchors, next_lengths, caps, used,
          lanes: tl.constexpr, depth: tl.constexpr, width: tl.constexpr, tile: tl.constexpr):
    """Commit along each lane's chain; `blocks[level, lane]` is the first row of its block or -1."""
    lane = tl.program_id(0)
    i = tl.arange(0, 16)
    j = tl.arange(0, tile)
    tokens = tl.zeros((tile,), tl.int64)
    count = lane * 0
    proposed = lane * 0
    walked = lane * 0
    last = tl.load(predictions + lane * 0)
    alive = lane >= 0
    for level in tl.static_range(depth):
        start = tl.load(blocks + level * lanes + lane)
        here = alive & (start >= 0)
        base = tl.maximum(start, 0)
        pred = tl.load(predictions + base + i, here & (i < 16), other=-2)
        draft = tl.load(ids + base + i + 1, here & (i < 15), other=-1)
        if level == 0:
            cap = tl.load(limits + lane)
        else:
            cap = lane * 0 + 16
        first = tl.min(tl.where((i >= cap - 1) | (pred != draft), i, 16), axis=0)
        take = first + 1
        if level + 1 < depth:
            m = tl.load(match + level * lanes + lane)
            following = tl.load(blocks + (level + 1) * lanes + lane)
            anchor = tl.load(ids + tl.maximum(following, 0))
            boundary = tl.sum(tl.where(i == m, pred, 0), axis=0)
            follow = here & (following >= 0) & (first == m) & (boundary == anchor)
            take = tl.where(follow, m + 1, take)
        offset = j - count
        mine = here & (offset >= 0) & (offset < take)
        tokens = tl.where(mine, tl.load(predictions + base + offset, mine, other=0), tokens)
        last = tl.where(here, tl.sum(tl.where(i == take - 1, pred, 0), axis=0), last)
        proposed = tl.where(here, count + cap - 1, proposed)
        count += tl.where(here, take, 0)
        walked += here.to(tl.int32)
        if level + 1 < depth:
            alive = follow
    tl.store(output + lane * width + j, tokens, j < width)
    tl.store(accepted + lane, count)
    tl.store(anchors + lane, last)
    tl.store(next_lengths + lane, tl.load(lengths + lane) + count)
    tl.store(caps + lane, proposed)
    tl.store(used + lane, walked)


def walk_chain(ids, predictions, blocks, match, limits, lengths, depth):
    """Accept along each lane's chain of up to `depth` blocks.

    Returns the output IDs [lanes, depth * 16], the accepted lengths, the new anchors, the new
    sequence lengths, the drafts each lane offered, and the blocks each lane walked.
    """
    lanes, width = lengths.numel(), depth * 16
    output = torch.empty((lanes, width), dtype=torch.long, device=ids.device)
    accepted, next_lengths, caps, used = (torch.empty_like(lengths) for _ in range(4))
    anchors = torch.empty(lanes, dtype=torch.long, device=ids.device)
    _walk[(lanes,)](ids, predictions, blocks, match, limits, lengths, output, accepted, anchors, next_lengths,
                    caps, used, lanes, depth, width, triton.next_power_of_2(width), num_warps=1)
    return output, accepted, anchors, next_lengths, caps, used


@triton.jit
def _adopt_chain(table, req_rows, prefixes, match, used, row_stride: tl.constexpr, lanes: tl.constexpr,
                 depth: tl.constexpr, tile: tl.constexpr):
    """Put the slots of the rows the walk committed in logical order; the slots it skipped follow them."""
    lane = tl.program_id(0)
    walked = tl.load(used + lane)
    if walked > 1:
        row = tl.load(req_rows + lane).to(tl.int64)
        base = table + row * row_stride + tl.load(prefixes + lane)
        q = tl.arange(0, tile)
        inside = q < walked * 16
        kept = q < 0
        for level in tl.static_range(depth):
            keep = tl.where(level == walked - 1, 16, tl.load(match + level * lanes + lane) + 1)
            kept = kept | ((q // 16 == level) & (level < walked) & (q % 16 < keep))
        ones = kept.to(tl.int32)
        spare = (inside & (~kept)).to(tl.int32)
        before = tl.cumsum(ones, axis=0) - ones
        dest = tl.where(kept, before, tl.sum(ones, axis=0) + tl.cumsum(spare, axis=0) - spare)
        old = tl.load(base + q, inside, 0)
        tl.store(base + dest, old, inside)


def adopt_chain(table, req_rows, prefixes, match, used, depth):
    lanes = req_rows.numel()
    _adopt_chain[(lanes,)](table, req_rows, prefixes, match, used, table.stride(0), lanes, depth,
                           triton.next_power_of_2(depth * 16), num_warps=1)
