"""Decode rounds of the multi-request runtime.

A round advances every running request (lane) by one verification window. It is a short chain
of captured CUDA graphs:

* front: the drafter and the shallow stage on one 16-row block per lane, and the shallow
  verdict on every block. Waiting prompts ride in the same shallow execution as extra
  sequences (the slab), so admitting a request costs rows in stages that run anyway.
* extend, at most `depth - 1` times: when at least half of the lanes have `MIN_MATCH` or more
  matched drafts in their last block, every lane that can use one gets another block, drafted
  from its own shallow boundary and shallow-verified.
* finish: one full-depth stage over every block of the round (and the slab). It walks each
  lane's chain and commits the verified tokens.

The host reads one integer between two graphs: how many lanes are at the gate.
"""

from collections import Counter
import logging
import os
import time

import torch
import triton
import triton.language as tl
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context

from . import BLOCK_WIDTH, MIN_MATCH
from .chain import ChainStage, adopt_chain, walk_chain
from .packed import Stage, verify_packed

logger = logging.getLogger(__name__)

# Rows of the prompt slabs a graph is captured for; a prompt batch takes the smallest that holds it.
SLABS = (128, 192, 256, 320, 384, 448, 512, 640, 768, 896, 1024, 1280, 1536, 2048)
# Prompts one slab can hold.
SLAB_SEQS = 6
# Lane counts a round is captured for; fewer lanes are padded on the padding request.
LANES = (1, 2, 4, 8, 12, 16)
MAX_DEPTH = 4


def round_depth():
    """Blocks a round may chain per lane. LOOPMAX_BLOCKS=1 turns hierarchical verification off."""
    depth = int(os.environ.get("LOOPMAX_BLOCKS", "2"))
    if not 1 <= depth <= MAX_DEPTH:
        raise ValueError(f"LOOPMAX_BLOCKS must be between 1 and {MAX_DEPTH}")
    return depth


@triton.jit
def _gate(candidates, predictions, eos, packet, num_stops: tl.constexpr):
    """Per lane: matched drafts, the shallow stage's token after them, and whether that token stops."""
    lane = tl.program_id(0)
    i = tl.arange(0, 16)
    token = tl.load(predictions + lane * 16 + i)
    candidate = tl.load(candidates + lane * 15 + i, i < 15, other=-1)
    stop_ids = tl.load(eos + lane * num_stops + tl.arange(0, num_stops))
    stopped = tl.sum((token[:, None] == stop_ids[None, :]).to(tl.int32), axis=1) != 0
    match = (i < 15) & (candidate == token)
    first = tl.min(tl.where(stopped | (~match), i, 16), axis=0)
    tl.store(packet + lane * 3, first + tl.sum(((i == first) & match).to(tl.int32), axis=0))
    tl.store(packet + lane * 3 + 1, tl.sum(tl.where(i == first, token, 0), axis=0))
    tl.store(packet + lane * 3 + 2, tl.sum(((i == first) & stopped).to(tl.int32), axis=0))


@torch.inference_mode()
def capture(rt, body, pool):
    """Warm up and capture `body` on a private stream; returns the graph and the body's outputs."""
    backend, device = rt.backend, rt.device
    previous = backend.forward_metadata
    stream = torch.cuda.Stream(device=device)
    current = torch.cuda.current_stream(device)
    stream.wait_stream(current)
    try:
        with torch.cuda.stream(stream):
            body()
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream, pool=pool):
                out = body()
    finally:
        current.wait_stream(stream)
        backend.forward_metadata = previous
    return graph, out


class Slab:
    """Prompt rows of up to `seqs` waiting requests, and one filler sequence on the padding request."""

    def __init__(self, rt, rows, seqs):
        self.rows, self.seqs = rows, seqs
        self.filler = [1] * seqs + [rows - seqs]
        self.ids = torch.zeros(rows, dtype=torch.long, device=rt.device)
        self.req_rows = torch.zeros(seqs + 1, dtype=torch.long, device=rt.device)
        self.widths = torch.tensor(self.filler, dtype=torch.int32, device=rt.device)

    def load(self, ids, rows, widths):
        self.ids.copy_(ids)
        self.req_rows.copy_(rows)
        self.widths.copy_(widths)

    def write(self, stage, blocks):
        """Place the slab's sequences after `blocks` 16-row sequences of a stage."""
        stage.rows[blocks:].copy_(self.req_rows)
        stage.widths[blocks:].copy_(self.widths)
        stage.set_widths()
        stage.batch.input_ids[blocks * BLOCK_WIDTH:].copy_(self.ids)

    def last_rows(self, stage, blocks):
        """The last prompt row of each slab sequence: it predicts that request's first token."""
        return (stage.cu[blocks + 1:blocks + 1 + self.seqs] - 1).long()

    def first_tokens(self, rt, stage, hidden, blocks):
        last = self.last_rows(stage, blocks)
        return rt.project_rows(stage.batch, stage.batch.input_ids.index_select(0, last), hidden.index_select(0, last))


class Prefill:
    """Prompts alone: a slab through both stages in one graph."""

    def __init__(self, rt, rows, seqs, pool):
        self.runtime = rt
        self.slab = Slab(rt, rows, seqs)
        self.stage = Stage(rt, self.slab.filler, max_width=rows)
        self.graph, self.tokens = capture(rt, self._forward, pool)

    def _forward(self):
        rt, slab, stage = self.runtime, self.slab, self.stage
        slab.write(stage, 0)
        stage.bind()
        with stage.active():
            carried, _ = rt.forward_stage(stage.batch, None, False)
            hidden, _ = rt.forward_stage(stage.batch, carried, False)
            return slab.first_tokens(rt, stage, hidden, 0)


def slab_layout(rt, slabs, seqs, ids, rows, lens):
    """Smallest slab holding complete prompts of `lens` rows: (slab, padded ids, rows, widths), or None."""
    total, count = sum(lens), len(lens)
    spare = seqs - count
    slab = next((s for s in slabs if s >= total + spare + 1), None) if spare >= 0 else None
    if slab is None:
        return None
    widths = list(lens) + [1] * spare + [slab - total - spare]
    return (slab, torch.nn.functional.pad(ids, (0, slab - total)),
            torch.nn.functional.pad(rows, (0, seqs + 1 - count)), rt._tensor(widths, torch.int32))


class Round:
    """The graphs of one round shape: `size` lanes, a slab of `slab_rows` prompt rows, `stop_width` stop IDs."""

    @torch.inference_mode()
    def __init__(self, rt, depth, size, slab_rows, stop_width, pool):
        self.runtime, self.depth, self.size, self.num_stops = rt, depth, size, stop_width
        n, device, levels = size, rt.device, depth - 1
        # Inputs of a round. The graphs keep reading these addresses whichever requests run.
        self.anchors = torch.zeros(n, dtype=torch.long, device=device)
        self.rows = torch.zeros(n, dtype=torch.long, device=device)
        self.visible = torch.zeros(n, dtype=torch.int32, device=device)
        self.eos = torch.full((n, stop_width), -1, dtype=torch.int32, device=device)
        self.limit = torch.full((n,), BLOCK_WIDTH, dtype=torch.int32, device=device)  # rows of the first block
        self.room = torch.full((n,), depth, dtype=torch.int32, device=device)  # blocks a lane may chain
        self.lane_ids = torch.arange(n, device=device)
        # The shallow verdict per level: matched drafts, the boundary token, whether the lane may go on.
        self.match = torch.zeros((depth, n), dtype=torch.int32, device=device)
        self.anchor = torch.zeros((depth, n), dtype=torch.long, device=device)
        self.open = torch.zeros((depth, n), dtype=torch.bool, device=device)
        self.gated = torch.zeros(depth, dtype=torch.int32, device=device)  # lanes at the gate, read by the host
        # Logical end of the rows each block keeps, and the slots it leaves unused after them.
        self.cut = torch.full((levels, n), rt.context, dtype=torch.int32, device=device)
        self.gap = torch.zeros((levels, n), dtype=torch.int32, device=device)
        self.slab = Slab(rt, slab_rows, SLAB_SEQS) if slab_rows else None
        filler = self.slab.filler if self.slab else []
        max_width = max(slab_rows, BLOCK_WIDTH) if self.slab else None
        self.first = Stage(rt, [BLOCK_WIDTH] * n + filler, max_width)
        self.stages = {level: ChainStage(rt, [BLOCK_WIDTH] * n, levels) for level in range(1, depth)}
        self.deeps = {level: ChainStage(rt, [BLOCK_WIDTH] * n * (level + 1) + filler, levels, max_width)
                      for level in range(1, depth)}
        self.front, self.state = capture(rt, self._front, pool)
        # Capturing records the front without running it. Replay it once so the graphs that
        # follow warm up on real verdicts instead of uninitialized graph memory.
        self.front.replay()
        self.extends, self.carried = {}, {}
        self.finishes = {0: capture(rt, self._finish_first, pool)}
        for level in range(1, depth):
            self.extends[level], self.carried[level] = capture(rt, lambda: self._extend(level), pool)
            self.finishes[level] = capture(rt, lambda: self._finish(level), pool)

    def load(self, anchors, rows, lengths, eos, limit, room):
        self.anchors.copy_(anchors)
        self.rows.copy_(rows)
        self.visible.copy_(lengths)
        self.eos.copy_(eos)
        self.limit.copy_(limit)
        self.room.copy_(room)

    def _verdict(self, level, candidates, shallow, has):
        """Record the shallow stage's verdict on one level's blocks; `has` marks lanes that have one."""
        n = self.size
        packet = torch.empty((n, 3), dtype=torch.int32, device=self.runtime.device)
        _gate[(n,)](candidates, shallow, self.eos, packet, self.num_stops, num_warps=1)
        match, anchor, stop = packet.unbind(1)
        usable = (stop == 0) & (self.room > level + 1)
        if has is not None:
            usable = usable & has
            match = torch.where(has, match, 0)
        self.match[level].copy_(match)
        self.anchor[level].copy_(anchor)
        self.open[level].copy_(usable)
        if level + 1 < self.depth:
            keep = match + 1
            self.cut[level].copy_((self.visible if level == 0 else self.cut[level - 1]) + keep)
            self.gap[level].copy_(BLOCK_WIDTH - keep)
        self.gated[level].copy_((usable & (match >= MIN_MATCH)).sum())

    # ---- front: the drafter and the shallow stage on every lane's first block (and the slab)
    def _front(self):
        rt, n, slab, first = self.runtime, self.size, self.slab, self.first
        rows16 = n * BLOCK_WIDTH
        first.rows[:n].copy_(self.rows)
        first.prefix[:n].copy_(self.visible)
        if slab:
            slab.write(first, n)
        first.bind()
        ids = first.batch.input_ids
        with first.active():
            candidates = rt.drafter.propose_blocks(self.anchors, first.pages[:n], self.visible, self.visible)
            block = ids[:rows16].view(n, BLOCK_WIDTH)
            block[:, 0].copy_(self.anchors)
            block[:, 1:].copy_(candidates)
            carried, _ = rt.forward_stage(first.batch, None, False)
            if self.depth > 1:
                self._verdict(0, candidates, rt.project_rows(first.batch, ids[:rows16], carried[:rows16]), None)
        return ids, carried

    # ---- a further level: draft from each lane's shallow boundary, then the shallow stage on the new blocks
    def _extend(self, level):
        rt, n = self.runtime, self.size
        stage = self.stages[level]
        ok = self.open[level - 1]
        # A block its lane cannot use is parked on the padding request (row zero).
        prefix = torch.where(ok, self.cut[level - 1], 0)
        committed = torch.where(ok, self.visible, 0)
        stage.rows.copy_(torch.where(ok, self.rows, 0))
        stage.prefix.copy_(prefix)
        stage.cuts[:level].copy_(torch.where(ok, self.cut[:level], rt.context))
        stage.gaps[:level].copy_(torch.where(ok, self.gap[:level], 0))
        stage.bind()
        anchor = self.anchor[level - 1]
        with stage.active():
            candidates = rt.drafter.propose_blocks(anchor, stage.pages, prefix, committed)
            block = stage.batch.input_ids.view(n, BLOCK_WIDTH)
            block[:, 0].copy_(anchor)
            block[:, 1:].copy_(candidates)
            carried, shallow = rt.forward_stage(stage.batch, None, True)
        self._verdict(level, candidates, shallow, ok)
        return carried

    # ---- finish: the full stage over every block, the walk along each lane's chain
    def _finish_first(self):
        """A round that stopped after its first blocks."""
        rt, n, slab, first = self.runtime, self.size, self.slab, self.first
        rows16 = n * BLOCK_WIDTH
        ids, carried = self.state
        with first.active():
            hidden, _ = rt.forward_stage(first.batch, carried, False)
            predictions = rt.project_rows(first.batch, ids[:rows16], hidden[:rows16])
            out = verify_packed(ids[:rows16], predictions, first.batch.extend_start_loc[:n], self.limit,
                                None, self.anchors, self.visible, BLOCK_WIDTH)
            if slab:
                return (*out, self.limit - 1, slab.first_tokens(rt, first, hidden, n))
        return (*out, self.limit - 1)

    def _finish(self, levels):
        """A round with `levels` further levels: the full stage on all of its blocks, then the walk."""
        rt, n, slab = self.runtime, self.size, self.slab
        depth, deep = levels + 1, self.deeps[levels]
        rows16, blocks = n * BLOCK_WIDTH, n * depth
        lane_rows = blocks * BLOCK_WIDTH
        first_ids, first_carried = self.state
        ids = deep.batch.input_ids
        deep.rows[:n].copy_(self.rows)
        deep.prefix[:n].copy_(self.visible)
        ids[:rows16].copy_(first_ids[:rows16])
        parts = [first_carried[:rows16]]
        starts = [(self.lane_ids * BLOCK_WIDTH).int()]
        for level in range(1, depth):
            stage, lo = self.stages[level], level * n
            deep.rows[lo:lo + n].copy_(stage.rows)
            deep.prefix[lo:lo + n].copy_(stage.prefix)
            deep.cuts[:, lo:lo + n].copy_(stage.cuts)
            deep.gaps[:, lo:lo + n].copy_(stage.gaps)
            ids[lo * BLOCK_WIDTH:(lo + n) * BLOCK_WIDTH].copy_(stage.batch.input_ids)
            parts.append(self.carried[level])
            # First row of the lane's block at this level, or -1 where it has none.
            starts.append(torch.where(self.open[level - 1], (lo + self.lane_ids) * BLOCK_WIDTH, -1).int())
        if slab:
            slab.write(deep, blocks)
            parts.append(first_carried[rows16:])
        deep.bind()
        with deep.active():
            hidden, _ = rt.forward_stage(deep.batch, torch.cat(parts), False)
            predictions = rt.project_rows(deep.batch, ids[:lane_rows], hidden[:lane_rows])
            out = walk_chain(ids, predictions, torch.stack(starts), self.match, self.limit, self.visible, depth)
            adopt_chain(rt.table, self.rows, self.visible, self.match, out[-1], depth)
            if slab:
                return (*out[:5], slab.first_tokens(rt, deep, hidden, blocks))
        return out[:5]


class RoundCache:
    """Select, prewarm and replay round graphs; fuse waiting prompts into a running round."""

    def __init__(self, rt):
        self.runtime = rt
        self.cap = rt.target.runner.server_args.max_running_requests
        self.depth = round_depth()
        self.slabs = [rows for rows in SLABS if rows + 2 * BLOCK_WIDTH <= rt.context]
        # A round fused with a prefill pads to one of two lane counts, so slabs multiply few graphs.
        self.fused_sizes = sorted({max(1, self.cap // 2), self.cap})
        self.check = os.environ.get("LOOPMAX_CHECK") == "1"
        self.graphs, self.prefills = {}, {}
        self.pool = torch.cuda.graph_pool_handle()
        self.counters = Counter()

    def _size(self, lanes):
        return min(self.cap, next((size for size in LANES if size >= lanes), lanes))

    def _free(self):
        return torch.cuda.mem_get_info(self.runtime.device)[0] >= (5 << 30)

    def _entry(self, size, slab, stop_width):
        key = size, slab, stop_width
        entry = self.graphs.get(key)
        if entry is None and len(self.graphs) < 160 and self._free():
            entry = self.graphs[key] = Round(self.runtime, self.depth, size, slab, stop_width, self.pool)
        return entry

    def _prefill_entry(self, slab):
        entry = self.prefills.get(slab)
        if entry is None and self._free():
            entry = self.prefills[slab] = Prefill(self.runtime, slab, SLAB_SEQS, self.pool)
        return entry

    def prewarm(self):
        start = time.perf_counter()
        sizes = sorted({self._size(n) for n in range(1, self.cap + 1)}, reverse=True)
        for slab in (0, *self.slabs):
            for size in (sizes if not slab else sorted(self.fused_sizes, reverse=True)):
                self._entry(size, slab, 8)
        for slab in self.slabs:
            self._prefill_entry(slab)
        logger.info("Captured %d LoopMax round graphs and %d prefill graphs in %.1f s (up to %d blocks per round)",
                    len(self.graphs), len(self.prefills), time.perf_counter() - start, self.depth)

    def _layout(self, prompt):
        if any(prompt.prefix_lens):
            return None
        return slab_layout(self.runtime, self.slabs, SLAB_SEQS, prompt.input_ids, prompt.req_pool_indices,
                           list(prompt.extend_lens))

    @torch.inference_mode()
    def prefill(self, prompt):
        """First tokens of prompts that arrive while no request is decoding, or None."""
        layout = self._layout(prompt)
        entry = self._prefill_entry(layout[0]) if layout else None
        if entry is None:
            return None
        entry.slab.load(*layout[1:])
        entry.graph.replay()
        return entry.tokens[:len(prompt.extend_lens)].clone()

    @torch.inference_mode()
    def run(self, batch, prefixes, remaining, stops, reserve, prompt=None):
        """One round of the running requests, with the waiting `prompt` batch in its slab if given.

        Returns None when no round can run as it is (the caller falls back to the eager path),
        otherwise (ids, accepted, anchors, lengths, proposals, stats) and, with a prompt, the
        prompts' first tokens.
        """
        n, rt = len(prefixes), self.runtime
        stop_width = max(8, triton.next_power_of_2(max(1, max(map(len, stops)))))
        if n < 1 or min(remaining) < 1 or max(prefixes) + BLOCK_WIDTH > rt.context or stop_width > 32:
            return None
        layout = self._layout(prompt) if prompt is not None else None
        if prompt is not None and layout is None:
            return None
        # Blocks each lane may chain: every one needs sixteen KV slots and sixteen tokens of budget.
        depths = [max(1, min(self.depth, r // BLOCK_WIDTH, (rt.context - p) // BLOCK_WIDTH))
                  for p, r in zip(prefixes, remaining)]
        need = [i for i, (p, req) in enumerate(zip(prefixes, batch.reqs))
                if req.kv.kv_allocated_len < p + depths[i] * BLOCK_WIDTH]
        if need:
            # A lane with fewer than sixteen tokens left still binds a whole block. The rows past
            # its budget are scratch slots of its own and are never committed.
            try:
                reserve(need, [prefixes[i] + max(BLOCK_WIDTH, min(128, remaining[i])) for i in need], round_up=False)
            except (RuntimeError, ValueError):
                self.counters["reserve_fallbacks"] += 1
                return None
        size = next(s for s in self.fused_sizes if s >= n) if layout else self._size(n)
        entry = self._entry(size, layout[0] if layout else 0, stop_width)
        if entry is None:
            return None
        pad = size - n
        anchors, rows, lengths = batch.spec_info.bonus_tokens.reshape(n), batch.req_pool_indices, batch.seq_lens
        if pad:
            # Row zero is SGLang's reserved padding request; its slots map to the KV sink.
            anchors, rows, lengths = (torch.nn.functional.pad(t, (0, pad)) for t in (anchors, rows, lengths))
        eos = rt._tensor([list(s) + [-1] * (stop_width - len(s)) for s in stops] + [[-1] * stop_width] * pad)
        budget = rt._tensor([[min(BLOCK_WIDTH, r) for r in remaining] + [BLOCK_WIDTH] * pad, depths + [1] * pad],
                            torch.int32)
        entry.load(anchors, rows, lengths, eos, budget[0], budget[1])
        if layout:
            entry.slab.load(*layout[1:])
        entry.front.replay()
        levels = 0
        for level in range(1, max(depths)):
            # One small readback per level: the round goes deeper when half of its lanes are at the gate.
            gated = int(entry.gated[level - 1])
            if not gated or 2 * gated < n:
                break
            entry.extends[level].replay()
            levels = level
        graph, out = entry.finishes[levels]
        graph.replay()
        ids, accepted, next_anchors, next_lengths, proposals = (value[:n].clone() for value in out[:5])
        stats = [Counter(verification_rounds=1, blocks=1 + levels) for _ in range(n)]
        self.counters[f"rounds_{levels + 1}_blocks"] += 1
        dtype = batch.seq_lens.dtype
        result = ids, accepted.to(dtype), next_anchors, next_lengths.to(dtype), proposals, stats
        if self.check:
            self._shadow(batch, prefixes, ids, accepted, levels)
        if not layout:
            return result
        return result, out[5][:len(prompt.extend_lens)].clone()

    def _shadow(self, batch, prefixes, ids, counts, levels):
        """Development check (LOOPMAX_CHECK=1): recompute the committed windows in a plain packed EXTEND.

        Every committed token must be the target's greedy token for its row, and the K/V the round
        left in the committed slots must equal the recomputed K/V up to BF16 rounding: a few percent
        of a row's norm at the median, and around its norm for isolated rows of the final loop.
        """
        rt, n, c = self.runtime, len(prefixes), self.counters
        lens = counts.tolist()
        anchors = batch.spec_info.bonus_tokens.reshape(n)
        tokens = torch.cat([torch.cat((anchors[i:i + 1], ids[i, :lens[i] - 1])) for i in range(n)])
        packed = rt._batch(tokens, batch.req_pool_indices, prefixes, lens)
        pool = rt.backend.token_to_kv_pool
        planes, slots = rt.target.model.check_planes, packed.out_cache_loc
        before = [tuple(t[slots].float() for t in pool.get_kv_buffer(plane)) for plane in planes]
        with forward_context(ForwardContext(attn_backend=rt.backend), forward_batch=packed):
            rt.backend.init_forward_metadata(packed)
            carried, _ = rt.forward_stage(packed, None, False)
            final, predictions = rt.forward_stage(packed, carried, True)
        expected = torch.cat([ids[i, :lens[i]] for i in range(n)])
        where = (predictions != expected).nonzero().flatten()
        if where.numel():
            # BF16 logits step by 1/16 near 16-32, so a recomputation may break a near tie the other way.
            logits = rt.logits(packed, tokens[where], final[where]).float()
            margins = logits.gather(1, predictions[where, None]) - logits.gather(1, expected[where, None])
            c["shadow_wrong_tokens"] += where.numel()
            c["shadow_wrong_beyond_tie"] += int((margins > 0.25).sum())
        drift = []
        for pair, plane in zip(before, planes):
            for old, new in zip(pair, pool.get_kv_buffer(plane)):
                norm = old.flatten(1).norm(dim=1).clamp_min(1e-6)
                drift.append((old - new[slots].float()).flatten(1).norm(dim=1) / norm)
        drift = torch.cat(drift)
        self.max_drift = max(getattr(self, "max_drift", 0.0), float(drift.max()))
        c["shadow_rounds"] += 1
        c["shadow_deep_rounds"] += int(levels > 0)
        c["shadow_tokens"] += len(expected)
        if where.numel() or c["shadow_rounds"] % 50 == 0:
            logger.info("loopmax_round_shadow rounds=%d deep=%d tokens=%d wrong=%d wrong_beyond_tie=%d "
                        "kv_rel_err median=%.4f max=%.4f", c["shadow_rounds"], c["shadow_deep_rounds"],
                        c["shadow_tokens"], c["shadow_wrong_tokens"], c["shadow_wrong_beyond_tie"],
                        float(drift.median()), self.max_drift)


class SoloPrefill:
    """Captured prompt prefill for the single-request worker."""

    def __init__(self, rt):
        self.runtime = rt
        pool = torch.cuda.graph_pool_handle()
        start = time.perf_counter()
        self.graphs = {rows: Prefill(rt, rows, 1, pool) for rows in SLABS if rows + 2 <= rt.context}
        logger.info("Captured %d single-request prefill graphs in %.1f s", len(self.graphs),
                    time.perf_counter() - start)

    @torch.inference_mode()
    def run(self, ids, row):
        """First token of one complete prompt, or None when no slab holds it."""
        rt = self.runtime
        layout = slab_layout(rt, self.graphs, 1, ids, rt._tensor([row]), [ids.numel()])
        if layout is None:
            return None
        entry = self.graphs[layout[0]]
        entry.slab.load(*layout[1:])
        entry.graph.replay()
        return entry.tokens[:1].clone()
