"""The target's two verification stages on SGLang's native paged KV.

`run_stage` runs the shallow stage (from token IDs) or the full stage (from the rows the shallow
stage returned) of any LoopMax target. `Target` binds one request's KV slots to private graphs of
those stages for the single-request worker; the round runtime packs many requests itself.
"""

from dataclasses import replace

import torch
from sglang.srt.layers.logits_processor import LogitsMetadata
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardBatch, ForwardMode
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

from .wide_attention import wide_suffix_attention


def _verify_logits_metadata(_module, args):
    """Read out every hidden row after ordinary causal EXTEND attention."""
    input_ids, hidden, lm_head, batch, *rest = args
    metadata = LogitsMetadata.from_forward_batch(batch)
    metadata.forward_mode = ForwardMode.TARGET_VERIFY
    return input_ids, hidden, lm_head, metadata, *rest


def run_stage(model, batch, carried, project):
    """One target stage on the caller's bound attention metadata; optionally its greedy tokens."""
    carried = model.run_stage(batch, carried)
    predictions = None
    if project:
        head, ids = model.post_executor, batch.input_ids
        rows = carried[:, -model.config.hidden_size:].contiguous()
        logits = head.logits_processor(ids, rows, head.lm_head, batch).next_token_logits
        if logits.shape[0] != ids.numel():
            raise RuntimeError("Verification needs next-token logits at every live row")
        predictions = logits.argmax(dim=-1)
    return carried, predictions


class _StageGraph:
    """Replay one fixed query bucket against a mutable physical page map and prefix."""

    @torch.inference_mode()
    def __init__(self, target, batch, carried):
        self.batch = batch
        self.carried = carried
        self.slots = target._slots
        self.width = batch.input_ids.numel()
        self.offsets = torch.arange(self.width, dtype=torch.long, device=target.device)
        self.prefix = torch.zeros(1, dtype=torch.int32, device=target.device)
        batch.positions = batch.positions.clone()
        batch.out_cache_loc = batch.out_cache_loc.clone()
        batch.seq_lens = batch.seq_lens.clone()
        batch.extend_prefix_lens = self.prefix
        backend = target.runner.attn_backend
        previous = backend.forward_metadata
        self.graph = torch.cuda.CUDAGraph()
        try:
            with forward_context(ForwardContext(attn_backend=backend), forward_batch=batch):
                backend.init_forward_metadata(batch)
                self.metadata = replace(
                    backend.forward_metadata,
                    cache_seqlens_int32=batch.seq_lens,
                    cu_seqlens_q=backend.forward_metadata.cu_seqlens_q.clone(),
                    cu_seqlens_k=None,
                    page_table=self.slots.to(dtype=torch.int32, copy=True).reshape(1, -1),
                    max_seq_len_q=self.width, max_seq_len_k=self.slots.numel(),
                    scheduler_metadata=None,
                )
                backend.forward_metadata = self.metadata
                stream = torch.cuda.Stream(device=target.device)
                current = torch.cuda.current_stream(target.device)
                stream.wait_stream(current)
                with torch.cuda.stream(stream):
                    self._run(target.model)
                    stream.synchronize()
                    with torch.cuda.graph(self.graph, stream=stream):
                        self.outputs = self._run(target.model)
                current.wait_stream(stream)
        finally:
            backend.forward_metadata = previous

    def _run(self, model):
        batch = self.batch
        torch.add(self.offsets, self.prefix, out=batch.positions)
        torch.index_select(self.slots, 0, batch.positions, out=batch.out_cache_loc)
        # FA3 right-aligns query rows against prefix + bucket. Trailing scratch
        # rows are strictly in the future of every live query.
        torch.add(self.prefix, self.width, out=batch.seq_lens)
        return run_stage(model, batch, self.carried, project=True)

    def replay_rows(self, prefix):
        self.prefix.fill_(prefix)
        self.graph.replay()
        return self.outputs


class WindowStages:
    """One request's window: shallow rows are staged block by block, then verified at full depth at once."""

    def __init__(self, target):
        self.target = target
        model = target.model
        param = model.pre_executor.embed_tokens.weight
        self.ids = torch.zeros(target.context_limit, dtype=torch.long, device=target.device)
        self.carried = param.new_zeros((target.context_limit, model.stage_width))
        self.valid = 0
        self.replayed = False  # whether the last full-depth verification was a graph replay
        processor = model.post_executor.logits_processor
        with processor.register_forward_pre_hook(_verify_logits_metadata):
            ids = torch.zeros_like(self.ids[:16])
            self.shallow_graphs = {16: _StageGraph(target, target._batch(ids, 0), None)}
            self.full_graphs = {
                width: _StageGraph(target, target._batch(self.ids[:width], 0), self.carried[:width])
                for width in range(16, min(160, target.context_limit) + 1, 16)
            }

    def _eager(self, ids, prefix, carried, project):
        target = self.target
        batch = target._batch(ids, prefix)
        backend = target.runner.attn_backend
        processor = target.model.post_executor.logits_processor
        with processor.register_forward_pre_hook(_verify_logits_metadata), \
                forward_context(ForwardContext(attn_backend=backend), forward_batch=batch):
            wide = wide_suffix_attention(target, prefix, ids.numel()) if carried is not None else None
            if wide is None:
                backend.init_forward_metadata(batch)
            else:
                batch.loopmax_wide_attention = wide
            return run_stage(target.model, batch, carried, project)

    def _graph(self, graphs, prefix, bucket):
        if prefix + bucket <= self.target.context_limit:
            return graphs.get(bucket)
        return None

    @torch.inference_mode()
    def shallow(self, anchor, candidates, offset, *, project=True):
        """Shallow-verify one block starting `offset` rows into the window; returns its greedy tokens."""
        width = 1 + candidates.numel()
        end = offset + width
        prefix = self.target.cache_length + offset
        if (self.target.cache_length <= 0 or candidates.ndim != 1 or width > 16
                or not 0 <= offset <= self.valid or prefix + width > self.target.context_limit):
            raise ValueError("Invalid shallow suffix position or width")
        ids = self.ids[offset:end]
        if isinstance(anchor, torch.Tensor):
            ids[0].copy_(anchor.reshape(()))
        else:
            ids[0].fill_(anchor)
        ids[1:].copy_(candidates)
        # Very short terminal suffixes can omit the vocabulary head.
        graph = self._graph(self.shallow_graphs, prefix, 16) if width == 16 else None
        if graph is None:
            carried, predictions = self._eager(ids, prefix, None, project)
        else:
            graph.batch.input_ids.copy_(ids)
            carried, predictions = graph.replay_rows(prefix)
        self.carried[offset:end].copy_(carried)
        self.valid = end
        return predictions if project else None

    @torch.inference_mode()
    def finish(self, width):
        """Full-depth verification of the first `width` staged rows; commits nothing itself."""
        if not 1 <= width <= self.valid:
            raise ValueError("Full verification must use a contiguous staged window")
        prefix = self.target.cache_length
        ids = self.ids[:width]
        bucket = ((width + 15) // 16) * 16
        graph = self._graph(self.full_graphs, prefix, bucket)
        if graph is None:
            _, predictions = self._eager(ids, prefix, self.carried[:width], project=True)
        else:
            _, predictions = graph.replay_rows(prefix)
        self.replayed = graph is not None
        self.target.cache_length += width
        self.valid = 0
        return ids[1:], predictions[:width]


class Target:
    """Keep CUDA graph addresses stable as the scheduler assigns each new request."""

    @torch.inference_mode()
    def __init__(self, runner, *, single_request):
        self.runner = runner
        self.model = runner.model
        self.device = self.model.pre_executor.embed_tokens.weight.device
        self.model_config = runner.model_config
        if not hasattr(self.model, "run_stage") or not self.model.shallow_steps:
            raise ValueError("LoopMax requires a looped target with a shallow verification depth")
        if (runner.server_args.page_size != 1 or runner.server_args.tp_size != 1
                or getattr(runner.attn_backend, "fa_impl_ver", None) != 3):
            raise ValueError("LoopMax requires single-rank FA3 with one token per KV page")

        allocator = runner.token_to_kv_pool_allocator
        pool = runner.req_to_token_pool
        self.context_limit = min(self.model_config.context_len, pool.max_context_len,
                                 runner.max_total_num_tokens, allocator.available_size())
        if self.context_limit < 16:
            raise ValueError("LoopMax requires at least one complete 16-token window")
        self.stages = None
        self.cache_length = 0
        self._capture_rows = None
        self._capture_slots = None
        if not single_request:
            return
        self._capture_rows = pool.alloc_rows(1)
        if not self._capture_rows:
            raise RuntimeError("No free request row to capture LoopMax graphs")
        try:
            self._capture_slots = allocator.alloc(self.context_limit)
            if self._capture_slots is None:
                raise RuntimeError("No free token slots to capture LoopMax graphs")
            self._slots = self._capture_slots.clone()
            self._row = torch.tensor(self._capture_rows, dtype=torch.int64, device=self.device)
            pool.write((self._capture_rows[0], slice(0, self.context_limit)), self._slots.int())
            self._positions = torch.arange(self.context_limit, device=self.device)
            self._lengths = torch.arange(self.context_limit + 1, dtype=torch.int32, device=self.device)
            self._slot_start = int(self._slots[0])
            self._contiguous = torch.equal(self._slots, self._positions + self._slot_start)
            self.stages = WindowStages(self)
        except BaseException:
            self.release_capture_slots()
            raise

    def release_capture_slots(self):
        """Release the capture reservation after building both target and draft graphs."""
        if self._capture_slots is not None:
            self.runner.token_to_kv_pool_allocator.free(self._capture_slots)
            self._capture_slots = None
        if self._capture_rows:
            self.runner.req_to_token_pool.free_rows(self._capture_rows)
            self._capture_rows = None

    @torch.inference_mode()
    def bind_mapping(self, row, mapping, drafter):
        """Point every private graph at the real request's scheduler-owned KV slots."""
        end = mapping.numel()
        if end != self.context_limit:
            raise ValueError("LoopMax requires one full request KV reservation")
        self._row.fill_(row)
        self._slots.copy_(mapping)
        drafter.slot_indices.copy_(mapping)
        for graphs in (self.stages.shallow_graphs, self.stages.full_graphs):
            for graph in graphs.values():
                graph.metadata.page_table[0].copy_(mapping)
        self._slot_start = int(mapping[0])
        self._contiguous = torch.equal(self._slots, self._positions + self._slot_start)
        self.reset()

    def reset(self):
        self.cache_length = 0
        if self.stages is not None:
            self.stages.valid = 0

    def _batch(self, ids, prefix):
        width = ids.numel()
        end = prefix + width
        if width < 1 or end > self.context_limit:
            raise ValueError("A target EXTEND requires nonempty input within its context limit")
        batch = ForwardBatch(
            forward_mode=ForwardMode.EXTEND, batch_size=1, input_ids=ids,
            req_pool_indices=self._row, seq_lens=self._lengths[end:end + 1],
            seq_lens_cpu=torch.tensor([end], dtype=torch.int32),
            out_cache_loc=self._slots[prefix:end], seq_lens_sum=end,
            positions=self._positions[prefix:end], extend_num_tokens=width,
            extend_seq_lens=self._lengths[width:width + 1],
            extend_seq_lens_cpu=[width], extend_start_loc=self._lengths[:1],
            extend_prefix_lens=self._lengths[prefix:prefix + 1],
            extend_prefix_lens_cpu=[prefix], extend_logprob_start_lens_cpu=[width],
            is_extend_in_batch=True,
            global_num_token_non_padded_cpu=width, capture_hidden_mode=CaptureHiddenMode.NULL,
            spec_algorithm=SpeculativeAlgorithm.NONE,
        )
        # Private graph captures use ordinary EXTEND with a placeholder
        # prefix of zero; a replay can have a long history in device metadata.
        batch.loopmax_dense_prefill = False
        return batch

    @torch.inference_mode()
    def forward(self, tokens, *, verifying=False):
        """The target's whole forward on rows appended to this request; returns their logits."""
        ids = torch.as_tensor(tokens, dtype=torch.long, device=self.device)
        batch = self._batch(ids, self.cache_length)
        batch.loopmax_dense_prefill = not verifying
        backend = self.runner.attn_backend
        with forward_context(ForwardContext(attn_backend=backend), forward_batch=batch):
            backend.init_forward_metadata(batch)
            logits = self.model.forward(ids, batch.positions, batch).next_token_logits
        self.cache_length += ids.numel()
        return logits

    @torch.inference_mode()
    def verify_ids(self, ids):
        """Greedy tokens after each of `ids`, appended to the committed prefix (autoregressive tail)."""
        if (ids.ndim != 1 or self.cache_length <= 0 or ids.numel() == 0
                or ids.numel() > self.context_limit - self.cache_length):
            raise ValueError("Target suffix must fit after a nonempty committed prefix")
        processor = self.model.post_executor.logits_processor
        with processor.register_forward_pre_hook(_verify_logits_metadata):
            logits = self.forward(ids, verifying=True)
        if logits.shape[0] != ids.numel():
            raise RuntimeError("Expected one target prediction per verify token")
        return logits.argmax(dim=-1)
