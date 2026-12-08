"""The Huginn drafter: Huginn's own prelude, core and coda with attention projections of its own.

Wqkv, proj and the query/key bias of each of the eight layers are trained; norms, MLPs, the
adapter, the embedding and the head are the frozen target's. The core runs `draft_loops` times
from the position's initial state and reads the same prefix every time: committed rows from the
planes of the final recurrence and the final coda, shallow-verified rows from the planes of the
shallow recurrence and the shallow coda. The prelude has one plane for both.
"""

from safetensors import safe_open
import torch
from torch.nn import functional as F

from ..models.huginn_kernels import rotate_qk_in_place
from .draft_kernels import attend_blocks, split_scratch
from .drafter import Drafter


class HuginnDrafter(Drafter):
    # The batched kernel picks its split by the prefix it reads.
    split_graph = False

    def __init__(self, target, checkpoint_path):
        super().__init__(target, checkpoint_path)
        model = self.model
        self.loops = int(self.config.get("draft_loops", 1))
        if self.config["dtype"] != "bfloat16" or not 1 <= self.loops <= model.recurrent_steps:
            raise ValueError("Unsupported Huginn drafter checkpoint")
        pre, core, post = model.pre_executor, model.recurrent_executor, model.post_executor
        blocks = [*pre.blocks, *core.blocks, *post.blocks]
        hidden, heads, dim = model.config.hidden_size, model.config.num_attention_heads, model.config.head_dim
        shapes = {"Wqkv.weight": (3 * hidden, hidden), "proj.weight": (hidden, hidden), "qk_bias": (2, 1, heads, dim)}
        weights = []
        with safe_open(str(self.checkpoint_path / "drafter.safetensors"), framework="pt", device="cpu") as handle:
            if set(handle.keys()) != {f"attentions.{i}.{name}" for i in range(len(blocks)) for name in shapes}:
                raise ValueError("Checkpoint attention keys differ from Huginn's prelude, core and coda layers")
            for i in range(len(blocks)):
                tensors = []
                for name, shape in shapes.items():
                    entry = handle.get_slice(f"attentions.{i}.{name}")
                    if tuple(entry.get_shape()) != shape or entry.get_dtype() != "BF16":
                        raise ValueError(f"Unexpected checkpoint shape or dtype for attentions.{i}.{name}")
                    tensors.append(handle.get_tensor(f"attentions.{i}.{name}")
                                   .to(device=self.device, dtype=self.dtype).contiguous())
                weights.append(tensors)
        per_loop, coda = model.core_layers, len(post.blocks)
        shallow = model.core_start + (model.shallow_steps - 1) * per_loop
        final = model.coda_start - per_loop
        # (full, shallow) KV planes of each layer's prefix, in forward order.
        full = [*range(len(pre.blocks)), *range(final, final + per_loop),
                *range(model.coda_start, model.coda_start + coda)]
        tentative = [*range(len(pre.blocks)), *range(shallow, shallow + per_loop),
                     *range(model.coda_start + coda, model.coda_start + 2 * coda)]
        layers = [(block, *tensors, kv_full, kv_shallow) for block, tensors, kv_full, kv_shallow in
                  zip(blocks, weights, self.kv_planes(full, heads, dim), self.kv_planes(tentative, heads, dim))]
        self.prelude = layers[:len(pre.blocks)]
        self.core = layers[len(pre.blocks):len(pre.blocks) + per_loop]
        self.coda = layers[len(pre.blocks) + per_loop:]
        self.heads, self.dim, self.scaling = heads, dim, dim ** -0.5
        self.freqs = pre.blocks[0].self_attn.freqs_cis
        if target.stages is not None:
            self.setup_window()

    def _block(self, layer, hidden, positions, slots, visible, committed, scratch):
        block, wqkv, proj, bias, full, shallow = layer
        batch, width = visible.numel(), self.block_size
        qkv = F.linear(block.norm_1(hidden), wqkv)
        rotate_qk_in_place(qkv, bias, self.freqs, positions)
        q, k, v = (part.reshape(batch, width, self.heads, self.dim) for part in qkv.chunk(3, dim=-1))
        attended = attend_blocks(q, k, v, full, shallow, slots, visible, committed, self.scaling, scratch,
                                 self.split_prefix)
        update = F.linear(attended.view(batch * width, -1), proj)
        hidden, mlp_input = block.norm_2(update, hidden, block.norm_3)
        return block.norm_4(block.mlp(mlp_input), hidden)

    def _hidden(self, ids, slots, visible, committed):
        """Final hidden rows [lanes * 16, H] of one block per lane; `ids` holds each anchor and its masks."""
        model = self.model
        pre, core, post = model.pre_executor, model.recurrent_executor, model.post_executor
        positions = (visible[:, None] + self.offsets).reshape(-1)
        scratch = split_scratch(self.device, self.heads, self.dim, batch=visible.numel())
        args = positions, slots, visible, committed, scratch
        injected = pre.embed_tokens(ids.view(-1)) * pre.embed_scale
        for layer in self.prelude:
            injected = self._block(layer, injected, *args)
        state = pre.initial_by_position.index_select(0, positions)
        for _ in range(self.loops):
            state, _ = core.adapter(torch.cat((state, injected), dim=-1))
            for layer in self.core:
                state = self._block(layer, state, *args)
        hidden = post.final_norm(state)
        for layer in self.coda:
            hidden = self._block(layer, hidden, *args)
        return post.final_norm(hidden)

    @torch.inference_mode()
    def propose_blocks(self, anchors, slots, visible, committed, *, proposal_count=None):
        batch, width = anchors.numel(), self.block_size
        if slots.stride(1) != 1:
            slots = slots.contiguous()
        ids = torch.zeros((batch, width), dtype=torch.long, device=anchors.device)
        ids[:, 0] = anchors
        hidden = self._hidden(ids, slots, visible, committed)
        count = width - 1 if proposal_count is None else proposal_count
        rows = hidden.view(batch, width, -1)[:, 1:1 + count].reshape(batch * count, -1)
        head = self.model.post_executor.lm_head.weight[:self.model.config.vocab_size]
        return F.linear(rows, head).argmax(dim=-1).view(batch, count)

    def _forward(self, count):
        hidden = self._hidden(self.ids[None], self.slot_indices[None], self.prefix_length, self.committed_length)
        head = self.model.post_executor.lm_head.weight[:self.model.config.vocab_size]
        return F.linear(hidden[1:count + 1], head)
