"""Huginn-0125: two prelude layers, four core layers for `mean_recurrence` recurrences, two coda layers.

Every application of a layer keeps a KV history of its own, numbered in forward order:

    prelude 0..1, recurrence r layer j at 2 + 4r + j, coda at 2 + 4R .. 2 + 4R + 1.

LoopMax pre-verifies after `shallow_steps` recurrences. That readout runs the coda on the shallow
state, so it keeps a second coda history in the two planes after the final coda's.
"""

from dataclasses import dataclass
import hashlib
import logging

import torch
from torch import nn

from sglang.srt.layers.linear import ColumnParallelLinear, QKVParallelLinear, RowParallelLinear
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.llama import LlamaMLP
from sglang.srt.runtime_context import get_spec
from sglang.srt.utils import add_prefix

from .huginn_kernels import HuginnRMSNorm, HuginnSiluAndMul, position_matched_hidden, rotate_qk_in_place
from .weights import huginn_parameter

logger = logging.getLogger(__name__)
# The table the drafters were trained with and the Transformers backend verifies with (BF16 bytes).
INITIAL_STATE_SHA256 = "bae92e0ef1bb71cce18e97afb49b2d0a8e8d3a20299bdf5f6f69f002a07657ee"
SHALLOW_STEPS = 8


@dataclass
class HuginnState:
    hidden: torch.Tensor
    injected: torch.Tensor  # the prelude output, read by the adapter at every recurrence
    positions: torch.Tensor


class HuginnAttention(nn.Module):
    """Packed QKV with a learned query/key bias and the checkpoint's own rotary table."""

    def __init__(self, config, layer_id, freqs_cis, quant_config, prefix):
        super().__init__()
        self.num_heads, self.head_dim = config.num_attention_heads, config.head_dim
        self.scaling = self.head_dim ** -0.5
        self.qkv_proj = QKVParallelLinear(config.hidden_size, self.head_dim, self.num_heads, self.num_heads,
                                          bias=False, quant_config=quant_config, prefix=add_prefix("qkv_proj", prefix))
        self.qk_bias = nn.Parameter(torch.empty(2, 1, self.num_heads, self.head_dim))
        self.freqs_cis = freqs_cis
        self.attn = RadixAttention(self.num_heads, self.head_dim, self.scaling, num_kv_heads=self.num_heads,
                                   layer_id=layer_id, quant_config=quant_config, prefix=add_prefix("attn", prefix))
        self.o_proj = RowParallelLinear(config.hidden_size, config.hidden_size, bias=False,
                                        quant_config=quant_config, prefix=add_prefix("o_proj", prefix))

    def forward(self, positions, hidden, batch):
        qkv, _ = self.qkv_proj(hidden)
        rotate_qk_in_place(qkv, self.qk_bias, self.freqs_cis, positions)
        q, k, v = qkv.chunk(3, dim=-1)
        output, _ = self.o_proj(self.attn(q, k, v, batch))
        return output


class HuginnBlock(nn.Module):
    """SandwichBlock: x = norm_2(attn(norm_1(x)) + x); x = norm_4(mlp(norm_3(x)) + x)."""

    def __init__(self, config, layer_id, freqs_cis, quant_config, prefix):
        super().__init__()
        self.self_attn = HuginnAttention(config, layer_id, freqs_cis, quant_config, add_prefix("self_attn", prefix))
        self.mlp = LlamaMLP(config.hidden_size, config.intermediate_size, "silu", quant_config=quant_config,
                            prefix=add_prefix("mlp", prefix))
        self.mlp.act_fn = HuginnSiluAndMul()
        self.norm_1, self.norm_2, self.norm_3, self.norm_4 = (HuginnRMSNorm(config) for _ in range(4))

    def forward(self, positions, hidden, batch):
        update = self.self_attn(positions, self.norm_1(hidden), batch)
        hidden, mlp_input = self.norm_2(update, hidden, self.norm_3)
        return self.norm_4(self.mlp(mlp_input), hidden)


def _blocks(config, count, first_layer, freqs_cis, quant_config, prefix):
    return nn.ModuleList(HuginnBlock(config, first_layer + index, freqs_cis, quant_config,
                                     add_prefix(str(index), prefix)) for index in range(count))


class HuginnPrelude(nn.Module):
    def __init__(self, config, freqs_cis, quant_config, prefix):
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size, quant_config=quant_config,
                                                   prefix=add_prefix("transformer.wte", prefix))
        self.blocks = _blocks(config, config.n_layers_in_prelude, 0, freqs_cis, quant_config,
                              add_prefix("transformer.prelude", prefix))
        self.embed_scale = float(config.init_values["embed_scale"])
        # The recurrent state starts from one fixed draw per absolute position, so a position's
        # state does not depend on which request, block or retry computes it.
        self.register_buffer("initial_by_position", position_matched_hidden(
            self.embed_tokens.weight, config.block_size, float(config.init_values["std"]), self.embed_scale),
            persistent=False)
        table = self.initial_by_position
        if table.is_cuda and table.dtype == torch.bfloat16:
            digest = hashlib.sha256(table.view(torch.uint8).cpu().numpy()).hexdigest()
            if digest != INITIAL_STATE_SHA256:
                # A different table still decodes consistently, but no longer as the drafters were trained.
                logger.warning("Huginn initial state table differs from the reference: sha256 %s", digest)

    def forward(self, ids, positions, batch, input_embeds=None):
        hidden = (self.embed_tokens(ids) if input_embeds is None else input_embeds) * self.embed_scale
        for block in self.blocks:
            hidden = block(positions, hidden, batch)
        return HuginnState(self.initial_by_position.index_select(0, positions), hidden, positions)


class HuginnRecurrence(nn.Module):
    def __init__(self, config, freqs_cis, quant_config, prefix):
        super().__init__()
        self.adapter = ColumnParallelLinear(2 * config.hidden_size, config.hidden_size, bias=False, gather_output=True,
                                            quant_config=quant_config, prefix=add_prefix("transformer.adapter", prefix))
        self.blocks = _blocks(config, config.n_layers_in_recurrent_block, config.n_layers_in_prelude, freqs_cis,
                              quant_config, add_prefix("transformer.core_block", prefix))

    def forward(self, state, batch):
        hidden, _ = self.adapter(torch.cat((state.hidden, state.injected), dim=-1))
        for block in self.blocks:
            hidden = block(state.positions, hidden, batch)
        return HuginnState(hidden, state.injected, state.positions)


class HuginnHead(nn.Module):
    def __init__(self, config, freqs_cis, quant_config, prefix):
        super().__init__()
        first = config.n_layers_in_prelude + config.mean_recurrence * config.n_layers_in_recurrent_block
        self.blocks = _blocks(config, config.n_layers_in_coda, first, freqs_cis, quant_config,
                              add_prefix("transformer.coda", prefix))
        self.final_norm = HuginnRMSNorm(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size, quant_config=quant_config,
                                      prefix=add_prefix("lm_head", prefix))
        self.logits_processor = LogitsProcessor(config)

    def readout(self, state, batch):
        """ln_f, the coda, ln_f once more. The result is what the vocabulary head reads."""
        hidden = self.final_norm(state.hidden)
        for block in self.blocks:
            hidden = block(state.positions, hidden, batch)
        return self.final_norm(hidden)


class RavenForCausalLM(nn.Module):
    """Named after the checkpoint's `architectures` entry, which is how SGLang finds the class."""

    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__()
        self.config = config
        if (config.block_class_name != "SandwichBlock" or not config.qk_bias or config.bias or config.test_time_noise
                or not config.tie_embeddings or config.num_key_value_heads != config.num_attention_heads
                or config.num_attention_heads * config.head_dim != config.hidden_size or config.head_dim % 2):
            raise ValueError("Huginn serving expects the released SandwichBlock checkpoint without test-time noise")
        self.recurrent_steps = int(config.mean_recurrence)
        self.core_layers = config.n_layers_in_recurrent_block
        self.core_start = config.n_layers_in_prelude
        self.coda_start = self.core_start + self.recurrent_steps * self.core_layers
        # Only LoopMax reads out before the last recurrence; plain AR keeps one coda history.
        self.shallow_steps = SHALLOW_STEPS if get_spec().speculative_algorithm == "LOOPMAX" else 0
        self.start_layer = 0
        self.end_layer = self.coda_start + config.n_layers_in_coda * (2 if self.shallow_steps else 1)
        freqs_cis = nn.Parameter(torch.empty(1, config.block_size, 1, config.head_dim // 2, 2, dtype=torch.float32),
                                 requires_grad=False)
        self.pre_executor = HuginnPrelude(config, freqs_cis, quant_config, prefix)
        self.recurrent_executor = HuginnRecurrence(config, freqs_cis, quant_config, prefix)
        self.post_executor = HuginnHead(config, freqs_cis, quant_config, prefix)
        self.post_executor.lm_head.tie_weights(self.pre_executor.embed_tokens)
        self.attention_layers = {role: tuple(block.self_attn.attn for block in executor.blocks) for role, executor in
                                 (("pre", self.pre_executor), ("recurrent", self.recurrent_executor),
                                  ("post", self.post_executor))}
        # Rows carried from the shallow to the full stage: [state | prelude output | readout].
        self.stage_width = config.hidden_size * (3 if self.shallow_steps else 2)
        # KV planes the development check compares: prelude, last shallow and last final core, both codas.
        self.check_planes = (0, self.core_start + self.shallow_steps * self.core_layers - 1,
                             self.coda_start - 1, self.coda_start + 1, self.end_layer - 1)

    wide_attention = False

    @property
    def lm_head(self):
        return self.post_executor.lm_head

    def _number_attention(self, role, start):
        # One set of learned weights, a distinct KV history for each application.
        for i, layer in enumerate(self.attention_layers[role], start):
            layer.layer_id = i

    def prelude(self, ids, positions, batch, input_embeds=None):
        self._number_attention("pre", 0)
        return self.pre_executor(ids, positions, batch, input_embeds)

    def recur(self, state, batch, start, stop):
        for step in range(start, stop):
            self._number_attention("recurrent", self.core_start + step * self.core_layers)
            state = self.recurrent_executor(state, batch)
        return state

    def readout(self, state, batch, *, shallow=False):
        self._number_attention("post", self.coda_start + (len(self.post_executor.blocks) if shallow else 0))
        return self.post_executor.readout(state, batch)

    def run_stage(self, batch, carried):
        """One LoopMax target stage on the rows of `batch`.

        Shallow (`carried` is None): prelude, the shallow recurrences and their readout. It returns
        rows of [state | prelude output | readout]. Full: the remaining recurrences from such rows
        and the final readout. In both, the last hidden_size columns are what the vocabulary head reads.
        Without a shallow depth (the captured AR prefill) the first stage is the prelude alone.
        """
        width = self.config.hidden_size
        if carried is None:
            state = self.recur(self.prelude(batch.input_ids, batch.positions, batch), batch, 0, self.shallow_steps)
            parts = [state.hidden, state.injected]
            if self.shallow_steps:
                parts.append(self.readout(state, batch, shallow=True))
            return torch.cat(parts, dim=-1)
        state = HuginnState(carried[:, :width].contiguous(), carried[:, width:2 * width].contiguous(), batch.positions)
        return self.readout(self.recur(state, batch, self.shallow_steps, self.recurrent_steps), batch)

    def forward(self, input_ids, positions, forward_batch, input_embeds=None, **kwargs):
        state = self.prelude(input_ids, positions, forward_batch, input_embeds)
        if self.shallow_steps:
            # Rows that enter the cache outside a round still need their shallow coda history.
            state = self.recur(state, forward_batch, 0, self.shallow_steps)
            self.readout(state, forward_batch, shallow=True)
        state = self.recur(state, forward_batch, self.shallow_steps, self.recurrent_steps)
        hidden = self.readout(state, forward_batch)
        return self.post_executor.logits_processor(input_ids, hidden, self.lm_head, forward_batch)

    def get_input_embeddings(self):
        return self.pre_executor.embed_tokens

    def load_weights(self, weights):
        parameters = dict(self.named_parameters(remove_duplicate=False))
        # The tied head and the shared rotary table appear under several names; one tensor fills each.
        missing = {id(param): name for name, param in parameters.items()}
        loaded = set()
        for name, tensor in weights:
            target = huginn_parameter(name)
            param = parameters[target]
            if target.endswith(("qk_bias", "freqs_cis")):
                if tuple(tensor.shape) != tuple(param.shape):
                    raise ValueError(f"Unexpected shape of Huginn checkpoint tensor {name!r}")
                param.data.copy_(tensor)
            else:
                getattr(param, "weight_loader", default_weight_loader)(param, tensor)
            missing.pop(id(param), None)
            loaded.update(alias for alias, other in parameters.items() if other is param)
        if missing:
            raise ValueError(f"Missing Huginn checkpoint tensors: {sorted(missing.values())}")
        return loaded


EntryClass = RavenForCausalLM
