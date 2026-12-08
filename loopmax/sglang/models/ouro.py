"""Ouro (1.4B and 2.6B): one stack of layers applied `total_ut_steps` times.

Every pass keeps a KV history of its own, numbered pass * layers + layer. SGLang owns the slot
allocator and the attention backend.
"""

from dataclasses import dataclass

import torch
from torch import nn

from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.gemma2 import Gemma2DecoderLayer
from sglang.srt.models.llama import LlamaAttention, LlamaMLP
from sglang.srt.runtime_context import get_spec
from sglang.srt.utils import add_prefix

from .weights import ouro_parameter


@dataclass
class RecurrentState:
    hidden: torch.Tensor
    positions: torch.Tensor


def complete_prompt(batch, rows):
    """A single, unpadded prompt whose K/V are entirely in this forward pass."""
    if (rows <= 64 or batch.batch_size != 1 or batch.forward_mode != ForwardMode.EXTEND
            or not getattr(batch, "loopmax_dense_prefill", True)):
        return False
    prefix, lengths = batch.extend_prefix_lens_cpu, batch.extend_seq_lens_cpu
    return (isinstance(prefix, (list, tuple)) and len(prefix) == 1 and type(prefix[0]) is int
            and prefix[0] == 0 and isinstance(lengths, (list, tuple)) and len(lengths) == 1
            and type(lengths[0]) is int and lengths[0] == rows)


class OuroAttention(LlamaAttention):
    def __init__(self, *args, dense_prefill=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.dense_prefill = dense_prefill

    def forward(self, positions, hidden_states, forward_batch):
        wide = getattr(forward_batch, "loopmax_wide_attention", None)
        if wide is None and not (
            self.dense_prefill and complete_prompt(forward_batch, hidden_states.shape[0])
            and not torch.cuda.is_current_stream_capturing()
            and getattr(get_attn_backend(), "fa_impl_ver", None) == 3
        ):
            return super().forward(positions, hidden_states, forward_batch)

        # Native paged attention normally writes K/V. Dense attention bypasses
        # that call, so write exactly once at the runner's actual output slots.
        q, k, v = self.forward_prepare_native(positions, hidden_states)
        k = k.reshape(-1, self.num_kv_heads, self.head_dim)
        v = v.reshape_as(k)
        pool = get_attn_backend().token_to_kv_pool
        pool.set_kv_buffer(self.attn, KVWriteLoc.for_layer(forward_batch, self.attn),
                           k, v, self.attn.k_scale, self.attn.v_scale)
        if wide is not None:
            attended = wide(self, q, *pool.get_kv_buffer(self.attn.layer_id))
        else:
            from sglang.kernels.ops.attention.flash_attention import flash_attn_with_kvcache

            queries = q.reshape(1, -1, self.num_heads, self.head_dim)
            result = flash_attn_with_kvcache(queries, k.unsqueeze(0), v.unsqueeze(0),
                                             causal=True, softmax_scale=self.scaling, ver=3)
            attended = result.reshape(q.shape[0], self.q_size)
        return self.o_proj(attended)[0]


class OuroLayer(Gemma2DecoderLayer):
    """Gemma2 residual ordering with Ouro's unscaled RMSNorm and SwiGLU."""

    def __init__(self, config, layer_id, quant_config, prefix, dense_prefill):
        nn.Module.__init__(self)
        rope = config.rope_parameters
        self.self_attn = OuroAttention(
            config, config.hidden_size, config.num_attention_heads, config.num_key_value_heads,
            layer_id=layer_id, rope_theta=rope["rope_theta"], rope_scaling=rope,
            max_position_embeddings=config.max_position_embeddings, quant_config=quant_config,
            prefix=add_prefix("self_attn", prefix), dense_prefill=dense_prefill,
        )
        self.mlp = LlamaMLP(config.hidden_size, config.intermediate_size, config.hidden_act,
                            quant_config=quant_config, prefix=add_prefix("mlp", prefix))
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.pre_feedforward_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_feedforward_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, positions, hidden, batch):
        update, residual = super().forward(positions, hidden, batch, residual=None)
        return residual + update


class OuroEmbedding(nn.Module):
    def __init__(self, config, quant_config, prefix):
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size, quant_config=quant_config,
            prefix=add_prefix("model.embed_tokens", prefix),
        )

    def forward(self, ids, positions, batch, input_embeds=None):
        return RecurrentState(self.embed_tokens(ids) if input_embeds is None else input_embeds, positions)


class OuroRecurrence(nn.Module):
    def __init__(self, config, quant_config, prefix, dense_prefill):
        super().__init__()
        self.blocks = nn.ModuleList(
            OuroLayer(config, index, quant_config, add_prefix(f"model.layers.{index}", prefix), dense_prefill)
            for index in range(config.num_hidden_layers)
        )
        self.step_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # Present in the checkpoint; fixed-depth Ouro does not early-exit.
        self.early_exit_gate = ReplicatedLinear(config.hidden_size, 1, bias=True, quant_config=quant_config,
                                                prefix=add_prefix("model.early_exit_gate", prefix))

    def forward(self, state, batch):
        hidden = state.hidden
        for block in self.blocks:
            hidden = block(state.positions, hidden, batch)
        return RecurrentState(self.step_norm(hidden), state.positions)


class OuroHead(nn.Module):
    def __init__(self, config, quant_config, prefix):
        super().__init__()
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size, quant_config=quant_config,
                                      prefix=add_prefix("lm_head", prefix))
        self.logits_processor = LogitsProcessor(config)

    def forward(self, state, ids, batch):
        return self.logits_processor(ids, state.hidden, self.lm_head, batch)


class OuroForCausalLM(nn.Module):
    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__()
        self.config = config
        self.recurrent_steps = int(config.total_ut_steps)
        if self.recurrent_steps < 1 or any(kind != "full_attention" for kind in config.layer_types):
            raise ValueError("Ouro serving requires positive fixed recurrence and full attention at every layer")
        # LoopMax pre-verifies after the first pass.
        self.shallow_steps = 1
        self.start_layer = 0
        self.end_layer = self.recurrent_steps * config.num_hidden_layers
        dense_prefill = get_spec().speculative_algorithm == "LOOPMAX"
        self.pre_executor = OuroEmbedding(config, quant_config, prefix)
        self.recurrent_executor = OuroRecurrence(config, quant_config, prefix, dense_prefill)
        self.post_executor = OuroHead(config, quant_config, prefix)
        if config.tie_word_embeddings:
            self.post_executor.lm_head.tie_weights(self.pre_executor.embed_tokens)
        self.attention_layers = tuple(block.self_attn.attn for block in self.recurrent_executor.blocks)
        layers = config.num_hidden_layers
        # Rows carried from the shallow to the full stage are plain hidden rows.
        self.stage_width = config.hidden_size
        # KV planes the development check compares: first and last layer of the first and the last pass.
        self.check_planes = (0, layers - 1, self.end_layer - layers, self.end_layer - 1)

    # Its attention can run a wide window as one dense right-aligned call (see runtime.wide_attention).
    wide_attention = True

    @property
    def lm_head(self):
        return self.post_executor.lm_head

    def _number_attention(self, start):
        # One set of learned weights, a distinct KV history for each recurrence.
        for i, layer in enumerate(self.attention_layers, start):
            layer.layer_id = i

    def recur(self, state, batch, start, stop):
        layers = self.config.num_hidden_layers
        for step in range(start, stop):
            self._number_attention(step * layers)
            state = self.recurrent_executor(state, batch)
        return state

    def run_stage(self, batch, carried):
        """One LoopMax target stage on the rows of `batch`.

        Shallow (`carried` is None): the first pass from the embeddings. Full: the remaining passes
        from the rows the shallow stage returned. Both return the rows the vocabulary head reads.
        """
        if carried is None:
            state = self.pre_executor(batch.input_ids, batch.positions, batch)
            return self.recur(state, batch, 0, self.shallow_steps).hidden
        state = RecurrentState(carried, batch.positions)
        return self.recur(state, batch, self.shallow_steps, self.recurrent_steps).hidden

    def forward(self, input_ids, positions, forward_batch, input_embeds=None, **kwargs):
        state = self.pre_executor(input_ids, positions, forward_batch, input_embeds)
        state = self.recur(state, forward_batch, 0, self.recurrent_steps)
        return self.post_executor(state, input_ids, forward_batch)

    def get_input_embeddings(self):
        return self.pre_executor.embed_tokens

    def load_weights(self, weights):
        parameters = dict(self.named_parameters(remove_duplicate=False))
        loaded = set()
        for name, tensor in weights:
            target, shard = ouro_parameter(name)
            param = parameters[target]
            loader = getattr(param, "weight_loader", default_weight_loader)
            if shard is None:
                loader(param, tensor)
            else:
                loader(param, tensor, shard)
            loaded.add(target)
        return loaded


EntryClass = OuroForCausalLM
