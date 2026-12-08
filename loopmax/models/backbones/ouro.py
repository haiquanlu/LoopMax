"""Ouro's full-attention backbone, adapted for LoopMax from ByteDance/Ouro (Apache-2.0)."""
# The upstream configuration credits the Qwen team, Alibaba Group and HuggingFace Inc., 2024.
import torch
from torch import nn
from torch.nn import functional as F
from transformers import PreTrainedConfig, PreTrainedModel

from ..attention import apply_rope


class OuroConfig(PreTrainedConfig):
    model_type = "ouro"

    def __init__(self, vocab_size=49152, hidden_size=2048, intermediate_size=5632,
                 num_hidden_layers=48, num_attention_heads=16, num_key_value_heads=16,
                 head_dim=128, max_position_embeddings=65536, rms_norm_eps=1e-6,
                 rope_theta=1_000_000.0, attention_dropout=0.0, tie_word_embeddings=False, **kwargs):
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.max_position_embeddings = max_position_embeddings
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.attention_dropout = attention_dropout


class RMSNorm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.variance_epsilon = eps

    def forward(self, x):
        hidden = x.float()
        return self.weight * (hidden * torch.rsqrt(hidden.square().mean(-1, keepdim=True) + self.variance_epsilon)).to(x.dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.head_dim, self.theta = cfg.head_dim, cfg.rope_theta
        self.register_buffer("inv_freq", self.frequencies(), persistent=False)

    def frequencies(self):
        return 1.0 / self.theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)

    def forward(self, x, positions):
        with torch.autocast(x.device.type, enabled=False):
            freqs = positions.float()[..., None] * self.inv_freq.float()
            phase = torch.cat((freqs, freqs), dim=-1)
            return phase.cos().to(x.dtype), phase.sin().to(x.dtype)


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Attention(nn.Module):
    def __init__(self, cfg, index):
        super().__init__()
        self.index, self.layer_count = index, cfg.num_hidden_layers
        self.head_dim = cfg.head_dim
        self.scaling, self.attention_dropout = cfg.head_dim ** -0.5, cfg.attention_dropout
        q_width = cfg.num_attention_heads * cfg.head_dim
        kv_width = cfg.num_key_value_heads * cfg.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, q_width, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, kv_width, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, kv_width, bias=False)
        self.o_proj = nn.Linear(q_width, cfg.hidden_size, bias=False)

    def forward(self, x, rotary, mask, cache, depth):
        shape = (*x.shape[:-1], -1, self.head_dim)
        q, k, v = (projection(x).view(shape).transpose(1, 2)
                   for projection in (self.q_proj, self.k_proj, self.v_proj))
        q, k = apply_rope(q, k, *rotary)
        if cache is not None:
            k, v = cache.update(k, v, depth * self.layer_count + self.index)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None,
                                           scale=self.scaling, enable_gqa=q.size(1) != k.size(1))
        return self.o_proj(y.transpose(1, 2).reshape(*x.shape[:-1], -1))


class DecoderLayer(nn.Module):
    def __init__(self, cfg, index):
        super().__init__()
        self.self_attn = Attention(cfg, index)
        self.mlp = MLP(cfg)
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.input_layernorm_2 = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm_2 = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def forward(self, x, *, position_embeddings, attention_mask, past_key_value, current_ut, **kwargs):
        update = self.self_attn(self.input_layernorm(x), position_embeddings, attention_mask, past_key_value, current_ut)
        x = x + self.input_layernorm_2(update)
        return x + self.post_attention_layernorm_2(self.mlp(self.post_attention_layernorm(x)))


class OuroForCausalLM(PreTrainedModel):
    config_class = OuroConfig
    base_model_prefix = "model"
    _supports_sdpa = True

    def __init__(self, config):
        super().__init__(config)
        self.model = nn.ModuleDict({
            "embed_tokens": nn.Embedding(config.vocab_size, config.hidden_size),
            "layers": nn.ModuleList(DecoderLayer(config, i) for i in range(config.num_hidden_layers)),
            "norm": RMSNorm(config.hidden_size, config.rms_norm_eps),
            "rotary_emb": RotaryEmbedding(config),
            "early_exit_gate": nn.Linear(config.hidden_size, 1),
        })
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        # Transformers constructs non-persistent buffers on meta during checkpoint loading.
        if isinstance(module, RotaryEmbedding):
            module.inv_freq.copy_(module.frequencies())
