"""Huginn's recurrent backbone, adapted for LoopMax from Huginn-0125 (Apache-2.0)."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers import PreTrainedConfig, PreTrainedModel


class RavenConfig(PreTrainedConfig):
    model_type = "huginn_raven"
    attribute_map = {"num_attention_heads": "n_heads", "hidden_size": "n_embd", "num_hidden_layers": "n_layers"}

    def __init__(self, n_embd=5280, n_heads=55, n_layers=8, intermediate_size=17920,
                 block_size=4096, vocab_size=65536, n_layers_in_prelude=2, n_layers_in_recurrent_block=4,
                 n_layers_in_coda=2, mean_recurrence=32, tie_embeddings=True, rope_base=50000,
                 norm_eps=1e-6, bias=False, qk_bias=True, block_class_name="SandwichBlock",
                 test_time_noise=0, **kwargs):
        kwargs.setdefault("tie_word_embeddings", tie_embeddings)
        super().__init__(**kwargs)
        self.n_embd, self.n_heads, self.n_layers = n_embd, n_heads, n_layers
        self.head_dim, self.num_key_value_heads = n_embd // n_heads, n_heads
        self.block_size, self.vocab_size, self.intermediate_size = block_size, vocab_size, intermediate_size
        self.n_layers_in_prelude = n_layers_in_prelude
        self.n_layers_in_recurrent_block = n_layers_in_recurrent_block
        self.n_layers_in_coda = n_layers_in_coda
        self.mean_recurrence, self.rope_base, self.norm_eps = mean_recurrence, rope_base, norm_eps
        self.bias, self.qk_bias, self.tie_embeddings = bias, qk_bias, tie_embeddings
        self.block_class_name, self.test_time_noise = block_class_name, test_time_noise
        self.init_values = {"std": math.sqrt(2 / (5 * n_embd))}


def precompute_freqs_cis(dim, length, theta):
    inverse = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    phase = torch.outer(torch.arange(length, dtype=torch.float32), inverse)[None, :, None, :]
    return torch.stack((phase.cos(), phase.sin()), dim=-1)


def apply_rotary_emb_complex_like(q, k, freqs):
    pairs = torch.cat((q, k), dim=2).unflatten(-1, (-1, 2)).float()
    a, b = pairs.unbind(-1)
    cos, sin = freqs.unbind(-1)
    rotated = torch.stack((a * cos - b * sin, b * cos + a * sin), -1).flatten(3).to(q.dtype)
    return rotated.split((q.size(2), k.size(2)), dim=2)


class RMSNorm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        h = x.float()
        return (h * torch.rsqrt(h.square().mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_head = self.n_kv_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.chunks = (cfg.n_embd,) * 3
        self.Wqkv = nn.Linear(cfg.n_embd, sum(self.chunks), bias=False)
        self.qk_bias = nn.Parameter(torch.zeros(2, 1, cfg.n_heads, cfg.head_dim))
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)

    def forward(self, x, freqs, index, cache):
        shape = (*x.shape[:2], self.n_head, self.head_dim)
        q, k, v = (s.view(shape) for s in self.Wqkv(x).split(self.chunks, dim=-1))
        qb, kb = self.qk_bias.split(1)
        q, k = apply_rotary_emb_complex_like((q + qb).to(q.dtype), (k + kb).to(k.dtype), freqs)
        q, k, v = (s.transpose(1, 2) for s in (q, k, v))
        if cache is not None:
            k, v = cache.update(k, v, index)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).reshape_as(x))


class GatedMLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, cfg.intermediate_size * 2, bias=False)
        self.proj = nn.Linear(cfg.intermediate_size, cfg.n_embd, bias=False)

    def forward(self, x):
        gate, value = self.fc(x).chunk(2, dim=-1)
        return self.proj(F.silu(gate) * value)


class SandwichBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm_1 = RMSNorm(cfg.n_embd, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.norm_2 = RMSNorm(cfg.n_embd, cfg.norm_eps)
        self.mlp = GatedMLP(cfg)
        self.norm_3 = RMSNorm(cfg.n_embd, cfg.norm_eps)
        self.norm_4 = RMSNorm(cfg.n_embd, cfg.norm_eps)

    def forward(self, x, freqs, index, mask, cache):
        x = self.norm_2(self.attn(self.norm_1(x), freqs, index, cache) + x)
        return self.norm_4(self.mlp(self.norm_3(x)) + x)


class RavenForCausalLM(PreTrainedModel):
    config_class = RavenConfig
    _supports_sdpa = True
    _tied_weights_keys = {"lm_head.weight": "transformer.wte.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.emb_scale = math.sqrt(config.n_embd)
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(config.vocab_size, config.n_embd),
            "prelude": nn.ModuleList(SandwichBlock(config) for _ in range(config.n_layers_in_prelude)),
            "adapter": nn.Linear(2 * config.n_embd, config.n_embd, bias=config.bias),
            "core_block": nn.ModuleList(SandwichBlock(config) for _ in range(config.n_layers_in_recurrent_block)),
            "coda": nn.ModuleList(SandwichBlock(config) for _ in range(config.n_layers_in_coda)),
            "ln_f": RMSNorm(config.n_embd, config.norm_eps),
        })
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.register_buffer("freqs_cis", precompute_freqs_cis(config.head_dim, config.block_size, config.rope_base))
        self.post_init()
