"""Read the released checkpoints' configs without executing Hub code."""

from transformers import PretrainedConfig, Qwen2Config


class OuroConfig(Qwen2Config):
    model_type = "ouro"
    total_ut_steps: int = 4


class HuginnConfig(PretrainedConfig):
    """The fields the native model reads; every other key of config.json is kept as an attribute."""

    model_type = "huginn_raven"
    attribute_map = {"num_attention_heads": "n_heads", "hidden_size": "n_embd", "num_hidden_layers": "n_layers"}

    def __init__(self, n_embd=5280, n_heads=55, n_layers=8, block_size=4096, vocab_size=65536,
                 intermediate_size=17920, bias=False, norm_eps=1e-6, tie_embeddings=True,
                 n_layers_in_prelude=2, n_layers_in_recurrent_block=4, n_layers_in_coda=2,
                 mean_recurrence=32, qk_bias=True, rope_base=50000, block_class_name="SandwichBlock",
                 head_dim=None, num_key_value_heads=None, init_values=None, test_time_noise=0,
                 max_position_embeddings=None, torch_dtype="bfloat16", **kwargs):
        self.n_embd, self.n_heads, self.n_layers = n_embd, n_heads, n_layers
        self.block_size, self.vocab_size = block_size, vocab_size
        self.intermediate_size, self.bias, self.norm_eps = intermediate_size, bias, norm_eps
        self.tie_embeddings = tie_embeddings
        self.n_layers_in_prelude = n_layers_in_prelude
        self.n_layers_in_recurrent_block = n_layers_in_recurrent_block
        self.n_layers_in_coda = n_layers_in_coda
        self.mean_recurrence = mean_recurrence
        self.qk_bias, self.rope_base, self.block_class_name = qk_bias, rope_base, block_class_name
        self.head_dim = n_embd // n_heads if head_dim is None else head_dim
        self.num_key_value_heads = n_heads if num_key_value_heads is None else num_key_value_heads
        self.test_time_noise = test_time_noise or 0
        # Transformers 5 normalizes RoPE settings before it assigns the remaining keys.
        self.max_position_embeddings = block_size if max_position_embeddings is None else max_position_embeddings
        self.rope_theta = rope_base
        self.rope_parameters = {"rope_theta": rope_base}
        std = (2 / (5 * n_embd)) ** 0.5
        self.init_values = init_values or {"std": std, "embedding": std, "embed_scale": n_embd ** 0.5}
        dtype = kwargs.pop("dtype", None)
        kwargs.pop("tie_word_embeddings", None)
        super().__init__(tie_word_embeddings=tie_embeddings, dtype=torch_dtype if dtype is None else dtype, **kwargs)


class LoopMaxDraftConfig(PretrainedConfig):
    """Lets SGLang's config probe accept a drafter directory; its weights use the LoopMax loader."""

    model_type = "loopmax_draft"
