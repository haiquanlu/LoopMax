"""Checkpoint tensor names of the targets, mapped to the native modules and SGLang's packed linears."""

_OURO_NORMS = {
    "input_layernorm_2": "post_attention_layernorm",
    "post_attention_layernorm": "pre_feedforward_layernorm",
    "post_attention_layernorm_2": "post_feedforward_layernorm",
}
_OURO_PACKED = {
    "q_proj": ("qkv_proj", "q"),
    "k_proj": ("qkv_proj", "k"),
    "v_proj": ("qkv_proj", "v"),
    "gate_proj": ("gate_up_proj", 0),
    "up_proj": ("gate_up_proj", 1),
}
_OURO_TENSORS = (("model.embed_tokens.", "pre_executor.embed_tokens."),
                 ("model.norm.", "recurrent_executor.step_norm."),
                 ("model.early_exit_gate.", "recurrent_executor.early_exit_gate."),
                 ("lm_head.", "post_executor.lm_head."))


def ouro_parameter(name):
    """Native parameter and packed-linear shard of an Ouro checkpoint tensor."""
    if name.startswith("model.layers."):
        parts = name.removeprefix("model.layers.").split(".")
        parts[1] = _OURO_NORMS.get(parts[1], parts[1])
        shard = None
        if len(parts) == 4 and parts[2] in _OURO_PACKED:
            parts[2], shard = _OURO_PACKED[parts[2]]
        return "recurrent_executor.blocks." + ".".join(parts), shard
    for old, new in _OURO_TENSORS:
        if name.startswith(old):
            return new + name.removeprefix(old), None
    raise ValueError(f"Unrecognized Ouro checkpoint tensor {name!r}")


_HUGINN_ROLES = (("transformer.prelude.", "pre_executor.blocks."),
                 ("transformer.core_block.", "recurrent_executor.blocks."),
                 ("transformer.coda.", "post_executor.blocks."))
_HUGINN_TENSORS = {"transformer.wte.weight": "pre_executor.embed_tokens.weight",
                   "transformer.adapter.weight": "recurrent_executor.adapter.weight",
                   "transformer.ln_f.weight": "post_executor.final_norm.weight",
                   "lm_head.weight": "post_executor.lm_head.weight",
                   # One rotary table serves every attention layer of the three roles.
                   "freqs_cis": "pre_executor.blocks.0.self_attn.freqs_cis"}
_HUGINN_PARTS = (("attn.Wqkv.", "self_attn.qkv_proj."), ("attn.proj.", "self_attn.o_proj."),
                 ("attn.qk_bias", "self_attn.qk_bias"), ("mlp.fc.", "mlp.gate_up_proj."),
                 ("mlp.proj.", "mlp.down_proj."))


def huginn_parameter(name):
    """Native parameter of a Huginn checkpoint tensor. Its projections are stored packed."""
    if name in _HUGINN_TENSORS:
        return _HUGINN_TENSORS[name]
    for old, new in _HUGINN_ROLES:
        if name.startswith(old):
            index, _, rest = name.removeprefix(old).partition(".")
            for source, target in _HUGINN_PARTS:
                if rest.startswith(source):
                    rest = target + rest.removeprefix(source)
                    break
            return f"{new}{index}.{rest}"
    raise ValueError(f"Unrecognized Huginn checkpoint tensor {name!r}")
