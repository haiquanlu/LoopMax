"""Load a drafter once and generate replies with the target's native chat template."""
from ..checkpoints import resolve_checkpoint
from ..models.profiles import HUGINN_MODEL, PROFILES, load_model, load_tokenizer, resolve_snapshot


class LoopMax:
    def __init__(self, decoder, tokenizer, eos_token_ids):
        self.decoder = decoder
        self.tokenizer = tokenizer
        self.eos_token_ids = eos_token_ids

    @classmethod
    def from_pretrained(cls, model=None, checkpoint=None, *, model_path=None, device="cuda", shallow_depth=None):
        """Open a drafter (Hub ID, export, checkpoint or training run), optionally checking its target model ID."""
        import torch

        from .checkpoint import load_drafter, read_config
        from .huginn import HuginnDecoder
        from .ouro import OuroDecoder

        if checkpoint is None:
            raise ValueError("Pass a drafter with checkpoint=...")
        checkpoint = resolve_checkpoint(checkpoint)
        if model is not None and model not in PROFILES:
            raise ValueError(f"Unknown target model: {model}")
        cfg, _ = read_config(checkpoint, PROFILES.get(model))
        profile = PROFILES[cfg["target_model"]]
        huginn = profile.model_id == HUGINN_MODEL
        depth = profile.shallow_depth if shallow_depth is None else shallow_depth
        if depth not in ((1, 2, 4, 8, 16, 24) if huginn else (1,)):
            raise ValueError(f"Unsupported shallow verification depth for {profile.model_id}: {depth}")
        device = torch.device(device)
        if device.type != "cuda" or not torch.cuda.is_available():
            raise ValueError("Pretrained inference requires a CUDA GPU")
        path = resolve_snapshot(profile, model_path)
        tokenizer = load_tokenizer(profile, path)
        base = load_model(profile, path, device=device, dtype=torch.bfloat16)
        drafter = load_drafter(base, profile, checkpoint)
        decoder = HuginnDecoder(base, drafter, depth) if huginn else OuroDecoder(base, drafter)
        turn = "<|end_turn|>" if huginn else "<|im_end|>"
        return cls(decoder, tokenizer, {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids(turn)})

    def generate(self, prompt, *, max_new_tokens=128, temperature=0.0, top_p=0.7, seed=1234):
        """Generate one assistant reply to a text prompt or a list of chat messages."""
        from .generate import generate_ids

        messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        if (not isinstance(messages, list) or not messages
                or any(not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant")
                       or not isinstance(m.get("content"), str) for m in messages)
                or messages[-1]["role"] != "user" or not messages[-1]["content"].strip()):
            raise ValueError("Expected a chat ending with a nonempty user message")
        ids = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)
        output = generate_ids(self.decoder, ids, max_new_tokens=max_new_tokens, eos_token_ids=self.eos_token_ids,
                              temperature=temperature, top_p=top_p, seed=seed)
        return self.tokenizer.decode(output.token_ids, skip_special_tokens=True)
