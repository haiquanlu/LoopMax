"""Generate replies with a LoopMax drafter and its pinned Transformers target."""
import argparse
import json
from pathlib import Path

from ..models.profiles import PROFILES
from .api import LoopMax


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=PROFILES, help="Check the target model ID stored in the drafter")
    parser.add_argument("--model-path", help="Local copy of the target snapshot")
    parser.add_argument("--checkpoint", required=True, type=Path, help="Drafter: a Hub ID, an export, a checkpoint or a training run")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--prompt", help="User message to format with the target chat template")
    inputs.add_argument("--input", type=Path, help="JSONL requests with a prompt or messages field")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0, help="Zero selects greedy decoding")
    parser.add_argument("--top-p", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--shallow-depth", type=int, help="Shallow verification depth (Ouro 1, Huginn default 8)")
    args = parser.parse_args(argv)
    engine = LoopMax.from_pretrained(args.model, args.checkpoint, model_path=args.model_path,
                                     shallow_depth=args.shallow_depth)
    options = dict(max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_p=args.top_p)
    if args.prompt is not None:
        print(engine.generate(args.prompt, seed=args.seed, **options))
        return
    with args.input.open() as stream:
        for line, text in enumerate(stream, 1):
            if not text.strip():
                continue
            row = json.loads(text)
            if not isinstance(row, dict) or ("prompt" in row) == ("messages" in row):
                raise ValueError(f"Input line {line} requires exactly one of prompt or messages")
            reply = engine.generate(row.get("prompt", row.get("messages")), seed=args.seed + line - 1, **options)
            print(json.dumps({"id": row.get("id", line), "text": reply}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
