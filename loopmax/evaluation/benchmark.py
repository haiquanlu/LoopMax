"""Measure LoopMax against autoregressive decoding on the seven benchmarks of the paper.

    loopmax-benchmark --checkpoint DRAFTER [--tasks gsm8k ...]

Every prompt is decoded autoregressively and with LoopMax, one request at a time, greedily by default and
with up to 2048 new tokens. Throughput is decode tokens per second after the prompt's first token, speedup
is the ratio to the autoregressive run and tau is the number of tokens committed per verification.
"""
import argparse
import json
from pathlib import Path
import time

from .tasks import TASKS, encode_chat, load

MAX_NEW_TOKENS = 2048


class _Stop:
    """Stop strings, looked for after every token. The search is not decode time."""

    def __init__(self, tokenizer, stops):
        self.tokenizer, self.stops, self.seconds = tokenizer, stops, 0.0

    def __call__(self, token_ids):
        start = time.perf_counter()
        # A stop string ends at the newest token and is shorter than this tail.
        text = self.tokenizer.decode(token_ids[-32:], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        found = any(stop in text for stop in self.stops)
        self.seconds += time.perf_counter() - start
        return found


def _reply(tokenizer, token_ids, stops):
    text = tokenizer.decode(token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    cut = min((text.find(stop) for stop in stops if stop in text), default=None)
    return text[:cut] if cut is not None else tokenizer.decode(token_ids, skip_special_tokens=True)


def _followup(tokenizer, request, answer, context):
    """The second MT-Bench turn after the model's own answer, shortened only if the chat would not fit."""
    messages = [{"role": "user", "content": request["question"]}, {"role": "assistant", "content": answer},
                {"role": "user", "content": request["followup"]}]
    ids = encode_chat(tokenizer, messages)
    if len(ids) < context:
        return ids
    fits, over = 0, len(answer)
    while fits + 1 < over:
        middle = (fits + over) // 2
        messages[1]["content"] = answer[:middle]
        fits, over = (middle, over) if len(encode_chat(tokenizer, messages)) < context else (fits, middle)
    messages[1]["content"] = answer[:fits]
    return encode_chat(tokenizer, messages)


def _decode_all(engine, requests, args, speculative):
    """Decode every request once (MT-Bench: both turns): decode tokens, seconds and verifications."""
    from ..inference.generate import generate_ids

    tokenizer, totals = engine.tokenizer, [0, 0.0, 0]

    def generate(ids, stops, seed, budget=MAX_NEW_TOKENS):
        stop = _Stop(tokenizer, stops)
        out = generate_ids(engine.decoder, ids, max_new_tokens=budget, eos_token_ids=engine.eos_token_ids,
                           temperature=args.temperature, top_p=args.top_p, seed=seed,
                           speculative=speculative, stop=stop)
        if budget == MAX_NEW_TOKENS:  # the warm-up is not measured
            totals[0] += len(out.token_ids) - 1
            totals[1] += out.decode_seconds - stop.seconds
            totals[2] += out.verification_rounds
        return out.token_ids

    generate(requests[0]["ids"], requests[0]["stops"], args.seed, budget=64)
    for index, request in enumerate(requests):
        output = generate(request["ids"], request["stops"], args.seed + index)
        if "followup" in request:
            answer = _reply(tokenizer, output, request["stops"])
            generate(_followup(tokenizer, request, answer, engine.decoder.context), request["stops"],
                     args.seed + len(requests) + index)
    return totals


def run(args):
    from ..inference import LoopMax

    engine = LoopMax.from_pretrained(checkpoint=args.checkpoint, model_path=args.model_path)
    report = {}
    for name in args.tasks:
        requests = load(name, engine.tokenizer, full=args.full, max_samples=args.max_samples)
        row = report[name] = {"requests": len(requests)}
        for method in args.methods:
            tokens, seconds, rounds = _decode_all(engine, requests, args, method == "loopmax")
            if not tokens:
                raise RuntimeError(f"{name}: every reply ended at its first token")
            row[method] = {"decode_tokens": tokens, "decode_seconds": seconds, "tok_s": tokens / seconds}
            line = f"{name:10s} {method:8s} {tokens / seconds:8.1f} tok/s"
            if method == "loopmax":
                row[method]["tau"] = tokens / rounds
                line += f"  tau {tokens / rounds:5.2f}"
            print(line, flush=True)
        if len(args.methods) == 2:
            row["speedup"] = row["loopmax"]["tok_s"] / row["ar"]["tok_s"]
            print(f"{name:10s} speedup  {row['speedup']:8.2f}x", flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Drafter export, checkpoint or training run")
    parser.add_argument("--model-path", help="Local copy of the target snapshot")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS), help="Default: all seven")
    parser.add_argument("--max-samples", type=int, help="Only the first N requests of each benchmark")
    parser.add_argument("--full", action="store_true", help="Whole test sets instead of the 128-request subsets")
    parser.add_argument("--temperature", type=float, default=0.0, help="Zero selects greedy decoding")
    parser.add_argument("--top-p", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--methods", nargs="+", choices=("ar", "loopmax"), default=["ar", "loopmax"],
                        help="What to decode with")
    parser.add_argument("--output", type=Path, help="Write the report as JSON")
    args = parser.parse_args(argv)
    args.methods = sorted(set(args.methods))
    report = run(args)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
