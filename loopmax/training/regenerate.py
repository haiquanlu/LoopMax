"""Regenerate Open-PerfectBlend assistant replies with a full-depth target on one GPU."""
import argparse
from collections import Counter
from contextlib import contextmanager
from functools import cache
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import sys
import tempfile

import torch

from ..inference.huginn import HuginnDecoder
from ..inference.ouro import OuroDecoder
from ..inference.sampling import sample_probs, sampling_probs
from ..models.profiles import HUGINN_MODEL, load_model, load_tokenizer, resolve_snapshot
from .config import add_data_options, data_config

OPB = "mlabonne/open-perfectblend"
OPB_REVISION = "af60f3c18201652a83a93f46fcfee1b646ba3df7"
ULTRA = "openbmb/UltraInteract_sft"
ULTRA_REVISION = "2b102e45f52d1f28b69db810e0d2f48db456272e"
MATH_SOURCES = {"meta-math/MetaMathQA", "HuggingFaceH4/orca-math-word-problems-200k",
                "microsoft/orca-math-word-problems-200k"}
MATH_SUFFIX = "\nPlease reason step by step, and put your final answer in \\boxed{}."
ROLES = {"human": "user", "gpt": "assistant", "user": "user", "assistant": "assistant", "system": "system"}


class RejectedDialogue(ValueError):
    pass


def rows(dataset, revision, local):
    if local is None:
        from datasets import load_dataset

        return iter(load_dataset(dataset, revision=revision, split="train", streaming=True))
    return _jsonl_rows(local)


def _jsonl_rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


@cache
def math_index(local):
    labels = {}
    for row in rows(ULTRA, ULTRA_REVISION, local):
        key = hashlib.sha256(row["instruction"].encode()).digest()
        flag = row["task"] in {"Math_CoT", "Math_PoT"}
        labels[key] = flag if labels.get(key, flag) == flag else None
    return labels


def prompts(row, ultra_path):
    sequence = row.get("conversations", row.get("messages"))
    if not isinstance(sequence, list) or not sequence:
        raise RejectedDialogue("invalid dialogue")
    kept = []
    expected = "user"
    for message in sequence:
        if not isinstance(message, dict):
            raise RejectedDialogue("invalid message")
        role = ROLES.get(message.get("role", message.get("from")))
        content = message.get("content", message.get("value"))
        if not isinstance(content, str) or not content.strip():
            raise RejectedDialogue("empty message")
        if role == "system" and all(m["role"] == "system" for m in kept):
            kept.append({"role": role, "content": content})
            continue
        if role != expected:
            raise RejectedDialogue("unexpected role order")
        expected = "assistant" if role == "user" else "user"
        if role == "user":
            math = row["source"] in MATH_SOURCES
            if row["source"] == ULTRA:
                math = math_index(ultra_path).get(hashlib.sha256(content.encode()).digest())
                if math is None:
                    raise RejectedDialogue("ambiguous or missing UltraInteract task")
            if math and not content.endswith(MATH_SUFFIX):
                content += MATH_SUFFIX
            kept.append({"role": role, "content": content})
    if not any(m["role"] == "user" for m in kept):
        raise RejectedDialogue("missing user turn")
    return kept


@torch.inference_mode()
def reply(decoder, tokenizer, history, stop_ids, seed, max_tokens):
    prompt = tokenizer.apply_chat_template(history, tokenize=True, add_generation_prompt=True, return_dict=False)
    budget = min(max_tokens, decoder.context - len(prompt))
    if not prompt or budget <= 0:
        raise RejectedDialogue("context exhausted")
    decoder.reserve(len(prompt) + budget)
    ids = torch.tensor([prompt], device=decoder.device)
    logits = decoder.prefill(ids)
    rng = torch.Generator(device=decoder.device).manual_seed(seed)
    output = []
    for offset in range(budget):
        probs = sampling_probs(logits[0, -1], temperature=1.0, top_p=0.7,
                               include_cutoff_ties=decoder.include_cutoff_ties)
        token = sample_probs(probs, rng)
        value = int(token)
        if value in stop_ids:
            break
        output.append(value)
        if offset + 1 < budget:
            start = len(prompt) + offset
            states, _ = decoder.shallow(token.reshape(1, 1), start)
            logits = decoder.finish(states, start)
    text = tokenizer.decode(output, skip_special_tokens=False)
    if not text.strip() or "<|im_start|>" in text or "<|begin_header|>" in text:
        raise RejectedDialogue("empty reply or generated role header")
    return text


def regenerate(row, index, args, generate_reply):
    history = []
    turn = 0
    for message in prompts(row, args.ultrainteract):
        history.append(message)
        if message["role"] == "user":
            digest = hashlib.sha256(f"opb-v1:{args.seed}:{index}:{turn}".encode()).digest()
            text = generate_reply(history, int.from_bytes(digest[:4], "big"))
            history.append({"role": "assistant", "content": text})
            turn += 1
    return {"id": str(row.get("id", index)), "source": row["source"],
            "origin": {"dataset": OPB, "revision": OPB_REVISION, "split": "train", "row_index": index},
            "messages": history}


@contextmanager
def output_shard(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=path.name + ".", suffix=".partial") as stream:
        yield stream
        stream.flush()
        os.fsync(stream.fileno())
        os.link(stream.name, path)


def main(argv=None):
    arg = argparse.ArgumentParser(description=__doc__)
    add_data_options(arg)
    arg.add_argument("--output", required=True, type=Path, help="New conversations JSONL")
    arg.add_argument("--start", type=int, default=0, help="First Open-PerfectBlend row for this shard")
    arg.add_argument("--limit", type=int, help="Maximum source rows in this shard (default: all remaining rows)")
    arg.add_argument("--max-tokens", type=int, default=4096, help="Maximum new tokens per reply")
    arg.add_argument("--source", type=Path, help="Local original Open-PerfectBlend JSONL")
    arg.add_argument("--ultrainteract", type=Path, help="Local original UltraInteract instruction/task JSONL")
    args = arg.parse_args(argv)
    config = data_config(args)
    args.seed = config.seed
    if args.start < 0 or (args.limit is not None and args.limit < 1) or args.max_tokens < 1:
        arg.error("Use a nonnegative --start and positive --limit and --max-tokens")
    if not torch.cuda.is_available():
        arg.error("Regeneration requires a CUDA GPU")
    rejected = Counter()
    written = 0
    with output_shard(args.output) as output:
        end = None if args.limit is None else args.start + args.limit
        source = islice(rows(OPB, OPB_REVISION, args.source), args.start, end)
        path = resolve_snapshot(config.profile, config.target_path)
        tokenizer = load_tokenizer(config.profile, path)
        base = load_model(config.profile, path, device="cuda", dtype=torch.bfloat16)
        huginn = config.target_model == HUGINN_MODEL
        decoder = HuginnDecoder(base, None) if huginn else OuroDecoder(base, None)
        end_turn = "<|end_turn|>" if huginn else "<|im_end|>"
        stop = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids(end_turn)}

        def generate_reply(history, seed):
            return reply(decoder, tokenizer, history, stop, seed, args.max_tokens)

        for index, row in enumerate(source, args.start):
            try:
                conversation = regenerate(row, index, args, generate_reply)
            except RejectedDialogue as exc:
                rejected[str(exc)] += 1
                continue
            output.write(json.dumps(conversation, ensure_ascii=False) + "\n")
            written += 1
        if not written:
            raise ValueError(f"No usable conversations in the selected rows: {dict(rejected)}")
    print(f"Wrote {written} conversations to {args.output}. Rejected {dict(rejected)}", file=sys.stderr)
