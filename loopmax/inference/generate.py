"""Adaptive block expansion with a single full-depth verification per window."""
from dataclasses import dataclass
import math
import time

import torch

from .sampling import decide_block, sample_probs, sampling_probs, shallow_walk_ids, verify_sampled_draft

BLOCK_SIZE = 16
MIN_MATCH = 8


@dataclass
class Generation:
    token_ids: list[int]
    verification_rounds: int = 0
    draft_blocks: int = 0
    refills: int = 0
    decode_seconds: float = 0.0  # after the prompt's first token


def _verify_window(target, anchor, base, remaining, eos, sampling, rng, gate_rng, stats):
    """Stage successive shallow blocks, then resume their saved states at the next depth."""
    tokens, boundaries, laws = [], [], []
    start = base
    block = torch.zeros((1, BLOCK_SIZE), dtype=torch.long, device=target.device)
    while True:
        width = min(BLOCK_SIZE, remaining - (start - base))
        block[0, 0] = anchor
        scores = target.draft(block, start)[:width - 1]
        stats.draft_blocks += 1
        if sampling:
            draft_probs = sampling_probs(scores, **sampling)
            candidates = sample_probs(draft_probs, rng)
        else:
            candidates = scores.argmax(dim=-1)
        ids = torch.cat((block[0, :1], candidates))[None]
        state, readout = target.shallow(ids, start)
        end = start + width
        kept, extra = width, None
        if sampling:
            shallow = target.model.lm_head(readout)[0] if width - 1 > MIN_MATCH else None
            allow_bonus = (width == BLOCK_SIZE and end - base + 2 <= remaining
                           and end + BLOCK_SIZE <= target.context)
            decision = decide_block(candidates, draft_probs, shallow, sampling, eos, gate_rng, rng,
                                    threshold=MIN_MATCH, allow_bonus=allow_bonus)
            kept, extra = decision.kept + 1, decision.extra
            laws.append(decision.laws)
        elif end - base < remaining:
            predictions = target.model.lm_head(readout)[0].argmax(dim=-1)
            proposed, predicted = torch.stack((ids[0], predictions)).tolist()
            matched, correction, stopped = shallow_walk_ids(proposed, predicted, eos)
            next_start = start + matched + 1
            if (not stopped and matched >= MIN_MATCH and next_start - base < remaining
                    and next_start + BLOCK_SIZE <= target.context):
                kept, extra = matched + 1, correction
        # Failed greedy gates leave the entire last block available for deep verification.
        tokens.append(ids[:, :kept])
        boundaries.append(tuple(x[:, :kept] for x in state))
        if extra is None:
            break
        anchor = int(extra)
        next_start = start + kept
        if (anchor in eos or next_start - base + 2 > remaining
                or next_start + BLOCK_SIZE > target.context):
            # The sampled correction is already part of the proposal law. Stage its
            # actual causal state before passing the window to the remaining loops.
            last = ids.new_tensor([[anchor]])
            state, _ = target.shallow(last, next_start)
            tokens.append(last)
            boundaries.append(state)
            break
        target.stage_prefix(start, next_start)
        stats.refills += 1
        start = next_start

    states = boundaries[0] if len(boundaries) == 1 else tuple(
        torch.cat(chunks, dim=1) for chunks in zip(*boundaries, strict=True))
    ids = (tokens[0] if len(tokens) == 1 else torch.cat(tokens, dim=1))[0]
    logits = target.finish(states, base)[0]
    if sampling:
        proposal = laws[0] if len(laws) == 1 else torch.cat(laws)
        accepted, next_token = verify_sampled_draft(ids[1:], proposal, sampling_probs(logits, **sampling), rng)
        return ids[1:accepted + 1].tolist() + [int(next_token)]
    proposed, predicted = torch.stack((ids, logits.argmax(dim=-1))).tolist()
    accepted, _, _ = shallow_walk_ids(proposed, predicted, eos)
    return predicted[:accepted + 1]


@torch.inference_mode()
def generate_ids(target, prompt_ids, *, max_new_tokens=128, eos_token_ids=(),
                 temperature=0.0, top_p=0.7, seed=1234, speculative=True, stop=None):
    """Generate a single unpadded sequence. The prompt is excluded from the result.

    speculative=False decodes one token per full-depth pass, the autoregressive baseline.
    stop(token_ids) is asked after every generated token and ends the reply when it returns true.
    """
    if not math.isfinite(temperature) or temperature < 0 or not 0 < top_p <= 1:
        raise ValueError("Expected a nonnegative finite temperature and top_p in (0, 1]")
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a nonnegative integer")
    ids = torch.as_tensor(prompt_ids, dtype=torch.long, device=target.device)
    if ids.ndim != 1 or not 0 < ids.numel() <= target.context:
        raise ValueError("Expected one nonempty sequence within the target context")
    budget = min(max_new_tokens, target.context - ids.numel())
    result = Generation([])
    if budget == 0:
        return result
    if not 0 <= seed < 2**63:
        raise ValueError("seed must be a nonnegative 63-bit integer")
    rng = torch.Generator(device=target.device).manual_seed(seed)
    gate_rng = torch.Generator(device=target.device).manual_seed(seed ^ 0x4C4F4F504D4158)
    sampling = (dict(temperature=temperature, top_p=top_p, include_cutoff_ties=target.include_cutoff_ties)
                if temperature else None)
    eos = set(eos_token_ids)
    # Partial output blocks still use all 16 physical positions in the drafter.
    target.reserve(min(target.context, ids.numel() + budget + BLOCK_SIZE - 1))
    first = target.prefill(ids[None])[0, -1]
    token = sample_probs(sampling_probs(first, **sampling), rng) if sampling else first.argmax()
    result.token_ids.append(int(token))
    base = ids.numel()
    started = time.perf_counter()
    done = result.token_ids[-1] in eos or (stop is not None and stop(result.token_ids))
    while len(result.token_ids) < budget and not done:
        remaining = budget - len(result.token_ids)
        anchor = result.token_ids[-1]
        if not speculative or remaining == 1 or base + BLOCK_SIZE > target.context:
            states, _ = target.shallow(ids.new_tensor([[anchor]]), base)
            logits = target.finish(states, base)[0, 0]
            token = sample_probs(sampling_probs(logits, **sampling), rng) if sampling else logits.argmax()
            emitted = [int(token)]
        else:
            emitted = _verify_window(target, anchor, base, remaining, eos, sampling, rng, gate_rng, result)
        result.verification_rounds += 1
        for token in emitted:
            result.token_ids.append(token)
            done = token in eos or (stop is not None and stop(result.token_ids))
            if done:
                break
        # The last emitted token is the pending anchor. Uncommitted bank rows
        # have no visibility beyond this cursor and are overwritten next round.
        base = ids.numel() + len(result.token_ids) - 1
    result.decode_seconds = time.perf_counter() - started
    return result
