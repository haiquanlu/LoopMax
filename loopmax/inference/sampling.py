"""Per-request nucleus sampling and full-depth rejection verification."""
from dataclasses import dataclass

import torch


def sampling_probs(logits, temperature, top_p=1.0, *, include_cutoff_ties=False):
    """Return normalized FP32 probabilities for positive-temperature categorical draws."""
    if temperature <= 0:
        raise ValueError("sampling_probs requires a positive temperature")
    scaled = logits.float()
    if temperature != 1:
        scaled = (scaled - scaled.amax(dim=-1, keepdim=True)) / max(temperature, torch.finfo(scaled.dtype).tiny)
    probs = scaled.softmax(dim=-1)
    if top_p < 1 and include_cutoff_ties:
        # Huginn includes all boundary ties in its nucleus.
        sorted_probs = probs.sort(dim=-1, descending=True).values
        cumulative = sorted_probs.cumsum(dim=-1)
        thresholds = torch.full_like(cumulative[..., :1], top_p)
        index = torch.searchsorted(cumulative, thresholds).clamp_max_(probs.shape[-1] - 1)
        cutoff = sorted_probs.gather(-1, index)
        probs.masked_fill_(probs < cutoff, 0)
        probs /= probs.sum(dim=-1, keepdim=True)
    elif top_p < 1:
        sorted_probs, order = probs.sort(dim=-1, descending=True, stable=True)
        # Keep the token that first reaches the cutoff; remove the trailing mass.
        cumulative = sorted_probs.cumsum(dim=-1)
        sorted_probs[..., 1:].masked_fill_(cumulative[..., :-1] >= top_p, 0)
        sorted_probs /= sorted_probs.sum(dim=-1, keepdim=True)
        probs.scatter_(-1, order, sorted_probs)
    return probs


def sample_probs(probs, generator=None):
    """Draw one token per row. A row of unnormalized positive residuals is also valid."""
    draws = torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1, generator=generator)
    return draws.reshape(probs.shape[:-1])


def verify_sampled_draft(draft_ids, draft_probs, target_probs, generator=None):
    """Verify a single block against its actual proposal law and return prefix length and next token.

    For N draft tokens, draft_probs has shape [N, vocab] and target_probs has
    shape [N+1, vocab]. Row i predicts the token after the same accepted
    prefix in both models. The last target row supplies a bonus on full acceptance.
    """
    if draft_ids.ndim != 1 or draft_probs.ndim != 2:
        raise ValueError("expected one draft block with IDs [N] and proposal probabilities [N, vocab]")
    count = draft_ids.shape[0]
    if draft_probs.shape[0] != count or target_probs.shape != (count + 1, draft_probs.shape[1]):
        raise ValueError("target probabilities must include one row per draft position and one bonus row")
    if count == 0:
        return 0, sample_probs(target_probs[-1], generator)
    indices = draft_ids.unsqueeze(-1)
    q = draft_probs.gather(-1, indices).squeeze(-1)
    p = target_probs[:-1].gather(-1, indices).squeeze(-1)
    # A uniform draw in [0, 1) implicitly caps the acceptance ratio at one.
    accept = torch.rand(p.shape, device=p.device, dtype=p.dtype, generator=generator) < p / q
    prefix = accept.long().cumprod(0).sum()
    matched = int(torch.where((q > 0).all(), prefix, -1).item())
    if matched < 0:
        raise ValueError("a sampled draft token has zero or invalid proposal probability")
    if matched == count:
        return matched, sample_probs(target_probs[-1], generator)
    # multinomial samples in proportion to these weights, so no extra normalization
    # or fallback to the target distribution is needed.
    residual = (target_probs[matched] - draft_probs[matched]).clamp_min_(0)
    return matched, sample_probs(residual, generator)


def shallow_walk_ids(candidate_ids, predictions, eos_token_ids):
    """Longest contiguous shallow match, next anchor and EOS status."""
    if not candidate_ids or len(candidate_ids) != len(predictions):
        raise ValueError("Expected one prediction per candidate including anchor")
    for row, prediction in enumerate(predictions):
        eos = prediction in eos_token_ids
        if row + 1 == len(candidate_ids) or prediction != candidate_ids[row + 1]:
            return row, prediction, eos
        if eos:
            return row + 1, prediction, True
    raise AssertionError("The last row predicts a pending correction")


@dataclass
class ThresholdBlock:
    kept: int
    laws: torch.Tensor
    extra: torch.Tensor | None


def decide_block(ids, d, shallow_logits, sampling, eos, gate_rng, generator, *, threshold=8, allow_bonus=False):
    """The gate sees only the D prefix. Suffix acceptances use fresh main-stream uniforms."""
    n = len(ids)
    if n <= threshold:
        return ThresholdBlock(n, d, None)
    if eos:
        for i, token in enumerate(ids[:threshold].tolist()):
            if token in eos:
                return ThresholdBlock(i + 1, d[:i+1], None)
    s = sampling_probs(shallow_logits, **sampling)
    indices = ids[:, None]
    draft_at_ids = d.gather(1, indices).squeeze(1)
    shallow_at_ids = s[:n].gather(1, indices).squeeze(1)
    ratio = shallow_at_ids / draft_at_ids
    gate = torch.rand(threshold, device=d.device, dtype=d.dtype, generator=gate_rng)
    if not bool((gate < ratio[:threshold]).all()):
        return ThresholdBlock(n, d, None)

    accept = torch.rand(n - threshold, device=d.device, dtype=d.dtype, generator=generator) < ratio[threshold:]
    tokens, decisions = torch.stack((ids[threshold:], accept.long())).tolist()
    for j, (token, passed) in enumerate(zip(tokens, decisions)):
        i = threshold + j
        if not passed:
            extra = sample_probs((s[i] - d[i]).clamp_min(0), generator)
            return ThresholdBlock(i, torch.cat((d[:threshold], s[threshold:i+1])), extra)
        if token in eos:
            return ThresholdBlock(i + 1, torch.cat((d[:threshold], s[threshold:i+1])), None)
    extra = sample_probs(s[n], generator) if allow_bonus else None
    laws = torch.cat((d[:threshold], s[threshold:n + int(allow_bonus)]))
    return ThresholdBlock(n, laws, extra)
