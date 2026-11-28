"""Zero-training constrained Transformer decoding & enum calibration helpers.

Fixes unconstrained causal LLM extraction failures at inference time:
1. Assistant JSON Prefix Prefill (`{"facts": [`): eliminates preamble prose / refusal.
2. Incremental JSON Brace-Closure StoppingCriteria (`JSONBraceClosureStopper`):
   stops decoding immediately when the root JSON object closes at depth == 0,
   preventing post-JSON repetition loops and wasted tokens.
3. Zero-Training Transformer Conditional Enum Scorer (`score_polarity_with_lm`):
   resolves non-canonical polarity/modality outputs using the Transformer's own
   conditional next-token log-probabilities rather than falling back to UNKNOWN.
"""

from __future__ import annotations

import json
import re
from typing import Any

import torch
from transformers import StoppingCriteria, StoppingCriteriaList

from factindic.fact_inventory.hf_backend import detect_repetition_loop
from factindic.schemas import Polarity


def find_balanced_json_end(text: str) -> int | None:
    """Return index right after the outer `{...}` closes, or None if incomplete."""
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    esc = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if esc:
            esc = False
            continue
        if ch == "\\" and in_str:
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if not in_str:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return idx + 1
    return None


class JSONBraceClosureStopper(StoppingCriteria):
    """Halt Transformer generation the moment balanced JSON closes or a loop begins."""

    def __init__(self, tokenizer: Any, prompt_len: int, prefix_seed: str = "") -> None:
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        self.prefix_seed = prefix_seed
        self.stop_reason: str | None = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
        gen_len = int(input_ids.shape[1]) - self.prompt_len
        if gen_len <= 0:
            return False
        # Check every step near likely closure once we have >= 4 tokens
        if gen_len < 4:
            return False
        decoded = self.prefix_seed + self.tokenizer.decode(
            input_ids[0][self.prompt_len :], skip_special_tokens=True
        )
        end_pos = find_balanced_json_end(decoded)
        if end_pos is not None:
            self.stop_reason = "json_closed"
            return True
        if gen_len >= 220 and gen_len % 24 == 0 and detect_repetition_loop(decoded):
            self.stop_reason = "repetition_loop"
            return True
        return False


def repair_and_extract_single_fact_json(prefilled_raw: str) -> dict[str, Any] | None:
    """Extract outer JSON object deterministically (cutting any trailing commentary)."""
    end_pos = find_balanced_json_end(prefilled_raw)
    if end_pos is not None:
        candidate = prefilled_raw[prefilled_raw.find("{") : end_pos]
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    # Handle common mid-object interruption where `polarity`/`modality` had inline `? Wait...`
    cleaned = prefilled_raw[prefilled_raw.find("{") :] if "{" in prefilled_raw else prefilled_raw
    # Extract known quoted fields directly if valid JSON structure was broken after a valid field
    extracted: dict[str, Any] = {}
    for key in ("subject", "predicate", "object", "polarity", "modality", "attribution", "evidence_quote"):
        m = re.search(rf'"{key}"\s*:\s*"((?:[^"\\]|\\.)*)"', cleaned)
        if m:
            extracted[key] = m.group(1)
        elif re.search(rf'"{key}"\s*:\s*null\b', cleaned):
            extracted[key] = None
    if extracted.get("subject") or extracted.get("predicate") or extracted.get("evidence_quote"):
        return extracted
    return None


def classify_polarity_zero_shot(
    backend: Any,
    source_sentence: str,
    proposition_text: str,
) -> Polarity:
    """Resolve ambiguous/malformed LLM polarity via 1-step conditional Transformer scoring."""
    if getattr(backend, "_model", None) is None or getattr(backend, "_tokenizer", None) is None:
        return Polarity.UNKNOWN

    tok = backend._tokenizer
    model = backend._model
    prompt = (
        f'Source: "{source_sentence}"\n'
        f'Claim: "{proposition_text}"\n'
        "Is the claim affirmative/positive or negated/negative? Answer one word (positive or negative): "
    )
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        logits = model(**inputs).logits[0, -1]
        log_probs = torch.log_softmax(logits, dim=-1)

    pos_ids = tok.encode("positive", add_special_tokens=False)
    neg_ids = tok.encode("negative", add_special_tokens=False)
    if not pos_ids or not neg_ids:
        return Polarity.UNKNOWN
    p_pos = float(log_probs[pos_ids[0]])
    p_neg = float(log_probs[neg_ids[0]])
    if abs(p_pos - p_neg) < 0.15:
        return Polarity.UNKNOWN
    return Polarity.POSITIVE if p_pos > p_neg else Polarity.NEGATIVE
