"""Exact, normalized, and near-duplicate detection + split-leakage checks."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict

from factindic.language.normalization import normalize_text

_WORD_RE = re.compile(r"[\w\u0900-\u097F]+", re.UNICODE)


def exact_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalized_hash(text: str) -> str:
    norm = normalize_text(text).lower()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def word_shingles(text: str, k: int = 5) -> set[str]:
    tokens = [t.lower() for t in _WORD_RE.findall(normalize_text(text))]
    if len(tokens) < k:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def find_near_duplicates(
    items: list[tuple[str, str]],
    *,
    shingle_k: int = 5,
    jaccard_threshold: float = 0.85,
) -> list[tuple[str, str, float]]:
    """Find near-duplicate (id_a, id_b, jaccard) pairs via inverted shingle index."""
    shingles_by_id: dict[str, set[str]] = {}
    inverted: dict[str, list[str]] = defaultdict(list)

    for rec_id, text in items:
        sh = word_shingles(text, k=shingle_k)
        shingles_by_id[rec_id] = sh
        for s in sh:
            inverted[s].append(rec_id)

    candidate_pairs: set[tuple[str, str]] = set()
    for ids in inverted.values():
        if 1 < len(ids) <= 20:
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    a, b = sorted((ids[i], ids[j]))
                    candidate_pairs.add((a, b))

    near_dups: list[tuple[str, str, float]] = []
    for a, b in sorted(candidate_pairs):
        sa, sb = shingles_by_id[a], shingles_by_id[b]
        if not sa or not sb:
            continue
        inter = len(sa & sb)
        union = len(sa | sb)
        jac = inter / union if union else 0.0
        if jac >= jaccard_threshold:
            near_dups.append((a, b, round(jac, 4)))
    return near_dups
