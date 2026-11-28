"""Production LFM3-backed inference engine & constrained JSON decoding."""

from factindic.transformer_arch.constrained_decoding import (
    JSONBraceClosureStopper,
    classify_polarity_zero_shot,
    find_balanced_json_end,
    repair_and_extract_single_fact_json,
)
from factindic.transformer_arch.engine import (
    SentenceAnchoredTransformerExtractor,
    build_v4_transformer_pipeline,
)

__all__ = [
    "JSONBraceClosureStopper",
    "SentenceAnchoredTransformerExtractor",
    "build_v4_transformer_pipeline",
    "classify_polarity_zero_shot",
    "find_balanced_json_end",
    "repair_and_extract_single_fact_json",
]
