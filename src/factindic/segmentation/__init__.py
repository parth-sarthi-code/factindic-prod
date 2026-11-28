"""Sentence and atomic claim segmentation preserving exact character offsets."""

from factindic.segmentation.claim_extractor import extract_claims
from factindic.segmentation.sentence_splitter import split_sentences

__all__ = ["extract_claims", "split_sentences"]
