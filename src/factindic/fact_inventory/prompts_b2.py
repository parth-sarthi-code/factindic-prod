"""Phase B.2 controlled prompt suite: P0 (Direct), P1 (Factuality Contract), P2 (Model-Specific)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

FACTUALITY_CONTRACT = """You are an evidence-grounded information extraction system.

Extract propositions explicitly supported by the original source.

STRICT RULES:

1. SOURCE-ONLY:
Extract only information communicated by the source.
Never introduce external knowledge, assumptions, explanations,
or plausible but unstated details.

2. ENTITY PRESERVATION:
Preserve the original spelling and surface form of people,
organisations, locations and named entities.
Do not independently transliterate or respell names.

3. ROLE PRESERVATION:
Preserve exactly who performed an action, who received it,
and who was affected.
Never swap subjects, objects, agents or recipients.

4. POLARITY AND MODALITY:
Preserve negation, uncertainty, possibility, intention,
obligation and reported claims.
Never convert allegations or possibilities into established facts.

5. NUMBERS AND DATES:
Preserve exact numerical values, units, dates, time periods
and comparisons.
Do not round, estimate, convert or infer missing values.

6. ATTRIBUTION:
Preserve who made a statement or reported a claim.
Do not present an attributed statement as independently verified.

7. CODE-MIXED UNDERSTANDING:
Interpret Hindi, English, Devanagari Hinglish and Roman Hinglish
according to their contextual meaning.
Do not mistake transliteration or English insertions for separate facts.

8. ATOMICITY:
Represent independently verifiable propositions separately.
Preserve qualifiers that materially affect meaning.

9. EVIDENCE:
Every proposition must have one or more exact evidence quotations
from the original source.
Evidence must actually support the complete proposition.

10. UNCERTAINTY:
If a proposition cannot be confidently interpreted or grounded,
mark it for review instead of inventing an interpretation."""

OUTPUT_SCHEMA_BLOCK = """Output ONLY valid JSON matching this exact schema (no markdown fences, no extra text):
{"facts": [{"subject": str|null, "predicate": str|null, "object": str|null, "qualifiers": [str], "polarity": "positive"|"negative"|"unknown", "modality": "certain"|"possible"|"expected"|"reported"|"conditional"|"unknown", "attribution": str|null, "temporal_surface_forms": [str], "quantity_surface_forms": [{"surface_form": str, "value": number, "unit": str|null}], "evidence_quotes": [str]}]}
Note: `evidence_quotes` MUST be a JSON array of exact verbatim substrings copied from the source article (do NOT output character offsets)."""

LANGUAGE_GUIDANCE: dict[str, str] = {
    "hi": (
        "Language guidance (Hindi Devanagari): Pay close attention to Hindi SOV word order, "
        "postpositions (ने, को, से, पर, द्वारा), passive constructions, negation (नहीं, न, मत), "
        "and reported speech (ने कहा, के अनुसार). Keep Devanagari surface forms verbatim."
    ),
    "en": (
        "Language guidance (English): Extract atomic propositions preserving exact named entities, "
        "attribution, negation, quantities, and dates."
    ),
    "devanagari_hinglish": (
        "Language guidance (Devanagari Hinglish): Interpret Hindi grammar with embedded English "
        "technical terms/nouns as a unified proposition; preserve mixed-script entity spellings verbatim."
    ),
    "roman_hinglish": (
        "Language guidance (Roman Hinglish): Interpret Hindi grammar written in Latin script with "
        "informal transliteration and English insertions directly in context; do NOT mechanically "
        "translate Roman Hinglish into Devanagari."
    ),
}

# Curated few-shot examples from non-test sources (strictly excluded from 12-doc & 40-doc benchmarks)
FEW_SHOT_EXAMPLES = """Example 1 (Hindi with postposition 'ने', date, and number):
Article: "आरबीआई ने 8 जून 2023 को रेपो रेट 6.5 प्रतिशत पर स्थिर रखा।"
Output: {"facts": [{"subject": "आरबीआई", "predicate": "स्थिर रखा", "object": "रेपो रेट 6.5 प्रतिशत पर", "qualifiers": [], "polarity": "positive", "modality": "certain", "attribution": null, "temporal_surface_forms": ["8 जून 2023"], "quantity_surface_forms": [{"surface_form": "6.5 प्रतिशत", "value": 6.5, "unit": "percent"}], "evidence_quotes": ["आरबीआई ने 8 जून 2023 को रेपो रेट 6.5 प्रतिशत पर स्थिर रखा।"]}]}

Example 2 (Devanagari Hinglish with attribution & negation):
Article: "कंपनी के CEO ने कहा कि इस साल कोई छंटनी नहीं की जाएगी।"
Output: {"facts": [{"subject": "कंपनी", "predicate": "कोई छंटनी नहीं की जाएगी", "object": null, "qualifiers": ["इस साल"], "polarity": "negative", "modality": "reported", "attribution": "कंपनी के CEO", "temporal_surface_forms": ["इस साल"], "quantity_surface_forms": [], "evidence_quotes": ["कंपनी के CEO ने कहा कि इस साल कोई छंटनी नहीं की जाएगी।"]}]}

Example 3 (Roman Hinglish):
Article: "Sarkar ne naye budget mein education ke liye 10 percent zyada fund nahi diya."
Output: {"facts": [{"subject": "Sarkar", "predicate": "nahi diya", "object": "education ke liye 10 percent zyada fund", "qualifiers": ["naye budget mein"], "polarity": "negative", "modality": "certain", "attribution": null, "temporal_surface_forms": [], "quantity_surface_forms": [{"surface_form": "10 percent", "value": 10, "unit": "percent"}], "evidence_quotes": ["Sarkar ne naye budget mein education ke liye 10 percent zyada fund nahi diya."]}]}"""

MODEL_ADAPTATIONS: dict[str, str] = {
    "bharat_tiny_v3": (
        "Model instruction (Bharat-Tiny-v3 / Qwen3): Respond directly with raw JSON only. "
        "Keep every `evidence_quotes` value as a JSON list of verbatim strings `[\"...\"]`."
    ),
    "minicpm5_1b_hindi": (
        "Model instruction (MiniCPM5-1B-Hindi): Be concise—extract up to 4 key atomic facts as "
        "compact single-line JSON so output never truncates. Always use `\"evidence_quotes\": [\"...\"]`."
    ),
    "bharat_tiny_1_5b": (
        "Model instruction (Bharat-Tiny-1.5B / Qwen2.5): Do not translate Roman Hinglish or Hindi "
        "into English; copy exact source phrases into `evidence_quotes` as a JSON list."
    ),
    "lfm3": (
        "Model instruction (LFM3-1.7B): Use exact key names `subject`, `predicate`, `object`, and "
        "`evidence_quotes` (always a JSON array, never a bare string)."
    ),
    "larger_multilingual": (
        "Model instruction (Qwen3-4B): Emit valid UTF-8 JSON without escaping Devanagari characters "
        "and keep `evidence_quotes` as a JSON array of exact source substrings."
    ),
}


@dataclass(frozen=True)
class PromptSpec:
    level: str  # P0 | P1 | P2
    model_key: str
    category: str
    system_prompt: str
    sha256: str


def build_prompt(level: str, *, model_key: str = "generic", category: str = "en") -> PromptSpec:
    if level == "P0":
        sys_prompt = (
            "Extract atomic factual propositions and supporting verbatim evidence quotes from the "
            "source article. Leave unknown fields as null.\n\n" + OUTPUT_SCHEMA_BLOCK
        )
    elif level == "P1":
        lang_note = LANGUAGE_GUIDANCE.get(category, LANGUAGE_GUIDANCE["en"])
        sys_prompt = f"{FACTUALITY_CONTRACT}\n\n{lang_note}\n\n{OUTPUT_SCHEMA_BLOCK}"
    elif level == "P2":
        lang_note = LANGUAGE_GUIDANCE.get(category, LANGUAGE_GUIDANCE["en"])
        model_note = MODEL_ADAPTATIONS.get(model_key, "")
        # Keep MiniCPM5-1B compact (2 few-shot examples) to avoid context/generation bloat
        examples = (
            "\n".join(FEW_SHOT_EXAMPLES.split("\n\n")[:2])
            if model_key == "minicpm5_1b_hindi"
            else FEW_SHOT_EXAMPLES
        )
        sys_prompt = (
            f"{FACTUALITY_CONTRACT}\n\n{lang_note}\n\n{model_note}\n\n"
            f"Reference Examples:\n{examples}\n\n{OUTPUT_SCHEMA_BLOCK}"
        )
    else:
        raise ValueError(f"Unknown prompt level: {level}")

    digest = hashlib.sha256(sys_prompt.encode("utf-8")).hexdigest()
    return PromptSpec(
        level=level,
        model_key=model_key,
        category=category,
        system_prompt=sys_prompt,
        sha256=digest,
    )
