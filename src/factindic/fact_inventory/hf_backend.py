"""Hugging Face Transformers backend with token counting and dynamic generation budgets."""

from __future__ import annotations

import gc
import re
import time
from dataclasses import dataclass
from typing import Any

import torch

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


@dataclass
class GenerationTelemetry:
    latency_ms: float
    input_tokens: int
    output_tokens: int
    peak_vram_mb: float
    generation_budget_tokens: int
    context_window_tokens: int
    stop_reason: str  # "eos" | "truncated_max_tokens" | "repetition_loop"
    raw_response: str


def detect_repetition_loop(text: str, *, min_len: int = 360, window: int = 72, min_repeats: int = 3) -> bool:
    """Detect contiguous runaway repetition loops without tripping on normal JSON schema keys."""
    if len(text) < min_len:
        return False
    tail_zone = text[-500:]
    probe = tail_zone[-window:].strip()
    if len(probe) < window // 2:
        return False
    return tail_zone.count(probe) >= min_repeats


def strip_thinking_and_extract_json(raw: str) -> str:
    """Strip optional <think>...</think> blocks and extract outer JSON object."""
    cleaned = _THINK_BLOCK_RE.sub("", raw).strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence:
        return fence.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


class HuggingFaceJSONBackend:
    """Local/Kaggle Hugging Face CausalLM backend supporting full model context windows."""

    def __init__(
        self,
        model_id: str,
        *,
        revision: str | None = None,
        trust_remote_code: bool = False,
        load_in_4bit: bool = False,
        dtype: str = "bfloat16",
        max_new_tokens: int | None = 1536,
        context_window_tokens: int = 262_144,
        enable_thinking: bool = False,
        device: str = "auto",
        local_files_only: bool = False,
    ) -> None:
        self.model_id = model_id
        self.revision = revision
        self.trust_remote_code = trust_remote_code
        self.load_in_4bit = load_in_4bit
        self.dtype_str = dtype
        self.default_max_new_tokens = max_new_tokens
        self.context_window_tokens = context_window_tokens
        self.enable_thinking = enable_thinking
        self.device = device
        self.local_files_only = local_files_only

        self._tokenizer: Any = None
        self._model: Any = None
        self.load_time_s: float = 0.0
        self.load_peak_vram_mb: float = 0.0
        self.resolved_revision: str | None = revision
        self.history: list[GenerationTelemetry] = []

    def load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()

        torch_dtype = torch.bfloat16 if self.dtype_str == "bfloat16" else torch.float16
        tok_kwargs: dict[str, Any] = {
            "trust_remote_code": self.trust_remote_code,
            "local_files_only": self.local_files_only,
        }
        if self.revision:
            tok_kwargs["revision"] = self.revision
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, **tok_kwargs)

        model_kwargs: dict[str, Any] = {
            "trust_remote_code": self.trust_remote_code,
            "local_files_only": self.local_files_only,
        }
        if self.device != "cpu":
            model_kwargs["device_map"] = "auto" if self.device == "auto" else self.device
        if self.revision:
            model_kwargs["revision"] = self.revision
        if self.load_in_4bit:
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch_dtype,
                bnb_4bit_use_double_quant=True,
            )
        else:
            model_kwargs["dtype"] = torch_dtype

        try:
            self._model = AutoModelForCausalLM.from_pretrained(self.model_id, **model_kwargs)
            if self.device == "cpu":
                self._model.to("cpu")
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                raise RuntimeError(
                    f"CUDA out of memory loading {self.model_id}. Retry with load_in_4bit=True, "
                    "smaller generation/context budgets, or --device cpu."
                ) from exc
            raise
        self._model.eval()

        self.load_time_s = round(time.perf_counter() - t0, 2)
        if torch.cuda.is_available():
            self.load_peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        commit = getattr(self._model.config, "_commit_hash", None)
        if commit:
            self.resolved_revision = str(commit)
        max_pos = getattr(self._model.config, "max_position_embeddings", None)
        if isinstance(max_pos, int) and max_pos > 0:
            self.context_window_tokens = max_pos

    def unload(self) -> None:
        self._model = None
        self._tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def count_tokens(self, text: str) -> int:
        """Measure actual token count using the loaded model tokenizer."""
        self.load()
        return len(self._tokenizer.encode(text, add_special_tokens=False))

    def _format_prompt(self, system_prompt: str, user_prompt: str) -> str:
        if not getattr(self._tokenizer, "chat_template", None):
            sys_part = f"System:\n{system_prompt}\n\n" if system_prompt.strip() else ""
            return f"{sys_part}User:\n{user_prompt}\n\nAssistant:\n"
        messages = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        try:
            return self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self.enable_thinking,
            )
        except TypeError:
            return self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    def _run_generation(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_new_tokens: int | None = None,
    ) -> str:
        self.load()
        budget = max_new_tokens or self.default_max_new_tokens or 2048
        prompt_text = self._format_prompt(system_prompt, user_prompt)
        inputs = self._tokenizer(
            prompt_text,
            return_tensors="pt",
            truncation=False,
        ).to(self._model.device)
        input_len = int(inputs["input_ids"].shape[1])

        if input_len + budget > self.context_window_tokens:
            raise ValueError(
                f"Input ({input_len} tokens) + budget ({budget}) exceeds model context window "
                f"({self.context_window_tokens}); explicit chunking/windowing required rather than silent truncation."
            )

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        from transformers import StoppingCriteria, StoppingCriteriaList

        class _RepetitionLoopStopper(StoppingCriteria):
            def __init__(self, tok: Any, prompt_len: int) -> None:
                self.tok = tok
                self.prompt_len = prompt_len
                self.triggered = False

            def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
                gen_len = int(input_ids.shape[1]) - self.prompt_len
                if gen_len < 256 or gen_len % 32 != 0:
                    return False
                decoded = self.tok.decode(input_ids[0][self.prompt_len :], skip_special_tokens=True)
                if detect_repetition_loop(decoded):
                    self.triggered = True
                    return True
                return False

        loop_stopper = _RepetitionLoopStopper(self._tokenizer, input_len)
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": budget,
            "do_sample": False,
            "temperature": None,
            "top_p": None,
            "top_k": None,
            "pad_token_id": self._tokenizer.pad_token_id or self._tokenizer.eos_token_id,
            "stopping_criteria": StoppingCriteriaList([loop_stopper]),
        }
        try:
            with torch.inference_mode():
                out_ids = self._model.generate(**inputs, **gen_kwargs)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                raise RuntimeError(
                    f"CUDA out of memory during generation (input_tokens={input_len}, budget={budget}). "
                    "Reduce --context-budget/--gen-budget or pass --device cpu."
                ) from exc
            raise

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        gen_tokens = out_ids[0][input_len:]
        output_len = int(gen_tokens.shape[0])
        raw_response = self._tokenizer.decode(gen_tokens, skip_special_tokens=True)

        if loop_stopper.triggered or detect_repetition_loop(raw_response):
            stop_reason = "repetition_loop"
        elif output_len >= budget:
            stop_reason = "truncated_max_tokens"
        else:
            stop_reason = "eos"

        peak_vram = (
            round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
            if torch.cuda.is_available()
            else 0.0
        )
        self.history.append(
            GenerationTelemetry(
                latency_ms=latency_ms,
                input_tokens=input_len,
                output_tokens=output_len,
                peak_vram_mb=peak_vram,
                generation_budget_tokens=budget,
                context_window_tokens=self.context_window_tokens,
                stop_reason=stop_reason,
                raw_response=raw_response,
            )
        )
        return raw_response

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_new_tokens: int | None = None,
    ) -> str:
        raw_response = self._run_generation(system_prompt, user_prompt, max_new_tokens=max_new_tokens)
        return strip_thinking_and_extract_json(raw_response)

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_new_tokens: int | None = None,
    ) -> str:
        """Generate natural-language prose reusing the loaded HF model without JSON stripping."""
        raw_response = self._run_generation(system_prompt, user_prompt, max_new_tokens=max_new_tokens)
        return _THINK_BLOCK_RE.sub("", raw_response).strip()
