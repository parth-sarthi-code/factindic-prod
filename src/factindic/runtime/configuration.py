"""Validated production configuration for FactIndic release runtime."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator
import yaml


class ConfigurationError(ValueError):
    """Raised when production configuration is invalid or incomplete."""


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


class ProductionConfig(BaseModel):
    """Single source of truth for FactIndic production runtime settings."""

    environment: Literal["production", "staging", "local"] = "production"
    model_id: str = "LiquidAI/LFM3-1.7B"
    model_revision: str = "1da06bec6a81"
    nli_model_id: str = "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli"
    nli_revision: str = "0a71e92a985b6e1ad1828cf67ce9c459639c1dca"
    device: Literal["auto", "cuda", "cpu"] = "auto"
    allow_cpu_fallback: bool = True
    offline_mode: bool = False
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    context_window_tokens: int = Field(default=262_144, ge=2048, le=262_144)

    max_input_chars: int = Field(default=250_000, ge=100, le=1_000_000)
    default_mode: Literal["transformer_arch", "deterministic", "lfm3_p1", "lfm3_comprehensive"] = "transformer_arch"
    default_summary_length: Literal["short", "concise", "detailed"] = "concise"
    default_fact_budget: int = Field(default=6, ge=1, le=12)
    default_max_revisions: int = Field(default=2, ge=0, le=4)
    extraction_max_new_tokens: int = Field(default=320, ge=64, le=2048)
    comprehensive_max_new_tokens: int = Field(default=1536, ge=256, le=4096)
    enable_clause_coverage: bool = True
    use_nli: bool = True
    use_llm_summary: bool = True

    request_timeout_seconds: float = Field(default=120.0, ge=5.0, le=600.0)
    max_concurrent_requests: int = Field(default=1, ge=1, le=8)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    save_artifacts: bool = False
    artifacts_dir: str = "outputs/web_runs"
    examples_path: str = "configs/production/examples.json"

    @field_validator("model_id", "model_revision", "nli_model_id", "nli_revision")
    @classmethod
    def _non_empty_pinned(cls, value: str) -> str:
        cleaned = (value or "").strip()
        if not cleaned:
            raise ValueError("Model identifier and pinned revision must be non-empty.")
        return cleaned

    def resolved_artifacts_dir(self) -> Path:
        p = Path(self.artifacts_dir)
        return p if p.is_absolute() else (_repo_root() / p)

    def resolved_examples_path(self) -> Path:
        p = Path(self.examples_path)
        return p if p.is_absolute() else (_repo_root() / p)

    def public_status(self) -> dict[str, Any]:
        """Return safe non-secret configuration view for /api/config."""
        return {
            "environment": self.environment,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "nli_model_id": self.nli_model_id,
            "nli_revision": self.nli_revision,
            "device": self.device,
            "allow_cpu_fallback": self.allow_cpu_fallback,
            "offline_mode": self.offline_mode,
            "max_input_chars": self.max_input_chars,
            "default_mode": self.default_mode,
            "default_summary_length": self.default_summary_length,
            "default_fact_budget": self.default_fact_budget,
            "default_max_revisions": self.default_max_revisions,
            "enable_clause_coverage": self.enable_clause_coverage,
            "use_nli": self.use_nli,
            "use_llm_summary": self.use_llm_summary,
            "request_timeout_seconds": self.request_timeout_seconds,
            "max_concurrent_requests": self.max_concurrent_requests,
            "log_level": self.log_level,
            "save_artifacts": self.save_artifacts,
        }


def load_production_config(config_path: Path | str | None = None) -> ProductionConfig:
    """Load and validate ProductionConfig from YAML + FACTINDIC_* environment overrides."""
    raw: dict[str, Any] = {}
    default_yaml = _repo_root() / "configs" / "production" / "production.yaml"
    chosen_path = Path(config_path) if config_path else (
        Path(os.environ["FACTINDIC_CONFIG_PATH"]) if os.environ.get("FACTINDIC_CONFIG_PATH") else default_yaml
    )
    if config_path is not None and not chosen_path.exists():
        raise ConfigurationError(f"Production config file not found: {chosen_path}")
    if chosen_path.exists():
        loaded = yaml.safe_load(chosen_path.read_text(encoding="utf-8"))
        if loaded is not None:
            if not isinstance(loaded, dict):
                raise ConfigurationError(f"Invalid YAML structure in {chosen_path}: expected mapping")
            raw.update(loaded)

    env_overrides: dict[str, Any] = {}
    str_map = {
        "FACTINDIC_ENV": "environment",
        "FACTINDIC_MODEL_ID": "model_id",
        "FACTINDIC_MODEL_REVISION": "model_revision",
        "FACTINDIC_NLI_MODEL_ID": "nli_model_id",
        "FACTINDIC_NLI_REVISION": "nli_revision",
        "FACTINDIC_DEVICE": "device",
        "FACTINDIC_DTYPE": "dtype",
        "FACTINDIC_LOG_LEVEL": "log_level",
        "FACTINDIC_ARTIFACTS_DIR": "artifacts_dir",
        "FACTINDIC_DEFAULT_MODE": "default_mode",
    }
    for env_k, cfg_k in str_map.items():
        if env_k in os.environ and os.environ[env_k].strip():
            env_overrides[cfg_k] = os.environ[env_k].strip()

    bool_map = {
        "FACTINDIC_OFFLINE": "offline_mode",
        "FACTINDIC_ALLOW_CPU_FALLBACK": "allow_cpu_fallback",
        "FACTINDIC_USE_NLI": "use_nli",
        "FACTINDIC_USE_LLM_SUMMARY": "use_llm_summary",
        "FACTINDIC_SAVE_ARTIFACTS": "save_artifacts",
        "FACTINDIC_ENABLE_CLAUSE_COVERAGE": "enable_clause_coverage",
    }
    for env_k, cfg_k in bool_map.items():
        if env_k in os.environ and os.environ[env_k].strip():
            val = os.environ[env_k].strip().lower()
            if val in {"1", "true", "yes"}:
                env_overrides[cfg_k] = True
            elif val in {"0", "false", "no"}:
                env_overrides[cfg_k] = False
            else:
                raise ConfigurationError(f"Invalid boolean value for {env_k}: {os.environ[env_k]!r}")

    int_map = {
        "FACTINDIC_MAX_INPUT_CHARS": "max_input_chars",
        "FACTINDIC_MAX_CONCURRENT_REQUESTS": "max_concurrent_requests",
        "FACTINDIC_FACT_BUDGET": "default_fact_budget",
    }
    for env_k, cfg_k in int_map.items():
        if env_k in os.environ and os.environ[env_k].strip():
            try:
                env_overrides[cfg_k] = int(os.environ[env_k].strip())
            except ValueError as exc:
                raise ConfigurationError(f"Invalid integer for {env_k}: {os.environ[env_k]!r}") from exc

    if os.environ.get("FACTINDIC_TIMEOUT_SECONDS", "").strip():
        try:
            env_overrides["request_timeout_seconds"] = float(os.environ["FACTINDIC_TIMEOUT_SECONDS"].strip())
        except ValueError as exc:
            raise ConfigurationError("Invalid float for FACTINDIC_TIMEOUT_SECONDS") from exc

    raw.update(env_overrides)
    try:
        return ProductionConfig.model_validate(raw)
    except Exception as exc:
        raise ConfigurationError(f"Invalid FactIndic production configuration: {exc}") from exc
