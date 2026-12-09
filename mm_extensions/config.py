"""
Configuration and one-click feature switches for MM-LightRAG.
Reads settings from `.env` while defaulting safely to offline-reproducible mode
when no API key is configured.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv


def _env_bool(key: str, default: bool) -> bool:
    raw = os.getenv(key)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(key: str, default: float) -> float:
    raw = os.getenv(key)
    if raw is None:
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


@dataclass
class MMLightRAGConfig:
    """Central configuration with one-click ablation toggles."""

    name: str = "MM-LightRAG (Full)"
    working_dir: str = "./mm_rag_storage"

    # Module toggle switches (non-destructive incremental control)
    enable_chart_distillation: bool = True
    enable_entity_alignment: bool = True
    enable_entropy_pruning: bool = True
    enable_pragmatic_routing: bool = True
    enable_nli_conflict_detection: bool = True

    # API & Offline/Mock compatibility
    use_mock_mode: bool = True
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"

    # Module hyperparameters
    entropy_prune_keep_ratio: float = 0.45
    entropy_temperature: float = 0.25
    fast_path_confidence_threshold: float = 0.72
    nli_contradiction_threshold: float = 0.55
    top_k: int = 5

    @classmethod
    def from_env(
        cls,
        env_path: Optional[str] = None,
        working_dir: str = "./mm_rag_storage",
    ) -> "MMLightRAGConfig":
        """Load configuration from `.env` (auto-falling back to mock mode if no key)."""
        if env_path:
            load_dotenv(dotenv_path=env_path, override=False)
        else:
            default_env = Path(__file__).resolve().parent.parent / ".env"
            if default_env.exists():
                load_dotenv(dotenv_path=default_env, override=False)

        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        use_mock = _env_bool("MM_USE_MOCK", default=(not bool(api_key)))
        if not api_key:
            use_mock = True

        return cls(
            working_dir=working_dir,
            enable_chart_distillation=_env_bool("MM_ENABLE_CHART_DISTILLATION", True),
            enable_entity_alignment=_env_bool("MM_ENABLE_ENTITY_ALIGNMENT", True),
            enable_entropy_pruning=_env_bool("MM_ENABLE_ENTROPY_PRUNING", True),
            enable_pragmatic_routing=_env_bool("MM_ENABLE_PRAGMATIC_ROUTING", True),
            enable_nli_conflict_detection=_env_bool("MM_ENABLE_NLI_CONFLICT", True),
            use_mock_mode=use_mock,
            openai_api_key=api_key,
            openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
            embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
            entropy_prune_keep_ratio=_env_float("MM_ENTROPY_PRUNE_KEEP_RATIO", 0.45),
            fast_path_confidence_threshold=_env_float("MM_FAST_PATH_THRESHOLD", 0.72),
            nli_contradiction_threshold=_env_float("MM_NLI_CONTRADICTION_THRESHOLD", 0.55),
        )

    @classmethod
    def baseline(cls, working_dir: str = "./mm_rag_storage/baseline") -> "MMLightRAGConfig":
        """1. Baseline: Fair Naive Multimodal LightRAG (raw chart OCR/dump, no distillation/pruning/NLI)."""
        cfg = cls.from_env(working_dir=working_dir)
        cfg.name = "Baseline (Naive Multimodal LightRAG)"
        cfg.enable_chart_distillation = False
        cfg.enable_entity_alignment = False
        cfg.enable_entropy_pruning = False
        cfg.enable_pragmatic_routing = False
        cfg.enable_nli_conflict_detection = False
        return cfg

    @classmethod
    def with_chart_distillation(
        cls, working_dir: str = "./mm_rag_storage/chart_distill"
    ) -> "MMLightRAGConfig":
        """2. + Chart Distillation & Cross-Modal Entity Alignment."""
        cfg = cls.baseline(working_dir=working_dir)
        cfg.name = "+ Chart Distillation"
        cfg.enable_chart_distillation = True
        cfg.enable_entity_alignment = True
        return cfg

    @classmethod
    def with_entropy_pruning(
        cls, working_dir: str = "./mm_rag_storage/entropy_prune"
    ) -> "MMLightRAGConfig":
        """3. + Pragmatic Routing & Entropy Subgraph Pruning."""
        cfg = cls.with_chart_distillation(working_dir=working_dir)
        cfg.name = "+ Entropy Pruning"
        cfg.enable_entropy_pruning = True
        cfg.enable_pragmatic_routing = True
        return cfg

    @classmethod
    def full(cls, working_dir: str = "./mm_rag_storage/mm_full") -> "MMLightRAGConfig":
        """4. MM-LightRAG (Full): All 3 modules enabled including NLI conflict detection."""
        cfg = cls.with_entropy_pruning(working_dir=working_dir)
        cfg.name = "MM-LightRAG (Full)"
        cfg.enable_nli_conflict_detection = True
        return cfg
