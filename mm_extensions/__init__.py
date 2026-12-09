"""
MM-LightRAG: Multimodal Lightweight Knowledge Graph & Fact Verification Extensions.

Non-destructive incremental modules extending HKUDS/LightRAG:
  - config.py          : Feature switches & .env configuration
  - llm_client.py      : OpenAI-compatible + offline local/mock LLM & embedding client
  - chart_distiller.py : Module 1 - Chart triplet distillation & cross-modal entity alignment
  - entropy_pruner.py  : Module 2 - Pragmatic complexity routing & entropy subgraph pruning
  - nli_conflict.py    : Module 3 - NLI conflict detection & red dashed edge provenance
  - mm_lightrag.py     : Unified MM-LightRAG engine integrating all modules with LightRAG
"""

from .config import MMLightRAGConfig
from .chart_distiller import ChartDistiller, ChartTriplet, CrossModalEntityAligner
from .entropy_pruner import EntropySubgraphPruner, PragmaticRouter, RouteDecision
from .nli_conflict import NLIConflictDetector, ConflictVerdict
from .mm_lightrag import MMLightRAG

__all__ = [
    "MMLightRAGConfig",
    "ChartDistiller",
    "ChartTriplet",
    "CrossModalEntityAligner",
    "EntropySubgraphPruner",
    "PragmaticRouter",
    "RouteDecision",
    "NLIConflictDetector",
    "ConflictVerdict",
    "MMLightRAG",
]
