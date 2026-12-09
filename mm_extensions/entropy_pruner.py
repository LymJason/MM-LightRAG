"""
Module 2: Pragmatic Information-Entropy Subgraph Pruning & Hybrid Routing
=========================================================================
1. Pragmatic Complexity Router (`PragmaticRouter`):
   - Identifies query intent:
     * Single-hop deterministic numerical lookup -> Fast Path (exact graph
       attribute lookup, near-zero LLM generation tokens, sub-ms latency).
     * Multi-hop comparison, causal reasoning, scientific claim verification,
       or conflict analysis -> Slow Path (LLM reasoning over pruned subgraph).
2. Information-Entropy Subgraph Pruner (`EntropySubgraphPruner`):
   - Computes semantic information gain between candidate subgraph edges and
     the query vector, penalizing low-information-density hub noise edges and
     pruning the high-entropy tail to cut Slow Path context token consumption.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

from .llm_client import MMLightRAGClient, count_tokens


@dataclass
class RouteDecision:
    route: str  # "fast_path" or "slow_path"
    intent: str  # "single_hop_numerical" | "multi_hop_reasoning" | "conflict_verification" | "scientific_verification"
    confidence: float
    reason: str


@dataclass
class FastPathResult:
    matched: bool
    answer: str
    matched_node: Optional[str] = None
    figure_id: Optional[str] = None
    numeric_value: Optional[float] = None
    unit: str = ""
    latency_ms: float = 0.0
    tokens_used: int = 0
    evidence: List[str] = field(default_factory=list)


@dataclass
class PrunedSubgraph:
    edges: List[Tuple[str, str, Dict[str, Any]]]
    original_edge_count: int
    pruned_edge_count: int
    original_entropy: float
    pruned_entropy: float
    original_context_tokens: int
    pruned_context_tokens: int


class PragmaticRouter:
    """Routes queries between Fast Path (graph attribute lookup) and Slow Path (LLM)."""

    SLOW_PATH_TRIGGERS = (
        "compare",
        "comparison",
        "which performs better",
        "by how much",
        "difference",
        "why",
        "cause",
        "because",
        "explain",
        "verify",
        "contradict",
        "conflict",
        "冲突",
        "核验",
        "对比",
        "比较",
        "原因",
        "趋势",
        "是否矛盾",
    )

    FAST_PATH_TRIGGERS = (
        "what is the",
        "what was the",
        "how much is",
        "value of",
        "score of",
        "accuracy of",
        "latency of",
        "是多少",
        "数值为",
    )

    def __init__(self, confidence_threshold: float = 0.72):
        self.confidence_threshold = confidence_threshold

    def route(self, query: str) -> RouteDecision:
        q_low = query.strip().lower()

        # Check multi-hop / verification / conflict triggers first (higher priority)
        if any(tok in q_low for tok in ("contradict", "conflict", "冲突", "核验", "是否矛盾")):
            return RouteDecision(
                route="slow_path",
                intent="conflict_verification",
                confidence=0.95,
                reason="Detected cross-modal conflict verification intent.",
            )

        if "verify the scientific claim" in q_low or q_low.startswith("verify"):
            return RouteDecision(
                route="slow_path",
                intent="scientific_verification",
                confidence=0.94,
                reason="Detected scientific claim verification intent.",
            )

        if any(tok in q_low for tok in self.SLOW_PATH_TRIGGERS):
            return RouteDecision(
                route="slow_path",
                intent="multi_hop_reasoning",
                confidence=0.90,
                reason="Detected multi-hop comparison or causal reasoning intent.",
            )

        # Single-hop deterministic numerical query
        has_fig = bool(re.search(r"fig\.?\s*[a-z0-9]+", q_low))
        has_fast_phrase = any(tok in q_low for tok in self.FAST_PATH_TRIGGERS)
        if has_fast_phrase or has_fig:
            conf = 0.92 if (has_fast_phrase and has_fig) else 0.78
            if conf >= self.confidence_threshold:
                return RouteDecision(
                    route="fast_path",
                    intent="single_hop_numerical",
                    confidence=conf,
                    reason="Single-hop deterministic numerical lookup routed to Fast Path.",
                )

        return RouteDecision(
            route="slow_path",
            intent="multi_hop_reasoning",
            confidence=0.65,
            reason="Defaulting open-ended query to Slow Path.",
        )

    def execute_fast_path(
        self,
        graph: nx.Graph,
        query: str,
        entity_resolver: Optional[Any] = None,
    ) -> FastPathResult:
        """
        Execute near-zero-cost exact graph attribute lookup over CHART_DATA_POINT nodes.
        """
        t0 = time.perf_counter()
        q_low = query.lower()

        # Extract figure reference if present (e.g., "Fig.1", "Fig.C3")
        fig_match = re.search(r"(fig\.\s*[a-z0-9]+)", query, flags=re.IGNORECASE)
        target_fig = fig_match.group(1).replace(" ", "") if fig_match else None

        best_score = 0.0
        best_node: Optional[str] = None
        best_data: Optional[Dict[str, Any]] = None

        for node_id, data in graph.nodes(data=True):
            if data.get("entity_type") != "CHART_DATA_POINT":
                continue

            fig_id = str(data.get("figure_id", ""))
            dim = str(data.get("dimension", ""))
            metric = str(data.get("metric_name", ""))
            canonical = str(data.get("canonical_entity", ""))
            raw_alias = str(data.get("raw_legend_alias", ""))

            score = 0.0
            if target_fig and fig_id.lower() == target_fig.lower():
                score += 3.0
            elif target_fig and fig_id.lower() != target_fig.lower():
                continue  # Strict figure filter when figure ID is explicitly specified

            if dim and re.search(rf"\b{re.escape(dim.lower())}\b", q_low):
                score += 2.5
            elif dim and dim.lower() in q_low:
                score += 1.8

            if metric and metric.lower() in q_low:
                score += 1.5

            # Check canonical entity or raw legend alias match
            ent_hit = False
            if raw_alias and raw_alias.lower() in q_low:
                score += 2.5
                ent_hit = True
            if canonical and canonical.lower() in q_low:
                score += 2.5
                ent_hit = True
            if not ent_hit and canonical:
                # Check constituent parts of "Full Name (Alias)"
                parts = [p.strip("() ").lower() for p in re.split(r"[()]", canonical) if p.strip()]
                if any(len(p) >= 2 and p in q_low for p in parts):
                    score += 2.2
                    ent_hit = True

            if score > best_score:
                best_score = score
                best_node = node_id
                best_data = data

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        if best_node is not None and best_data is not None and best_score >= 5.5:
            val = best_data.get("numeric_value")
            unit = best_data.get("unit", "")
            fig_id = best_data.get("figure_id", "")
            dim = best_data.get("dimension", "")
            metric = best_data.get("metric_name", "")
            canonical = best_data.get("canonical_entity", "")
            answer = f"{val}{unit} (Fast-Path Graph Lookup: {canonical} | {metric} at {dim} in {fig_id})"
            return FastPathResult(
                matched=True,
                answer=answer,
                matched_node=best_node,
                figure_id=fig_id,
                numeric_value=float(val) if val is not None else None,
                unit=unit,
                latency_ms=max(0.15, elapsed_ms),
                tokens_used=0,  # Zero LLM generation tokens!
                evidence=[best_data.get("description", answer)],
            )

        return FastPathResult(
            matched=False,
            answer="",
            latency_ms=elapsed_ms,
            tokens_used=0,
        )


class EntropySubgraphPruner:
    """
    Prunes retrieved candidate subgraph edges using semantic information gain
    and Shannon entropy filtering to eliminate noisy weak-association edges.
    """

    def __init__(
        self,
        client: MMLightRAGClient,
        keep_ratio: float = 0.45,
        temperature: float = 0.25,
        min_keep_edges: int = 3,
        max_keep_edges: int = 12,
    ):
        self.client = client
        self.keep_ratio = keep_ratio
        self.temperature = temperature
        self.min_keep_edges = min_keep_edges
        self.max_keep_edges = max_keep_edges

    @staticmethod
    def _shannon_entropy(probs: np.ndarray) -> float:
        p = probs[probs > 1e-12]
        if p.size == 0:
            return 0.0
        return float(-np.sum(p * np.log2(p)))

    @staticmethod
    def _edge_to_text(u: str, v: str, data: Dict[str, Any]) -> str:
        desc = data.get("description")
        if desc:
            return str(desc)
        rel = data.get("relation_type", "RELATED_TO")
        return f"{u} -[{rel}]-> {v}"

    def prune(
        self,
        graph: nx.Graph,
        query: str,
        candidate_edges: List[Tuple[str, str, Dict[str, Any]]],
    ) -> PrunedSubgraph:
        """
        Compute semantic relevance & information gain for each candidate edge,
        then prune low-information-density edges while preserving conflict &
        high-gain cross-modal edges.
        """
        if not candidate_edges:
            return PrunedSubgraph(
                edges=[],
                original_edge_count=0,
                pruned_edge_count=0,
                original_entropy=0.0,
                pruned_entropy=0.0,
                original_context_tokens=0,
                pruned_context_tokens=0,
            )

        orig_texts = [self._edge_to_text(u, v, d) for u, v, d in candidate_edges]
        orig_tokens = count_tokens("\n".join(orig_texts))

        q_vec = self.client.embed(query)
        q_low = query.lower()
        scores = np.zeros(len(candidate_edges), dtype=np.float32)

        for idx, (u, v, data) in enumerate(candidate_edges):
            edge_text = orig_texts[idx]
            e_vec = self.client.embed(edge_text)
            cos = max(0.0, self.client.local_embedder.cosine(q_vec, e_vec))

            # Lexical anchor bonus (exact figure / dimension / entity hit)
            lex_bonus = 0.0
            fig_id = str(data.get("figure_id", "")).lower()
            dim_str = str(data.get("dimension", "")).lower()
            if fig_id and fig_id in q_low:
                lex_bonus += 0.45
            if dim_str and len(dim_str) >= 2 and dim_str in q_low:
                lex_bonus += 0.35
            if u.lower() in q_low or v.lower() in q_low:
                lex_bonus += 0.25

            # Degree centrality penalty (down-weight generic noisy hubs)
            deg_u = graph.degree(u) if graph.has_node(u) else 1
            deg_v = graph.degree(v) if graph.has_node(v) else 1
            hub_penalty = 1.0 / (1.0 + 0.15 * math.log1p(max(deg_u, deg_v)))

            # Priority boost for conflict edges so NLI provenance is never pruned away
            conflict_boost = 0.55 if data.get("relation_type") == "CONFLICT" else 0.0

            scores[idx] = (cos + lex_bonus) * hub_penalty + conflict_boost

        # Softmax probability distribution over edges
        scaled = (scores - np.max(scores)) / max(self.temperature, 1e-4)
        exp_s = np.exp(scaled)
        probs = exp_s / (np.sum(exp_s) + 1e-12)
        orig_entropy = self._shannon_entropy(probs)

        # Information gain per edge: p_i * log2(N * p_i) (positive when edge carries above-uniform info)
        n_edges = len(candidate_edges)
        info_gains = np.array(
            [
                float(probs[i] * math.log2(max(1e-9, n_edges * probs[i])))
                for i in range(n_edges)
            ],
            dtype=np.float32,
        )

        # Rank by combined information gain + raw score
        ranked_indices = np.argsort(-(info_gains + 0.5 * scores))
        target_keep = max(
            self.min_keep_edges,
            min(self.max_keep_edges, int(math.ceil(n_edges * self.keep_ratio))),
        )
        kept_indices = list(ranked_indices[:target_keep])

        # Always retain top conflict edge if present in candidates
        for idx, (_, _, d) in enumerate(candidate_edges):
            if d.get("relation_type") == "CONFLICT" and idx not in kept_indices:
                kept_indices.append(idx)

        kept_edges = [candidate_edges[i] for i in kept_indices]
        kept_probs = probs[kept_indices]
        kept_probs = kept_probs / (np.sum(kept_probs) + 1e-12)
        pruned_entropy = self._shannon_entropy(kept_probs)

        pruned_texts = [orig_texts[i] for i in kept_indices]
        pruned_tokens = count_tokens("\n".join(pruned_texts))

        return PrunedSubgraph(
            edges=kept_edges,
            original_edge_count=n_edges,
            pruned_edge_count=len(kept_edges),
            original_entropy=round(orig_entropy, 4),
            pruned_entropy=round(pruned_entropy, 4),
            original_context_tokens=orig_tokens,
            pruned_context_tokens=pruned_tokens,
        )
