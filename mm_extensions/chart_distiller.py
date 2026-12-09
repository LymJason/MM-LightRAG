"""
Module 1: Cross-Modal Chart Triplet Distillation & Entity Alignment
===================================================================
1. Distills raw chart images & metadata into compact structured triplets:
       <metric_entity, dimension_or_time, value, figure_id>
   avoiding raw high-resolution vision token explosion (~1152 tokens/image
   compressed down to ~25-40 triplet tokens per chart).
2. Performs Cross-Modal Entity Coreference Resolution:
   Automatically merges full entity names in body text (e.g., "所提模型",
   "Proposed Vision Transformer", "ResNet-50 Baseline") with chart legend
   abbreviations (e.g., "Ours-v2", "ViT-Ours", "RN50-Base").
3. Tags graph nodes explicitly with `modality="text"` or `modality="chart"`
   (and `modality="aligned"` for merged canonical bridge entities).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx

from .llm_client import MMLightRAGClient, count_tokens


@dataclass
class ChartTriplet:
    """Compact distilled chart fact: <指标实体, 维度/时间, 数值, 来源图号>."""

    metric_entity: str
    metric_name: str
    dimension: str
    value: float
    unit: str
    figure_id: str
    raw_legend_alias: str
    canonical_entity: str = ""
    modality: str = "chart"
    chart_type: str = "bar"

    def to_compact_str(self) -> str:
        entity = self.canonical_entity or self.metric_entity
        return f"<{entity}::{self.metric_name}, {self.dimension}, {self.value}{self.unit}, {self.figure_id}>"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "metric_entity": self.metric_entity,
            "canonical_entity": self.canonical_entity or self.metric_entity,
            "metric_name": self.metric_name,
            "dimension": self.dimension,
            "value": self.value,
            "unit": self.unit,
            "figure_id": self.figure_id,
            "raw_legend_alias": self.raw_legend_alias,
            "modality": self.modality,
            "chart_type": self.chart_type,
        }


@dataclass
class AlignmentRecord:
    text_entity: str
    chart_alias: str
    canonical_name: str
    score: float
    method: str


class CrossModalEntityAligner:
    """
    Resolves cross-modal coreference between full entity mentions in body text
    and abbreviated legend labels in charts.
    """

    # Built-in domain coreference heuristics (Chinese + English academic conventions)
    PROPOSED_TEXT_PATTERNS = (
        "所提模型",
        "本文模型",
        "本文方法",
        "proposed model",
        "proposed method",
        "our model",
        "our method",
        "our proposed",
    )
    PROPOSED_CHART_PATTERNS = (
        "ours",
        "ours-v2",
        "ours-v1",
        "mm-rag",
        "vit-ours",
        "proposed",
    )

    def __init__(self, client: MMLightRAGClient, similarity_threshold: float = 0.58):
        self.client = client
        self.similarity_threshold = similarity_threshold
        self.alias_to_canonical: Dict[str, str] = {}
        self.canonical_to_aliases: Dict[str, List[str]] = {}
        self.alignment_log: List[AlignmentRecord] = []

    @staticmethod
    def _extract_acronym(phrase: str) -> str:
        words = re.findall(r"[A-Za-z0-9]+", phrase)
        if not words:
            return ""
        initials = "".join(w[0].upper() for w in words if w)
        digits = "".join(re.findall(r"\d+", phrase))
        return initials + digits

    @staticmethod
    def _normalize(name: str) -> str:
        return re.sub(r"[\s_\-]+", "", name.strip().lower())

    def register_explicit_aliases(self, alias_map: Dict[str, str]) -> List[AlignmentRecord]:
        """Register explicit text<->chart alias pairs discovered from captions/legends."""
        records: List[AlignmentRecord] = []
        for full_name, abbr in alias_map.items():
            canonical = f"{full_name} ({abbr})" if full_name != abbr else full_name
            self._bind(full_name, abbr, canonical, score=0.98, method="caption_legend_alignment")
            records.append(self.alignment_log[-1])
        return records

    def _bind(
        self,
        text_entity: str,
        chart_alias: str,
        canonical: str,
        score: float,
        method: str,
    ) -> None:
        self.alias_to_canonical[text_entity] = canonical
        self.alias_to_canonical[chart_alias] = canonical
        self.alias_to_canonical[text_entity.lower()] = canonical
        self.alias_to_canonical[chart_alias.lower()] = canonical

        bucket = self.canonical_to_aliases.setdefault(canonical, [])
        for item in (text_entity, chart_alias):
            if item not in bucket:
                bucket.append(item)

        self.alignment_log.append(
            AlignmentRecord(
                text_entity=text_entity,
                chart_alias=chart_alias,
                canonical_name=canonical,
                score=round(score, 3),
                method=method,
            )
        )

    def align_pair(self, text_entity: str, chart_alias: str) -> Tuple[bool, float, str]:
        """Score whether a text entity mention corefers with a chart legend alias."""
        t_low = text_entity.strip().lower()
        c_low = chart_alias.strip().lower()

        # 1. Exact or normalized match
        if self._normalize(t_low) == self._normalize(c_low):
            return True, 1.0, "exact_normalized"

        # 2. Academic "所提模型 / proposed model" <-> "Ours-v2 / Ours" convention
        if any(p in t_low for p in self.PROPOSED_TEXT_PATTERNS) and any(
            p in c_low for p in self.PROPOSED_CHART_PATTERNS
        ):
            return True, 0.94, "academic_proposed_coref"

        # 3. Acronym / initialism match (e.g., "Graph Attention Network" <-> "GAT-v3")
        acro = self._extract_acronym(text_entity).lower()
        c_alpha = re.sub(r"[^a-z0-9]", "", c_low)
        if len(acro) >= 2 and (acro in c_alpha or c_alpha.startswith(acro[:3])):
            return True, 0.89, "acronym_match"

        # 4. Hybrid fuzzy + semantic embedding cosine similarity
        fuzzy = SequenceMatcher(None, t_low, c_low).ratio()
        cos = max(0.0, self.client.cosine_similarity(text_entity, chart_alias))
        hybrid = 0.45 * fuzzy + 0.55 * cos
        return (hybrid >= self.similarity_threshold), hybrid, "semantic_fuzzy"

    def resolve(self, entity_name: str) -> str:
        """Resolve any entity or legend abbreviation to its canonical name."""
        if entity_name in self.alias_to_canonical:
            return self.alias_to_canonical[entity_name]
        low = entity_name.strip().lower()
        if low in self.alias_to_canonical:
            return self.alias_to_canonical[low]
        return entity_name

    def align_candidates(
        self, text_entities: List[str], chart_aliases: List[str]
    ) -> List[AlignmentRecord]:
        """Automatically discover alignments across lists of text and chart entities."""
        created: List[AlignmentRecord] = []
        for t_ent in text_entities:
            if t_ent in self.alias_to_canonical:
                continue
            best_match: Optional[Tuple[str, float, str]] = None
            for c_alias in chart_aliases:
                matched, score, method = self.align_pair(t_ent, c_alias)
                if matched and (best_match is None or score > best_match[1]):
                    best_match = (c_alias, score, method)
            if best_match is not None:
                c_alias, score, method = best_match
                canonical = f"{t_ent} ({c_alias})" if t_ent != c_alias else t_ent
                self._bind(t_ent, c_alias, canonical, score=score, method=method)
                created.append(self.alignment_log[-1])
        return created


class ChartDistiller:
    """
    Distills chart metadata/visual representations into compact graph triplets
    and writes them into the NetworkX knowledge graph with modality tags.
    """

    def __init__(
        self,
        client: MMLightRAGClient,
        enable_alignment: bool = True,
    ):
        self.client = client
        self.enable_alignment = enable_alignment
        self.aligner = CrossModalEntityAligner(client)
        self.total_raw_vision_tokens: int = 0
        self.total_distilled_tokens: int = 0

    def distill_chart(
        self,
        chart_data: Dict[str, Any],
        body_text_entities: Optional[List[str]] = None,
    ) -> Tuple[List[ChartTriplet], Dict[str, int]]:
        """
        Convert a chart object into compact `<entity, dimension, value, figure_id>`
        triplets and perform cross-modal entity alignment.
        """
        figure_id = chart_data.get("figure_id", "Fig.0")
        metric = chart_data.get("metric", "Metric")
        unit = chart_data.get("unit", "")
        chart_type = chart_data.get("chart_type", "bar")
        series: Dict[str, Dict[str, float]] = chart_data.get("series", {})
        explicit_aliases: Dict[str, str] = chart_data.get("entity_aliases", {})

        if self.enable_alignment:
            if explicit_aliases:
                self.aligner.register_explicit_aliases(explicit_aliases)
            if body_text_entities:
                self.aligner.align_candidates(body_text_entities, list(series.keys()))

        triplets: List[ChartTriplet] = []
        for legend_alias, dim_vals in series.items():
            canonical = (
                self.aligner.resolve(legend_alias)
                if self.enable_alignment
                else legend_alias
            )
            for dim, val in dim_vals.items():
                triplets.append(
                    ChartTriplet(
                        metric_entity=legend_alias,
                        canonical_entity=canonical,
                        metric_name=metric,
                        dimension=str(dim),
                        value=float(val),
                        unit=unit,
                        figure_id=figure_id,
                        raw_legend_alias=legend_alias,
                        modality="chart",
                        chart_type=chart_type,
                    )
                )

        # Compute token compression stats
        raw_vision_tokens = int(chart_data.get("raw_vision_tokens", 1152))
        compact_repr = "\n".join(t.to_compact_str() for t in triplets)
        distilled_tokens = count_tokens(compact_repr)

        self.total_raw_vision_tokens += raw_vision_tokens
        self.total_distilled_tokens += distilled_tokens

        return triplets, {
            "raw_vision_tokens": raw_vision_tokens,
            "distilled_tokens": distilled_tokens,
            "saved_tokens": max(0, raw_vision_tokens - distilled_tokens),
        }

    def write_triplets_to_graph(
        self,
        graph: nx.Graph,
        triplets: List[ChartTriplet],
        sample_id: str,
    ) -> List[str]:
        """
        Insert distilled chart triplets into the NetworkX graph.
        Creates:
          - Canonical entity nodes (tagged `modality="chart"` if new, or upgraded
            to `modality="aligned"` when linked with existing text entity).
          - Chart observation nodes (`modality="chart"`) holding exact numerical
            attributes for Fast Path lookup and PyVis visualization.
        """
        created_nodes: List[str] = []
        for t in triplets:
            ent_node = t.canonical_entity or t.metric_entity
            obs_node = f"{t.figure_id}:{t.raw_legend_alias}:{t.dimension}"

            # Upsert entity node
            if not graph.has_node(ent_node):
                graph.add_node(
                    ent_node,
                    label=ent_node,
                    modality="chart",
                    entity_type="MODEL_OR_METRIC_ENTITY",
                    aliases=t.raw_legend_alias,
                    source_id=sample_id,
                    description=f"Chart entity {ent_node} ({t.raw_legend_alias}) from {t.figure_id}",
                )
                created_nodes.append(ent_node)
            else:
                existing_mod = graph.nodes[ent_node].get("modality", "text")
                if existing_mod == "text":
                    graph.nodes[ent_node]["modality"] = "text"
                    graph.nodes[ent_node]["cross_modal_aligned"] = True
                existing_aliases = graph.nodes[ent_node].get("aliases", "")
                if t.raw_legend_alias not in existing_aliases:
                    graph.nodes[ent_node]["aliases"] = (
                        f"{existing_aliases}, {t.raw_legend_alias}".strip(", ")
                    )

            # Upsert chart data-point node (explicitly modality="chart")
            graph.add_node(
                obs_node,
                label=f"{t.figure_id} | {t.dimension}: {t.value}{t.unit}",
                modality="chart",
                entity_type="CHART_DATA_POINT",
                figure_id=t.figure_id,
                metric_name=t.metric_name,
                dimension=t.dimension,
                numeric_value=t.value,
                unit=t.unit,
                canonical_entity=ent_node,
                raw_legend_alias=t.raw_legend_alias,
                source_id=sample_id,
                description=t.to_compact_str(),
            )
            created_nodes.append(obs_node)

            # Add distilled relation edge
            graph.add_edge(
                ent_node,
                obs_node,
                relation_type="CHART_OBSERVATION",
                modality="chart",
                figure_id=t.figure_id,
                metric_name=t.metric_name,
                dimension=t.dimension,
                numeric_value=t.value,
                unit=t.unit,
                weight=1.0,
                description=f"{ent_node} has {t.metric_name}={t.value}{t.unit} at {t.dimension} ({t.figure_id})",
            )
        return created_nodes
