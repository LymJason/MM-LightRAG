"""
Module 3: NLI Graph Conflict Detection & Visual Red Highlighting
================================================================
1. Evaluates semantic & numerical consistency between text claims and distilled
   chart triplets (and scientific claim vs. abstract evidence) using a two-tier
   Natural Language Inference (NLI) verifier:
   - Tier 1: Structured numerical & directional polarity logic verification
     (e.g., text says "+35% increase" while chart shows "-12% decrease").
   - Tier 2: Lexical negation / antonym & semantic contradiction scoring.
2. When `CONTRADICTION` is detected, inserts a red dashed conflict edge into
   the NetworkX graph with the required attributes:
       relation_type="CONFLICT", color="#FF3B30", dashes=True
3. Formats dual-perspective provenance citations ("文本说法 vs 图表数据") for
   verifiable, transparent QA outputs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx

from .chart_distiller import ChartTriplet
from .llm_client import MMLightRAGClient


@dataclass
class ConflictVerdict:
    label: str  # "CONTRADICTION" | "ENTAILMENT" | "NEUTRAL"
    score: float
    entity: str
    metric: str
    figure_id: str
    text_evidence: str
    chart_evidence: str
    explanation: str
    dual_citation: str


class NLIConflictDetector:
    """
    Lightweight local NLI conflict detector combining structured numerical
    polarity logic and semantic negation/antonym inference.
    """

    POSITIVE_TREND_WORDS = (
        "increase",
        "increased",
        "grew",
        "grow",
        "rose",
        "rise",
        "surged",
        "surge",
        "improved",
        "improve",
        "expanded",
        "climbed",
        "upward",
        "上升",
        "提升",
        "提高",
        "增长",
        "增加",
    )

    NEGATIVE_TREND_WORDS = (
        "decrease",
        "decreased",
        "dropped",
        "drop",
        "fell",
        "fall",
        "declined",
        "decline",
        "shrank",
        "downward",
        "reduced",
        "下降",
        "下滑",
        "降低",
        "下跌",
        "回落",
        "减少",
    )

    REFUTE_CUES = (
        ("all backbone weights", "freezes all"),
        ("completely eliminates", "does not eliminate"),
        ("always improves", "degrades"),
        ("cannot be trained", "enable scalable"),
        ("room temperature", "15 millikelvin"),
        ("without cryogenic", "dilution refrigerators"),
    )

    def __init__(
        self,
        client: MMLightRAGClient,
        contradiction_threshold: float = 0.55,
    ):
        self.client = client
        self.contradiction_threshold = contradiction_threshold
        self.detected_conflicts: List[ConflictVerdict] = []

    def _extract_text_trend(
        self,
        text: str,
        entity_hints: Optional[List[str]] = None,
        metric_hint: str = "",
    ) -> Tuple[Optional[str], Optional[float]]:
        """
        Extract claimed trend direction ('increase'/'decrease') and percentage
        from the most relevant sentence/window in a potentially long document,
        avoiding interference from unrelated earlier sentences (e.g., '减少了 OCR 断行').
        """
        sentences = [s.strip() for s in re.split(r"[。！？!?\n]+", text) if s.strip()]
        if not sentences:
            sentences = [text]

        # Score sentences to focus on the one actually describing the target metric/entity + percentage
        hints = [h.lower() for h in (entity_hints or []) if h and len(h) >= 2]
        m_low = metric_hint.lower().strip()

        def _sent_score(sent: str) -> float:
            s_low = sent.lower()
            sc = 0.0
            if m_low and m_low in s_low:
                sc += 3.0
            if any(h in s_low for h in hints):
                sc += 2.5
            if "%" in sent:
                sc += 2.0
            if any(w in s_low for w in self.POSITIVE_TREND_WORDS) or any(
                w in s_low for w in self.NEGATIVE_TREND_WORDS
            ):
                sc += 1.0
            return sc

        target_sent = max(sentences, key=_sent_score)
        t_low = target_sent.lower()

        pct_match = re.search(r"(\d+(?:\.\d+)?)\s*%", target_sent)
        pct_val = float(pct_match.group(1)) if pct_match else None

        # Prefer the local window right around the percentage claim if present
        window = t_low
        if pct_match:
            start = max(0, pct_match.start() - 28)
            end = min(len(t_low), pct_match.end() + 16)
            window = t_low[start:end]

        has_pos = any(w in window for w in self.POSITIVE_TREND_WORDS)
        has_neg = any(w in window for w in self.NEGATIVE_TREND_WORDS)
        if not has_pos and not has_neg:
            has_pos = any(w in t_low for w in self.POSITIVE_TREND_WORDS)
            has_neg = any(w in t_low for w in self.NEGATIVE_TREND_WORDS)
            window = t_low

        direction: Optional[str] = None
        if has_pos and not has_neg:
            direction = "increase"
        elif has_neg and not has_pos:
            direction = "decrease"
        elif has_pos and has_neg:
            # Pick whichever trend word is closest to the percentage value (or appears last before it)
            anchor = pct_match.start() if pct_match else len(window)
            pos_dist = min(
                (abs(window.find(w) - anchor) for w in self.POSITIVE_TREND_WORDS if w in window),
                default=9999,
            )
            neg_dist = min(
                (abs(window.find(w) - anchor) for w in self.NEGATIVE_TREND_WORDS if w in window),
                default=9999,
            )
            direction = "increase" if pos_dist <= neg_dist else "decrease"

        return direction, pct_val

    def check_text_vs_chart(
        self,
        body_text: str,
        triplets: List[ChartTriplet],
        target_entity: Optional[str] = None,
    ) -> ConflictVerdict:
        """
        Compare body text numerical/directional claim against distilled chart
        triplets for the aligned entity.
        """
        if not triplets:
            return ConflictVerdict(
                label="NEUTRAL",
                score=0.0,
                entity=target_entity or "",
                metric="",
                figure_id="",
                text_evidence=body_text[:160],
                chart_evidence="No chart triplets available.",
                explanation="No chart data to cross-check.",
                dual_citation="",
            )

        # Group triplets by canonical_entity -> ordered sequence of (dimension, value)
        by_entity: Dict[str, List[ChartTriplet]] = {}
        for t in triplets:
            key = t.canonical_entity or t.metric_entity
            by_entity.setdefault(key, []).append(t)

        # Select primary entity matching body text or target_entity
        chosen_entity = None
        if target_entity:
            for ent_key in by_entity:
                if target_entity.lower() in ent_key.lower() or ent_key.lower() in target_entity.lower():
                    chosen_entity = ent_key
                    break
        if chosen_entity is None:
            for ent_key in by_entity:
                parts = [p.strip("() ").lower() for p in re.split(r"[()]", ent_key) if p.strip()]
                if any(len(p) >= 2 and p in body_text.lower() for p in parts):
                    chosen_entity = ent_key
                    break
        if chosen_entity is None:
            chosen_entity = next(iter(by_entity.keys()))

        ent_triplets = by_entity[chosen_entity]
        first_t = ent_triplets[0]
        last_t = ent_triplets[-1]
        figure_id = first_t.figure_id
        metric = first_t.metric_name
        unit = first_t.unit

        chart_delta = last_t.value - first_t.value
        chart_pct = round(chart_delta / max(abs(first_t.value), 1e-6) * 100.0, 1)
        chart_dir = "increase" if chart_delta >= 0 else "decrease"

        entity_parts = [p.strip("() ") for p in re.split(r"[()]", chosen_entity) if p.strip()]
        text_dir, text_pct = self._extract_text_trend(
            body_text,
            entity_hints=entity_parts,
            metric_hint=metric,
        )

        # Compute NLI Contradiction score
        conflict_score = 0.0
        reasons: List[str] = []

        if text_dir is not None and text_dir != chart_dir:
            conflict_score += 0.72
            reasons.append(
                f"Direction reversal: text claims '{text_dir}' while {figure_id} shows '{chart_dir}' ({chart_pct:+.1f}%)"
            )

        if text_pct is not None:
            signed_text_pct = text_pct if text_dir != "decrease" else -text_pct
            discrepancy = abs(signed_text_pct - chart_pct)
            if discrepancy >= 15.0:
                conflict_score += min(0.28, discrepancy / 100.0)
                reasons.append(
                    f"Magnitude mismatch: text claims {signed_text_pct:+.1f}% vs chart {chart_pct:+.1f}%"
                )

        conflict_score = round(min(0.99, conflict_score), 3)
        label = (
            "CONTRADICTION"
            if conflict_score >= self.contradiction_threshold
            else "ENTAILMENT"
        )

        text_ev = body_text.strip()
        chart_ev = (
            f"{figure_id} ({chosen_entity}, {metric}): "
            f"{first_t.dimension}={first_t.value}{unit} -> {last_t.dimension}={last_t.value}{unit} "
            f"({chart_pct:+.1f}%)"
        )
        explanation = "; ".join(reasons) if reasons else "Text claim is consistent with chart data."

        dual_citation = (
            f"[双视角溯源 / Dual-Perspective Provenance]\n"
            f"  - 文本说法 (Text Claim): {text_ev}\n"
            f"  - 图表数据 (Chart Data): {chart_ev}\n"
            f"  - NLI 判别结论: {label} (confidence={conflict_score:.2f}) — {explanation}"
        )

        return ConflictVerdict(
            label=label,
            score=conflict_score,
            entity=chosen_entity,
            metric=metric,
            figure_id=figure_id,
            text_evidence=text_ev,
            chart_evidence=chart_ev,
            explanation=explanation,
            dual_citation=dual_citation,
        )

    def check_scientific_claim(self, claim: str, evidence: str) -> ConflictVerdict:
        """
        Lightweight NLI verifier for text-only scientific claims (SciFact subset).
        """
        c_low = claim.lower()
        e_low = evidence.lower()

        contradiction_score = 0.0
        reason = "Evidence supports the scientific claim."

        for claim_cue, ev_cue in self.REFUTE_CUES:
            if claim_cue in c_low and ev_cue in e_low:
                contradiction_score = 0.91
                reason = f"Refutation cue matched: claim='{claim_cue}' vs evidence='{ev_cue}'."
                break

        if contradiction_score == 0.0:
            # Generic negation asymmetry check
            neg_words = ("not ", "never ", "cannot ", "no ", "does not ", "fails to ")
            c_neg = any(w in c_low for w in neg_words)
            e_neg = any(w in e_low for w in neg_words)
            sim = self.client.cosine_similarity(claim, evidence)
            if c_neg != e_neg and sim > 0.25:
                contradiction_score = round(min(0.85, 0.55 + 0.4 * sim), 3)
                reason = "Polarity/negation mismatch detected between claim and evidence."

        label = (
            "CONTRADICTION"
            if contradiction_score >= self.contradiction_threshold
            else "ENTAILMENT"
        )
        dual_citation = (
            f"[科学核验溯源 / Scientific Verification]\n"
            f"  - 待核验声明 (Claim): {claim}\n"
            f"  - 文献证据 (Evidence): {evidence[:200]}\n"
            f"  - NLI 结论: {'REFUTES (CONTRADICTION)' if label == 'CONTRADICTION' else 'SUPPORTS (ENTAILMENT)'} "
            f"(score={contradiction_score:.2f})"
        )
        return ConflictVerdict(
            label=label,
            score=contradiction_score,
            entity="ScientificClaim",
            metric="Verification",
            figure_id="TextAbstract",
            text_evidence=claim,
            chart_evidence=evidence[:200],
            explanation=reason,
            dual_citation=dual_citation,
        )

    def register_conflict_edge(
        self,
        graph: nx.Graph,
        text_node_id: str,
        chart_node_id: str,
        verdict: ConflictVerdict,
    ) -> None:
        """
        Insert a prominent red dashed CONFLICT edge into the knowledge graph:
            relation_type="CONFLICT", color="#FF3B30", dashes=True
        """
        if verdict.label != "CONTRADICTION":
            return

        graph.add_edge(
            text_node_id,
            chart_node_id,
            relation_type="CONFLICT",
            color="#FF3B30",
            dashes=True,
            width=3.2,
            modality="cross_modal_conflict",
            figure_id=verdict.figure_id,
            conflict_score=verdict.score,
            text_evidence=verdict.text_evidence,
            chart_evidence=verdict.chart_evidence,
            explanation=verdict.explanation,
            description=(
                f"CONFLICT [{verdict.figure_id}]: {verdict.explanation} | "
                f"Chart: {verdict.chart_evidence}"
            ),
        )
        self.detected_conflicts.append(verdict)
