#!/usr/bin/env python3
"""
MM-LightRAG Automated Ablation Study
====================================
Evaluates 4 configurations on `data/eval_benchmark.json` (120 samples):
  1. Baseline (Text-Only LightRAG)
  2. + Chart Distillation (Chart Triplet Distillation & Cross-Modal Alignment)
  3. + Entropy Pruning (+ Pragmatic Routing & Entropy Subgraph Pruning)
  4. MM-LightRAG (Full) (+ NLI Conflict Detection & Dual-Perspective Provenance)

Outputs:
  - results/ablation_report.md
  - results/ablation_metrics.csv
  - results/mm_lightrag_full.graphml
  - results/ablation_charts.png
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from data_pipeline.build_benchmark import BENCHMARK_PATH, build_benchmark
from mm_extensions.config import MMLightRAGConfig
from mm_extensions.mm_lightrag import MMLightRAG, QueryResult


PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"


def _evaluate_qa_correct(sample: Dict[str, Any], result: QueryResult) -> bool:
    """Evaluate answer correctness against gold target (supports English & Chinese LLM responses)."""
    ans_low = result.answer.lower()
    subset = sample.get("subset", "chartqa")

    if subset == "chartqa":
        gold_val = sample.get("gold_value")
        if gold_val is not None:
            val_str = f"{gold_val:.1f}"
            val_int = str(int(round(gold_val)))
            if val_str in ans_low or (val_str.endswith(".0") and val_int in ans_low):
                return True
        return str(sample.get("gold_answer", "")).lower() in ans_low

    if subset == "scifact":
        gold = str(sample.get("gold_answer", "")).upper()
        refute_cues = (
            "refutes",
            "refute",
            "contradiction",
            "contradicts",
            "false",
            "incorrect",
            "not supported",
            "反驳",
            "错误",
            "不支持",
            "不成立",
            "否定",
            "矛盾",
        )
        support_cues = (
            "supports",
            "support",
            "entailment",
            "true",
            "correct",
            "supported",
            "支持",
            "正确",
            "成立",
            "符合",
            "一致",
        )
        if gold == "REFUTES":
            return any(c in ans_low for c in refute_cues)
        return any(c in ans_low for c in support_cues) and not any(
            c in ans_low for c in ("refutes", "false", "反驳", "不支持", "不成立")
        )

    if subset == "cross_modal_conflict":
        conflict_cues = (
            "conflict",
            "contradict",
            "inconsistent",
            "mismatch",
            "discrepancy",
            "冲突",
            "矛盾",
            "不一致",
            "相反",
            "不符",
        )
        neg_cues = ("no conflict", "无冲突", "不存在冲突", "没有冲突")
        return any(c in ans_low for c in conflict_cues) and not any(c in ans_low for c in neg_cues)

    return False


def _evaluate_recall_at_5(sample: Dict[str, Any], result: QueryResult) -> bool:
    """Check whether any of the top-5 retrieved nodes hits the gold entity/figure."""
    top5 = [n.lower() for n in result.retrieved_nodes[:5]]
    if not top5:
        return False

    targets = [
        str(sample.get("id", "")).lower(),
        str(sample.get("gold_entity", "")).lower(),
        str(sample.get("gold_alias", "")).lower(),
    ]
    chart = sample.get("chart_data")
    if chart and chart.get("figure_id"):
        targets.append(str(chart["figure_id"]).lower())

    for node in top5:
        for t in targets:
            if t and len(t) >= 2 and t in node:
                return True
    return False


def _compute_f1(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return prec * 100.0, rec * 100.0, f1 * 100.0


def run_single_config(
    config: MMLightRAGConfig,
    samples: List[Dict[str, Any]],
) -> Tuple[Dict[str, Any], MMLightRAG, List[QueryResult]]:
    """Run ingestion and full evaluation for one ablation configuration."""
    engine = MMLightRAG(config)
    ingest_stats = engine.ingest_dataset(samples)

    results: List[QueryResult] = []
    qa_correct = 0
    recall_hits = 0
    slow_path_calls = 0
    total_query_tokens = 0
    total_latency_ms = 0.0

    # Conflict detection confusion matrix (over all samples with chart or scifact conflict labels)
    tp = fp = fn = 0
    cm_tp = cm_fp = cm_fn = 0  # Strictly cross-modal text-vs-chart subset (ChartQA + Conflict)

    for sample in samples:
        res = engine.query(sample)
        results.append(res)

        if _evaluate_qa_correct(sample, res):
            qa_correct += 1
        if _evaluate_recall_at_5(sample, res):
            recall_hits += 1
        if res.route_used == "slow_path":
            slow_path_calls += 1

        total_query_tokens += res.total_tokens
        total_latency_ms += res.latency_ms

        gold_conflict = bool(sample.get("has_conflict", False))
        pred_conflict = bool(res.predicted_conflict)

        if gold_conflict and pred_conflict:
            tp += 1
        elif not gold_conflict and pred_conflict:
            fp += 1
        elif gold_conflict and not pred_conflict:
            fn += 1

        if sample.get("subset") in {"chartqa", "cross_modal_conflict"}:
            if gold_conflict and pred_conflict:
                cm_tp += 1
            elif not gold_conflict and pred_conflict:
                cm_fp += 1
            elif gold_conflict and not pred_conflict:
                cm_fn += 1

    n = max(1, len(samples))
    cumulative_tokens = ingest_stats["index_tokens"] + total_query_tokens
    slow_path_rate = slow_path_calls / n * 100.0
    avg_latency_ms = total_latency_ms / n
    qa_acc = qa_correct / n * 100.0
    recall_at_5 = recall_hits / n * 100.0
    _, _, overall_f1 = _compute_f1(tp, fp, fn)
    cm_prec, cm_rec, cm_f1 = _compute_f1(cm_tp, cm_fp, cm_fn)

    metrics = {
        "Config": config.name,
        "Cumulative_Tokens": cumulative_tokens,
        "Index_Tokens": ingest_stats["index_tokens"],
        "Query_Tokens": total_query_tokens,
        "Token_Saving_Pct": 0.0,  # Populated relative to Baseline
        "Slow_Path_Call_Rate_Pct": round(slow_path_rate, 2),
        "Avg_Latency_ms": round(avg_latency_ms, 2),
        "QA_Accuracy_Pct": round(qa_acc, 2),
        "Recall_At_5_Pct": round(recall_at_5, 2),
        "NLI_Conflict_F1_Pct": round(cm_f1, 2),
        "NLI_Overall_F1_Pct": round(overall_f1, 2),
        "NLI_Precision_Pct": round(cm_prec, 2),
        "NLI_Recall_Pct": round(cm_rec, 2),
        "Graph_Nodes": ingest_stats["nodes"],
        "Graph_Edges": ingest_stats["edges"],
        "Conflict_Edges": ingest_stats["conflict_edges"],
    }
    return metrics, engine, results


def _plot_ablation_charts(rows: List[Dict[str, Any]], out_path: Path) -> None:
    """Generate a clean 4-panel ablation comparison figure for PPT slides."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    labels = ["Baseline", "+Chart\nDistill", "+Entropy\nPrune", "MM-LightRAG\n(Full)"]
    colors = ["#64748B", "#3B82F6", "#10B981", "#EF4444"]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), dpi=150)
    fig.suptitle("MM-LightRAG Ablation Study (120 Benchmark Samples)", fontsize=14, fontweight="bold")

    panels = [
        (axes[0, 0], [r["Cumulative_Tokens"] / 1000.0 for r in rows], "Cumulative Tokens (k)", "Cumulative Token Consumption (Lower is Better)"),
        (axes[0, 1], [r["Avg_Latency_ms"] for r in rows], "Avg Latency (ms)", "Average Query Latency (Lower is Better)"),
        (axes[1, 0], [r["QA_Accuracy_Pct"] for r in rows], "Accuracy (%)", "Cross-Modal QA Accuracy (Higher is Better)"),
        (axes[1, 1], [r["NLI_Conflict_F1_Pct"] for r in rows], "F1-Score (%)", "NLI Text-Chart Conflict F1 (Higher is Better)"),
    ]

    for ax, vals, ylabel, title in panels:
        bars = ax.bar(labels, vals, color=colors, width=0.55, edgecolor="#1E293B", linewidth=0.8)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ymax = max(vals) if vals else 1.0
        ax.set_ylim(0, ymax * 1.22 + 1.0)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + ymax * 0.03,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path)
    plt.close(fig)


def run_ablation(limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Run all 4 ablation groups and write Markdown + CSV + GraphML + PNG artifacts."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if not BENCHMARK_PATH.exists():
        print("Benchmark not found; building data/eval_benchmark.json ...")
        benchmark = build_benchmark(BENCHMARK_PATH)
    else:
        with open(BENCHMARK_PATH, "r", encoding="utf-8") as f:
            benchmark = json.load(f)

    samples = benchmark["samples"]
    if limit is not None and limit > 0:
        # Balanced stratified slice across ChartQA, SciFact, and Cross-Modal Conflict
        per_bucket = max(1, limit // 3)
        c_sub = [s for s in samples if s["subset"] == "chartqa"][:per_bucket]
        s_sub = [s for s in samples if s["subset"] == "scifact"][:per_bucket]
        x_sub = [s for s in samples if s["subset"] == "cross_modal_conflict"][: max(1, limit - len(c_sub) - len(s_sub))]
        samples = c_sub + s_sub + x_sub
        print(f"Running stratified quick evaluation on {len(samples)} samples (--limit {limit})")

    configs = [
        MMLightRAGConfig.baseline(),
        MMLightRAGConfig.with_chart_distillation(),
        MMLightRAGConfig.with_entropy_pruning(),
        MMLightRAGConfig.full(),
    ]

    all_metrics: List[Dict[str, Any]] = []
    full_engine: MMLightRAG | None = None
    sample_conflict_showcase: List[str] = []
    blind_qa_compare: Dict[str, Dict[str, str]] = {}
    total_live_api_calls = 0

    for cfg in configs:
        mode_tag = "Mock/Offline" if cfg.use_mock_mode else f"Live API ({cfg.llm_model})"
        print(f"Running ablation config: {cfg.name} [{mode_tag}] ...")
        metrics, engine, results = run_single_config(cfg, samples)
        total_live_api_calls += engine.client.api_calls_succeeded
        if engine.client.api_calls_succeeded > 0:
            print(f"  -> Live API calls succeeded: {engine.client.api_calls_succeeded}")
        all_metrics.append(metrics)
        # Capture actual answers on first 2 blind cross-modal conflict queries for side-by-side comparison
        for r in results:
            if r.sample_id.startswith("conflict_") and len(blind_qa_compare.get(r.sample_id, {})) < 5:
                if len(blind_qa_compare) < 2 or r.sample_id in blind_qa_compare:
                    entry = blind_qa_compare.setdefault(r.sample_id, {"question": r.question})
                    entry[cfg.name] = r.answer.strip()
        if cfg.name == "MM-LightRAG (Full)":
            full_engine = engine
            for r in results:
                if r.predicted_conflict and r.dual_citation and "Fig.C" in r.dual_citation:
                    sample_conflict_showcase.append(r.dual_citation)
                    if len(sample_conflict_showcase) >= 2:
                        break

    # Compute Token Saving Rate (%) relative to Baseline
    baseline_tokens = max(1, all_metrics[0]["Cumulative_Tokens"])
    for m in all_metrics:
        saving = (baseline_tokens - m["Cumulative_Tokens"]) / baseline_tokens * 100.0
        m["Token_Saving_Pct"] = round(saving, 2)

    # Export CSV
    csv_path = RESULTS_DIR / "ablation_metrics.csv"
    fieldnames = list(all_metrics[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_metrics)

    # Export Full GraphML
    graphml_path = RESULTS_DIR / "mm_lightrag_full.graphml"
    if full_engine is not None:
        full_engine.export_graphml(str(graphml_path))

    # Plot summary charts
    chart_png = RESULTS_DIR / "ablation_charts.png"
    _plot_ablation_charts(all_metrics, chart_png)

    # Generate Markdown report
    run_mode_desc = (
        f"Live API Mode (`{configs[0].llm_model}`, 成功调用 {total_live_api_calls} 次)"
        if (not configs[0].use_mock_mode and total_live_api_calls > 0)
        else "Local/Mock Reproducible Mode"
    )
    md_lines = [
        "# MM-LightRAG 消融对比实验报告 (Ablation Study Report)",
        "",
        f"- **评测基准**: `{benchmark['benchmark_name']}` ({len(samples)} 条样本)",
        f"- **运行模式**: {run_mode_desc}",
        "",
        "## 一、 核心指标对比总表",
        "",
        "| 实验配置 (Configuration) | 累计 Token 消耗 | Token 节省率 (%) | 慢通道调用率 (%) | 平均响应延迟 (ms) | 跨模态 QA 准确率 (%) | 检索 Recall@5 (%) | NLI 图文冲突 F1 (%) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in all_metrics:
        md_lines.append(
            f"| **{m['Config']}** | {m['Cumulative_Tokens']:,} | {m['Token_Saving_Pct']:+.2f}% | "
            f"{m['Slow_Path_Call_Rate_Pct']:.2f}% | {m['Avg_Latency_ms']:.2f} | "
            f"{m['QA_Accuracy_Pct']:.2f}% | {m['Recall_At_5_Pct']:.2f}% | "
            f"{m['NLI_Conflict_F1_Pct']:.2f}% |"
        )

    md_lines.extend(
        [
            "",
            "## 二、 图谱结构统计",
            "",
            "| 实验配置 | 节点数 (Nodes) | 关系边数 (Edges) | 红色冲突边数 (`CONFLICT`) |",
            "| :--- | ---: | ---: | ---: |",
        ]
    )
    for m in all_metrics:
        md_lines.append(
            f"| {m['Config']} | {m['Graph_Nodes']} | {m['Graph_Edges']} | {m['Conflict_Edges']} |"
        )

    if blind_qa_compare:
        md_lines.extend(
            [
                "",
                "## 三、 不剧透常规提问（Blind QA）真实回答对比",
                "",
            ]
        )
        for sid, ans_map in blind_qa_compare.items():
            md_lines.append(f"### 样本 `{sid}`：{ans_map.get('question', '')}")
            for cfg in configs:
                ans = ans_map.get(cfg.name, "").replace("\n", " ")
                md_lines.append(f"- **{cfg.name}**：{ans}")
            md_lines.append("")

    if sample_conflict_showcase:
        md_lines.extend(
            [
                "",
                "## 四、 跨模态冲突双视角溯源样例",
                "",
            ]
        )
        for idx, cite in enumerate(sample_conflict_showcase, 1):
            md_lines.append(f"### 样例 {idx}")
            md_lines.append("```text")
            md_lines.append(cite)
            md_lines.append("```")
            md_lines.append("")

    report_path = RESULTS_DIR / "ablation_report.md"
    report_path.write_text("\n".join(md_lines), encoding="utf-8")

    print("\n" + "\n".join(md_lines[:15]))
    print(f"\nSaved report to:  {report_path}")
    print(f"Saved metrics to: {csv_path}")
    print(f"Saved GraphML to: {graphml_path}")
    print(f"Saved chart to:   {chart_png}")
    return all_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run MM-LightRAG 4-group ablation study.")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional stratified sample limit for quick live-API testing (e.g. --limit 15).",
    )
    args = parser.parse_args()
    run_ablation(limit=args.limit)
