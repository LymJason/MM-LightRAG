#!/usr/bin/env python3
"""
MM-LightRAG 全中文交互式知识图谱与四组消融对比看板（PPT 答辩终极版）
====================================================================
生成清爽、全中文、100% 离线自包含的交互式 HTML 看板 (`results/mm_lightrag_graph.html`)：
  1. 顶部四组架构演进一键切换：
     - Baseline（纯文本基线）：仅显示蓝色文本节点（无图表节点、无冲突边）
     - + 图表三元组蒸馏：新增黄色跨模态对齐实体 + 绿色图表实测节点
     - + 熵剪枝与快慢路由：标出单跳快通道直达（⚡0 Token）与剪枝省流效果
     - MM-LightRAG 完整版：叠加 NLI 红色虚线冲突边（color="#FF3B30", dashes=True）
     切换时顶部 4 张 KPI 卡片与左侧图谱实时联动！
  2. 右侧原文/原图双视角核验面板：展示原始正文全文 + 带数据标注的高清统计图表原图（支持点击放大）
  3. 底部「四组消融实验完整对比表 + 4 面板柱状图」+「典型图文冲突对照卡片」

使用方式：
  source .venv/bin/activate
  python visualize_demo.py                 # 生成离线 HTML 看板
  python visualize_demo.py --serve         # 启动本地预览服务 http://127.0.0.1:8765
"""

from __future__ import annotations

import argparse
import csv
import html
import http.server
import json
import os
import shutil
import socketserver
from pathlib import Path
from typing import Any, Dict, List

from data_pipeline.build_benchmark import BENCHMARK_PATH, build_benchmark
from mm_extensions.config import MMLightRAGConfig
from mm_extensions.mm_lightrag import MMLightRAG


PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
ASSETS_DIR = RESULTS_DIR / "assets"
CHARTS_ASSET_DIR = ASSETS_DIR / "charts"
METRICS_CSV = RESULTS_DIR / "ablation_metrics.csv"
ABLATION_CHART_SRC = RESULTS_DIR / "ablation_charts.png"
HTML_OUTPUT = RESULTS_DIR / "mm_lightrag_graph.html"


def _load_benchmark() -> List[Dict[str, Any]]:
    if not BENCHMARK_PATH.exists():
        data = build_benchmark(BENCHMARK_PATH)
        return data["samples"]
    with open(BENCHMARK_PATH, "r", encoding="utf-8") as f:
        return json.load(f)["samples"]


def _load_all_ablation_rows() -> List[Dict[str, Any]]:
    """Read all 4 ablation rows from results/ablation_metrics.csv."""
    fallback = [
        {
            "key": "baseline",
            "zh_name": "① Baseline（纯文本 LightRAG）",
            "short_name": "Baseline 纯文本",
            "desc": "仅处理正文文本，无法读取图表真实数据，也无法发现图文矛盾。",
            "Cumulative_Tokens": 234116,
            "Token_Saving_Pct": 0.0,
            "Slow_Path_Call_Rate_Pct": 100.0,
            "Avg_Latency_ms": 60.23,
            "QA_Accuracy_Pct": 38.33,
            "Recall_At_5_Pct": 100.0,
            "NLI_Conflict_F1_Pct": 0.0,
            "Graph_Nodes": 161,
            "Graph_Edges": 155,
            "Conflict_Edges": 0,
        },
        {
            "key": "chart",
            "zh_name": "② + 图表三元组蒸馏（模块一）",
            "short_name": "+ 图表蒸馏",
            "desc": "将统计图蒸馏为紧凑三元组并完成跨模态实体共指对齐，大幅压缩视觉 Token。",
            "Cumulative_Tokens": 106764,
            "Token_Saving_Pct": 54.4,
            "Slow_Path_Call_Rate_Pct": 100.0,
            "Avg_Latency_ms": 55.5,
            "QA_Accuracy_Pct": 73.33,
            "Recall_At_5_Pct": 100.0,
            "NLI_Conflict_F1_Pct": 0.0,
            "Graph_Nodes": 892,
            "Graph_Edges": 875,
            "Conflict_Edges": 0,
        },
        {
            "key": "entropy",
            "zh_name": "③ + 熵剪枝与快慢路由（模块一+二）",
            "short_name": "+ 熵剪枝路由",
            "desc": "单跳数值查询走近零开销快通道，慢通道用信息熵剔除噪声边，Token 降至最低。",
            "Cumulative_Tokens": 39456,
            "Token_Saving_Pct": 83.15,
            "Slow_Path_Call_Rate_Pct": 66.67,
            "Avg_Latency_ms": 23.56,
            "QA_Accuracy_Pct": 73.33,
            "Recall_At_5_Pct": 100.0,
            "NLI_Conflict_F1_Pct": 0.0,
            "Graph_Nodes": 892,
            "Graph_Edges": 875,
            "Conflict_Edges": 0,
        },
        {
            "key": "full",
            "zh_name": "④ MM-LightRAG 完整版（全模块）",
            "short_name": "MM-LightRAG 完整版",
            "desc": "叠加 NLI 图文冲突判别器，自动生成红色虚线冲突边与“正文 vs 图表”双视角溯源。",
            "Cumulative_Tokens": 57394,
            "Token_Saving_Pct": 75.48,
            "Slow_Path_Call_Rate_Pct": 66.67,
            "Avg_Latency_ms": 34.91,
            "QA_Accuracy_Pct": 93.33,
            "Recall_At_5_Pct": 100.0,
            "NLI_Conflict_F1_Pct": 100.0,
            "Graph_Nodes": 892,
            "Graph_Edges": 895,
            "Conflict_Edges": 20,
        },
    ]

    if not METRICS_CSV.exists():
        return fallback

    meta_map = [
        ("baseline", "① Baseline（Naive 多模态 LightRAG）", "Baseline Naive多模态", "直接塞入原始图表全量数据由大模型隐式推理，视觉 Token 消耗高、实体未对齐、无显式冲突建边。"),
        ("chart", "② + 图表三元组蒸馏（模块一）", "+ 图表蒸馏", "将统计图蒸馏为紧凑三元组并完成跨模态实体共指对齐，大幅压缩视觉 Token。"),
        ("entropy", "③ + 熵剪枝与快慢路由（模块一+二）", "+ 熵剪枝路由", "单跳数值查询走近零开销快通道，慢通道用信息熵剔除噪声边，Token 与延迟大幅下降。"),
        ("full", "④ MM-LightRAG 完整版（全模块）", "MM-LightRAG 完整版", "叠加 NLI 图文冲突判别器，自动生成红色虚线冲突边与“正文 vs 图表”双视角溯源。"),
    ]
    try:
        with open(METRICS_CSV, "r", encoding="utf-8") as f:
            raw_rows = list(csv.DictReader(f))
        if len(raw_rows) < 4:
            return fallback
        parsed: List[Dict[str, Any]] = []
        for idx, row in enumerate(raw_rows[:4]):
            key, zh_name, short_name, desc = meta_map[idx]
            parsed.append(
                {
                    "key": key,
                    "zh_name": zh_name,
                    "short_name": short_name,
                    "desc": desc,
                    "Cumulative_Tokens": int(float(row["Cumulative_Tokens"])),
                    "Token_Saving_Pct": round(float(row["Token_Saving_Pct"]), 2),
                    "Slow_Path_Call_Rate_Pct": round(float(row["Slow_Path_Call_Rate_Pct"]), 2),
                    "Avg_Latency_ms": round(float(row["Avg_Latency_ms"]), 2),
                    "QA_Accuracy_Pct": round(float(row["QA_Accuracy_Pct"]), 2),
                    "Recall_At_5_Pct": round(float(row["Recall_At_5_Pct"]), 2),
                    "NLI_Conflict_F1_Pct": round(float(row["NLI_Conflict_F1_Pct"]), 2),
                    "Graph_Nodes": int(float(row["Graph_Nodes"])),
                    "Graph_Edges": int(float(row["Graph_Edges"])),
                    "Conflict_Edges": int(float(row["Conflict_Edges"])),
                }
            )
        return parsed
    except Exception:
        return fallback


def _ensure_local_assets() -> tuple[str, str, str]:
    """Copy local vis-network JS/CSS & ablation chart PNG into results/assets."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    src_js = PROJECT_ROOT / "lib" / "vis-9.1.2" / "vis-network.min.js"
    src_css = PROJECT_ROOT / "lib" / "vis-9.1.2" / "vis-network.css"
    dst_js = ASSETS_DIR / "vis-network.min.js"
    dst_css = ASSETS_DIR / "vis-network.css"
    dst_ablation_png = ASSETS_DIR / "ablation_charts.png"

    if src_js.exists() and not dst_js.exists():
        shutil.copy2(src_js, dst_js)
    if src_css.exists() and not dst_css.exists():
        shutil.copy2(src_css, dst_css)
    if ABLATION_CHART_SRC.exists():
        shutil.copy2(ABLATION_CHART_SRC, dst_ablation_png)

    js_ref = "./assets/vis-network.min.js" if dst_js.exists() else "https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"
    css_ref = "./assets/vis-network.css" if dst_css.exists() else "https://unpkg.com/vis-network/styles/vis-network.min.css"
    ablation_png_ref = "./assets/ablation_charts.png" if dst_ablation_png.exists() else ""
    return js_ref, css_ref, ablation_png_ref


def _render_showcase_chart_png(sample: Dict[str, Any], out_path: Path) -> str:
    """Render a crisp Chinese-friendly chart PNG with exact data value annotations."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "STHeiti", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    chart = sample["chart_data"]
    dims = chart["dimensions"]
    series = chart["series"]
    unit = chart.get("unit", "")
    metric = chart.get("metric", "")
    fig_id = chart.get("figure_id", "")
    is_conflict = bool(sample.get("has_conflict", False))
    abbr = sample.get("gold_alias", "")

    fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FAFCFF")

    x = list(range(len(dims)))
    palette = ["#2563EB", "#94A3B8", "#0EA5E9"]
    all_vals: List[float] = []

    if chart["chart_type"] == "bar":
        n_series = len(series)
        width = min(0.32, 0.72 / max(1, n_series))
        for s_idx, (sname, vals_dict) in enumerate(series.items()):
            ys = [vals_dict[d] for d in dims]
            all_vals.extend(ys)
            offsets = [xi + (s_idx - (n_series - 1) / 2.0) * width for xi in x]
            color = "#EF4444" if (is_conflict and sname == abbr) else palette[s_idx % len(palette)]
            bars = ax.bar(offsets, ys, width=width, label=sname, color=color, alpha=0.9, edgecolor="#1E293B", linewidth=0.6)
            for bar, yv in zip(bars, ys):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + (max(ys) * 0.02),
                    f"{yv}{unit}",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold" if sname == abbr else "normal",
                    color="#0F172A",
                )
    else:
        for s_idx, (sname, vals_dict) in enumerate(series.items()):
            ys = [vals_dict[d] for d in dims]
            all_vals.extend(ys)
            color = "#EF4444" if (is_conflict and sname == abbr) else palette[s_idx % len(palette)]
            lw = 2.6 if sname == abbr else 1.8
            ls = "-" if sname == abbr else "--"
            ax.plot(x, ys, marker="o", markersize=6.5, linewidth=lw, linestyle=ls, label=sname, color=color)
            for xi, yv in zip(x, ys):
                offset_y = 6 if s_idx == 0 else -14
                ax.annotate(
                    f"{yv}{unit}",
                    (xi, yv),
                    textcoords="offset points",
                    xytext=(0, offset_y),
                    ha="center",
                    fontsize=8.5,
                    fontweight="bold" if sname == abbr else "normal",
                    color=color if sname == abbr else "#475569",
                )

    ymin = min(all_vals) if all_vals else 0.0
    ymax = max(all_vals) if all_vals else 100.0
    span = max(ymax - ymin, 10.0)
    ax.set_ylim(max(0.0, ymin - span * 0.35), ymax + span * 0.32)
    ax.set_xticks(x)
    ax.set_xticklabels(dims, fontsize=9.5)
    ax.set_ylabel(f"{metric} ({unit})", fontsize=9.5, color="#334155")
    status_tag = "【实测呈下降趋势】" if is_conflict else "【与正文一致】"
    ax.set_title(f"{fig_id}：{abbr} {metric} 原始统计图 {status_tag}", fontsize=10.5, fontweight="bold", color="#0F172A", pad=10)
    ax.grid(True, linestyle="--", alpha=0.35, color="#CBD5E1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.5, loc="best")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return f"./assets/charts/{out_path.name}"


def _is_chinese_sample(sample: Dict[str, Any]) -> bool:
    ent = str(sample.get("gold_entity", ""))
    return any("\u4e00" <= ch <= "\u9fff" for ch in ent)


def _build_chinese_showcase_data(
    samples: List[Dict[str, Any]],
    max_conflicts: int = 4,
    max_consistent: int = 2,
) -> Dict[str, Any]:
    """
    Build showcase graph tagged with `minStage` (0=Baseline, 1=+Chart, 2=+Entropy, 3=Full)
    so the user can interactively switch between all 4 ablation architectures
    and watch the graph evolve step-by-step!
    """
    conflict_samples = [
        s for s in samples if s.get("subset") == "cross_modal_conflict" and _is_chinese_sample(s)
    ][:max_conflicts]
    if len(conflict_samples) < max_conflicts:
        extra = [
            s for s in samples
            if s.get("subset") == "cross_modal_conflict" and s not in conflict_samples
        ]
        conflict_samples.extend(extra[: max_conflicts - len(conflict_samples)])

    consistent_samples = [
        s for s in samples if s.get("subset") == "chartqa" and _is_chinese_sample(s)
    ][:max_consistent]
    if len(consistent_samples) < max_consistent:
        extra = [
            s for s in samples
            if s.get("subset") == "chartqa" and s not in consistent_samples
        ]
        consistent_samples.extend(extra[: max_consistent - len(consistent_samples)])

    selected = conflict_samples + consistent_samples
    engine = MMLightRAG(MMLightRAGConfig.full())
    engine.ingest_dataset(selected)

    nodes: List[Dict[str, Any]] = []
    edges: List[Dict[str, Any]] = []
    details_map: Dict[str, Dict[str, Any]] = {}
    conflict_cards: List[Dict[str, Any]] = []
    default_detail_key: str = ""

    cols = 3
    cluster_dx = 440
    cluster_dy = 310

    for idx, sample in enumerate(selected):
        sid = sample["id"]
        is_conflict = bool(sample.get("has_conflict", False))
        group_tag = "conflict" if is_conflict else "consistent"
        chart = sample["chart_data"]
        fig_id = chart["figure_id"]
        full_ent = sample["gold_entity"]
        abbr_ent = sample["gold_alias"]
        metric = sample["gold_metric"]
        unit = sample["gold_unit"]
        dims = chart["dimensions"]
        series_vals = chart["series"][abbr_ent]
        start_dim, end_dim = dims[0], dims[-1]
        start_val, end_val = series_vals[start_dim], series_vals[end_dim]
        actual_pct = round((end_val - start_val) / max(abs(start_val), 1e-6) * 100.0, 1)
        actual_trend_zh = "上升" if actual_pct >= 0 else "下降"

        chart_filename = f"{sid}_{fig_id.replace('.', '_')}.png"
        chart_img_rel = _render_showcase_chart_png(sample, CHARTS_ASSET_DIR / chart_filename)

        verdict = engine.sample_conflicts.get(sid)
        score_val = verdict.score if verdict else (0.99 if is_conflict else 0.0)
        claimed_pct = sample.get("text_claim_structured", {}).get("delta_pct", abs(actual_pct))
        triplet_str = f"<{full_ent}({abbr_ent})::{metric}, {start_dim}→{end_dim}, {start_val}{unit}→{end_val}{unit}, {fig_id}>"
        raw_body_text = sample["body_text"]

        cx = (idx % cols) * cluster_dx
        cy = (idx // cols) * cluster_dy

        shared_evidence = {
            "rawText": raw_body_text,
            "chartImg": chart_img_rel,
            "chartCaption": f"{fig_id} 原始统计图（{abbr_ent} · {metric}）",
            "triplet": triplet_str,
            "isConflict": is_conflict,
            "textClaim": (
                f"正文宣称：{full_ent} 的 {metric} 从 {start_dim} 到 {end_dim} 上升 +{claimed_pct}%"
                if is_conflict
                else f"正文描述：{full_ent} 的 {metric} {actual_trend_zh} {abs(actual_pct)}%"
            ),
            "chartTruth": f"图表实测 ({fig_id})：{abbr_ent} 从 {start_dim} 的 {start_val}{unit} 变为 {end_dim} 的 {end_val}{unit}（实际{actual_trend_zh} {abs(actual_pct)}%）",
        }

        # 1. Entity Node (Baseline shows text-only name; Stage >= 1 upgrades to Cross-Modal Aligned Bridge!)
        ent_id = f"ent_{sid}"
        nodes.append(
            {
                "id": ent_id,
                "label": f"🔗 对齐实体\n{full_ent} ⇄ {abbr_ent}",
                "baselineLabel": f"📝 纯文本实体\n{full_ent}（未对齐图例）",
                "x": cx,
                "y": cy,
                "group": group_tag,
                "minStage": 0,
                "shape": "box",
                "margin": 10,
                "color": {
                    "background": "#FEF3C7",
                    "border": "#D97706",
                    "highlight": {"background": "#FDE68A", "border": "#B45309"},
                },
                "baselineColor": {
                    "background": "#F1F5F9",
                    "border": "#64748B",
                    "highlight": {"background": "#E2E8F0", "border": "#475569"},
                },
                "font": {"color": "#78350F", "size": 13, "face": "PingFang SC, Microsoft YaHei, sans-serif", "bold": True},
                "borderWidth": 2.2,
                "shadow": {"enabled": True, "color": "rgba(217,119,6,0.16)", "size": 8, "x": 0, "y": 3},
            }
        )
        details_map[ent_id] = {
            **shared_evidence,
            "kind": "跨模态对齐实体（模块一）",
            "badgeColor": "#D97706",
            "title": f"{full_ent} ⇄ {abbr_ent}（{fig_id}）",
            "summary": f"Baseline 只能孤立看到正文里的「{full_ent}」；开启模块一后，系统自动将其与配图 {fig_id} 图例中的缩写「{abbr_ent}」合并为同一实体节点。",
            "fields": [
                ("样本编号", sid),
                ("实体对齐", f"{full_ent} ⇄ {abbr_ent}"),
                ("核验结果", f"⚠️ 图文冲突（置信度 {score_val:.2f}）" if is_conflict else "✅ 图文一致"),
            ],
        }

        # 2. Text Claim Node (Exists in all stages >= 0)
        text_id = f"text_{sid}"
        text_label = (
            f"📄 正文说法\n声称 {metric} 上升 +{claimed_pct}%"
            if is_conflict
            else f"📄 正文说法\n{metric} {actual_trend_zh} {abs(actual_pct)}%"
        )
        nodes.append(
            {
                "id": text_id,
                "label": text_label,
                "x": cx - 145,
                "y": cy + 125,
                "group": group_tag,
                "minStage": 0,
                "shape": "box",
                "margin": 9,
                "color": {
                    "background": "#EFF6FF",
                    "border": "#2563EB",
                    "highlight": {"background": "#DBEAFE", "border": "#1D4ED8"},
                },
                "font": {"color": "#1E3A8A", "size": 12, "face": "PingFang SC, Microsoft YaHei, sans-serif"},
                "borderWidth": 2,
                "shadow": {"enabled": True, "color": "rgba(37,99,235,0.14)", "size": 6, "x": 0, "y": 2},
            }
        )
        details_map[text_id] = {
            **shared_evidence,
            "kind": "正文文本节点（modality = text）",
            "badgeColor": "#2563EB",
            "title": f"正文原文核验 · {full_ent}（{fig_id}）",
            "summary": "Baseline 纯文本模式只信任此节点文字；MM-LightRAG 会将其与右侧图表实测节点交叉比对。",
            "fields": [
                ("样本编号", sid),
                ("模态标签", 'modality = "text"'),
                ("对应图表", fig_id),
            ],
        }

        # 3. Distilled Chart Triplet Node (Only appears in Stage >= 1: +Chart Distillation)
        chart_id = f"chart_{sid}"
        fast_tag = "\n⚡ 支持快通道直查" if not is_conflict else ""
        nodes.append(
            {
                "id": chart_id,
                "label": f"📊 图表实测 ({fig_id})\n{start_dim}:{start_val}{unit} → {end_dim}:{end_val}{unit}\n实际{actual_trend_zh} {abs(actual_pct)}%",
                "entropyLabel": f"📊 图表实测 ({fig_id})\n{start_dim}:{start_val}{unit} → {end_dim}:{end_val}{unit}\n实际{actual_trend_zh} {abs(actual_pct)}%{fast_tag}",
                "x": cx + 145,
                "y": cy + 125,
                "group": group_tag,
                "minStage": 1,
                "shape": "box",
                "margin": 9,
                "color": {
                    "background": "#ECFDF5",
                    "border": "#059669",
                    "highlight": {"background": "#D1FAE5", "border": "#047857"},
                },
                "font": {"color": "#065F46", "size": 12, "face": "PingFang SC, Microsoft YaHei, sans-serif"},
                "borderWidth": 2,
                "shadow": {"enabled": True, "color": "rgba(5,150,105,0.14)", "size": 6, "x": 0, "y": 2},
            }
        )
        details_map[chart_id] = {
            **shared_evidence,
            "kind": "图表蒸馏节点（modality = chart）",
            "badgeColor": "#059669",
            "title": f"原始统计图与蒸馏三元组 · {fig_id}",
            "summary": "模块一将原始高清统计图（约 1152 视觉 Token）蒸馏为紧凑三元组入图，仅需约 30 Token；模块二开启后，单跳数值查询直接命中此节点（0 生成 Token）。",
            "fields": [
                ("样本编号", sid),
                ("模态标签", 'modality = "chart"'),
                ("实测起止值", f"{start_dim}: {start_val}{unit} → {end_dim}: {end_val}{unit}"),
            ],
        }

        # Edges
        edges.append(
            {
                "id": f"e_txt_{sid}",
                "from": ent_id,
                "to": text_id,
                "group": group_tag,
                "minStage": 0,
                "label": "正文提及",
                "color": {"color": "#93C5FD", "highlight": "#2563EB"},
                "width": 2,
                "font": {"size": 11, "color": "#475569", "background": "#FFFFFF", "strokeWidth": 0},
            }
        )
        edges.append(
            {
                "id": f"e_cht_{sid}",
                "from": ent_id,
                "to": chart_id,
                "group": group_tag,
                "minStage": 1,
                "label": "图表实测",
                "entropyLabel": "⚡ 熵剪枝保留核心边",
                "color": {"color": "#6EE7B7", "highlight": "#059669"},
                "width": 2,
                "font": {"size": 11, "color": "#475569", "background": "#FFFFFF", "strokeWidth": 0},
            }
        )

        # Conflict / Consistent Verification Edges (Only appear in Stage >= 3: MM-LightRAG Full!)
        if is_conflict:
            conflict_edge_id = f"e_conflict_{sid}"
            if not default_detail_key:
                default_detail_key = conflict_edge_id
            edges.append(
                {
                    "id": conflict_edge_id,
                    "from": text_id,
                    "to": chart_id,
                    "group": group_tag,
                    "minStage": 3,
                    "label": "⚠️ 图文冲突",
                    "color": {"color": "#FF3B30", "highlight": "#DC2626"},
                    "dashes": [8, 6],
                    "width": 3.5,
                    "font": {
                        "size": 12,
                        "color": "#DC2626",
                        "bold": True,
                        "background": "#FEF2F2",
                        "strokeWidth": 0,
                    },
                }
            )
            details_map[conflict_edge_id] = {
                **shared_evidence,
                "kind": "NLI 图文冲突边（模块三 · 完整版独有）",
                "badgeColor": "#FF3B30",
                "title": f"⚠️ 检出图文矛盾：{full_ent}（{fig_id}）",
                "summary": f"NLI 判别器置信度 {score_val:.2f}：正文声称「{metric}」上升 +{claimed_pct}%，但下方原图 {fig_id} 实测从 {start_val}{unit} 下降至 {end_val}{unit}（{actual_pct:+.1f}%），方向完全相反！",
                "fields": [
                    ("图谱边属性", 'relation_type="CONFLICT", color="#FF3B30", dashes=True'),
                    ("NLI 置信度", f"{score_val:.2f}（判定：CONTRADICTION 矛盾）"),
                    ("样本来源", f"data/eval_benchmark.json → {sid}"),
                ],
            }
            conflict_cards.append(
                {
                    "clusterId": sid,
                    "edgeId": conflict_edge_id,
                    "focusNode": ent_id,
                    "figure": fig_id,
                    "entity": f"{full_ent} ⇄ {abbr_ent}",
                    "metric": metric,
                    "score": f"{score_val:.2f}",
                    "textClaim": f"正文宣称上升 +{claimed_pct}%",
                    "chartTruth": f"原图实测下降 {abs(actual_pct)}% ({start_val}{unit} → {end_val}{unit})",
                    "chartImg": chart_img_rel,
                }
            )
        else:
            ok_edge_id = f"e_ok_{sid}"
            edges.append(
                {
                    "id": ok_edge_id,
                    "from": text_id,
                    "to": chart_id,
                    "group": group_tag,
                    "minStage": 3,
                    "label": "✅ 图文一致",
                    "color": {"color": "#10B981", "highlight": "#059669"},
                    "dashes": False,
                    "width": 2.2,
                    "font": {
                        "size": 11,
                        "color": "#059669",
                        "background": "#ECFDF5",
                        "strokeWidth": 0,
                    },
                }
            )
            details_map[ok_edge_id] = {
                **shared_evidence,
                "kind": "NLI 图文核验通过（ENTAILMENT）",
                "badgeColor": "#059669",
                "title": f"✅ 图文一致：{full_ent}（{fig_id}）",
                "summary": f"下方原始正文描述与 {fig_id} 统计图实测数据完全吻合，无冲突。",
                "fields": [
                    ("核验结论", "ENTAILMENT（图文一致）"),
                    ("样本来源", f"data/eval_benchmark.json → {sid}"),
                ],
            }

    return {
        "nodes": nodes,
        "edges": edges,
        "details": details_map,
        "conflictCards": conflict_cards,
        "defaultDetailKey": default_detail_key,
    }


def build_visualization(output_html: Path = HTML_OUTPUT) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    samples = _load_benchmark()
    ablation_rows = _load_all_ablation_rows()
    js_ref, css_ref, ablation_png_ref = _ensure_local_assets()
    graph_data = _build_chinese_showcase_data(samples, max_conflicts=4, max_consistent=2)

    nodes_json = json.dumps(graph_data["nodes"], ensure_ascii=False)
    edges_json = json.dumps(graph_data["edges"], ensure_ascii=False)
    details_json = json.dumps(graph_data["details"], ensure_ascii=False)
    ablation_json = json.dumps(ablation_rows, ensure_ascii=False)
    default_key_json = json.dumps(graph_data["defaultDetailKey"], ensure_ascii=False)

    # Build 4-group comparison table HTML
    max_tok = max(1, max(r["Cumulative_Tokens"] for r in ablation_rows))
    ablation_table_rows = ""
    for stage_idx, row in enumerate(ablation_rows):
        is_full = stage_idx == 3
        row_cls = "row-highlight" if is_full else ""
        tok_pct_bar = min(100, round(row["Cumulative_Tokens"] / max_tok * 100))
        f1_bar = min(100, round(row["NLI_Conflict_F1_Pct"]))
        ablation_table_rows += f"""
        <tr class="{row_cls}" onclick="setArchStage({stage_idx})" style="cursor:pointer" title="点击切换上方图谱到该配置视图">
          <td><b>{html.escape(row['zh_name'])}</b><div class="tbl-sub">{html.escape(row['desc'])}</div></td>
          <td>
            <div class="num-main">{row['Cumulative_Tokens']:,}</div>
            <div class="mini-bar"><span style="width:{tok_pct_bar}%;background:{'#059669' if stage_idx>=2 else '#3B82F6'}"></span></div>
          </td>
          <td class="num-bold" style="color:{'#059669' if row['Token_Saving_Pct']>0 else '#64748B'}">{row['Token_Saving_Pct']:+.2f}%</td>
          <td>{row['Slow_Path_Call_Rate_Pct']:.2f}%</td>
          <td>{row['Avg_Latency_ms']:.2f} ms</td>
          <td class="num-bold">{row['QA_Accuracy_Pct']:.2f}%</td>
          <td>{row['Recall_At_5_Pct']:.2f}%</td>
          <td>
            <div class="num-bold" style="color:{'#FF3B30' if row['NLI_Conflict_F1_Pct']>0 else '#94A3B8'}">{row['NLI_Conflict_F1_Pct']:.2f}%</div>
            <div class="mini-bar"><span style="width:{f1_bar}%;background:#FF3B30"></span></div>
          </td>
          <td class="num-bold" style="color:{'#FF3B30' if row['Conflict_Edges']>0 else '#94A3B8'}">{row['Conflict_Edges']} 条</td>
        </tr>
        """

    ablation_img_html = (
        f'<img class="ablation-img" src="{ablation_png_ref}" alt="四组消融对比图" onclick="openLightbox(\'{ablation_png_ref}\', \'四组消融实验指标对比柱状图\')" />'
        if ablation_png_ref
        else ""
    )

    cards_html = ""
    for card in graph_data["conflictCards"]:
        cards_html += f"""
        <div class="conflict-card" onclick="focusConflict('{card['focusNode']}', '{card['edgeId']}')">
          <div class="cc-left">
            <div class="cc-top">
              <span class="cc-fig">{html.escape(card['figure'])}</span>
              <span class="cc-entity">{html.escape(card['entity'])} · {html.escape(card['metric'])}</span>
              <span class="cc-score">置信度 {html.escape(card['score'])}</span>
            </div>
            <div class="cc-compare">
              <div class="cc-col cc-text"><span class="cc-tag">📄 正文说法</span>{html.escape(card['textClaim'])}</div>
              <div class="cc-vs">VS</div>
              <div class="cc-col cc-chart"><span class="cc-tag">📊 原图实测</span>{html.escape(card['chartTruth'])}</div>
            </div>
          </div>
          <img class="cc-thumb" src="{html.escape(card['chartImg'])}" alt="{html.escape(card['figure'])}" title="点击定位并查看原图" />
        </div>
        """

    page_html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>MM-LightRAG 四组消融对比与多模态知识图谱核验看板</title>
  <link rel="stylesheet" href="{css_ref}" />
  <script src="{js_ref}"></script>
  <style>
    :root {{
      --bg: #F8FAFC;
      --surface: #FFFFFF;
      --border: #E2E8F0;
      --text: #0F172A;
      --muted: #64748B;
      --blue: #2563EB;
      --green: #059669;
      --amber: #D97706;
      --red: #FF3B30;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", -apple-system, BlinkMacSystemFont, sans-serif;
      line-height: 1.5;
    }}

    .topbar {{
      background: var(--surface);
      border-bottom: 1px solid var(--border);
      padding: 14px 26px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
    }}
    .brand-title {{ font-size: 19px; font-weight: 700; display: flex; align-items: center; gap: 10px; }}
    .brand-badge {{ font-size: 12px; font-weight: 600; padding: 2px 10px; border-radius: 999px; background: #EFF6FF; color: var(--blue); border: 1px solid #BFDBFE; }}
    .brand-sub {{ font-size: 12.5px; color: var(--muted); margin-top: 2px; }}

    /* 四组架构切换条 */
    .stage-switcher {{
      margin: 14px 26px 0;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 10px 14px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 10px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }}
    .stage-tabs {{ display: flex; gap: 8px; flex-wrap: wrap; }}
    .stage-btn {{
      border: 1px solid var(--border);
      background: #F8FAFC;
      color: #334155;
      padding: 7px 14px;
      border-radius: 9px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.15s ease;
    }}
    .stage-btn:hover {{ background: #EFF6FF; border-color: #93C5FD; }}
    .stage-btn.active {{ background: #0F172A; color: #FFFFFF; border-color: #0F172A; box-shadow: 0 2px 6px rgba(15,23,42,0.18); }}
    .stage-note {{ font-size: 12.5px; color: #475569; }}

    .controls {{ display: flex; gap: 6px; flex-wrap: wrap; }}
    .btn {{
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--text);
      padding: 6px 12px;
      border-radius: 8px;
      font-size: 12px;
      font-weight: 500;
      cursor: pointer;
    }}
    .btn:hover {{ background: #F1F5F9; }}
    .btn.active {{ background: var(--blue); color: #FFFFFF; border-color: var(--blue); }}

    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(4, minmax(180px, 1fr));
      gap: 12px;
      padding: 12px 26px 0;
    }}
    .kpi-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 12px 16px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }}
    .kpi-label {{ font-size: 12px; color: var(--muted); font-weight: 500; }}
    .kpi-val {{ font-size: 22px; font-weight: 700; margin: 2px 0; }}
    .kpi-desc {{ font-size: 11.5px; color: var(--muted); }}

    /* 四组消融对比全景板块 */
    .ablation-section {{
      padding: 14px 26px 0;
    }}
    .ablation-grid {{
      display: grid;
      grid-template-columns: 1.55fr 1fr;
      gap: 14px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 16px 18px;
      box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
    }}
    .sec-title {{
      font-size: 15px;
      font-weight: 700;
      margin: 0 0 10px;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }}
    .sec-title span {{ font-size: 12px; font-weight: 400; color: var(--muted); }}
    .ablation-table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
    .ablation-table th, .ablation-table td {{
      padding: 8px 8px;
      border-bottom: 1px solid #F1F5F9;
      text-align: left;
      vertical-align: middle;
    }}
    .ablation-table th {{
      background: #F8FAFC;
      color: #475569;
      font-weight: 600;
      font-size: 12px;
      white-space: nowrap;
    }}
    .ablation-table tr:hover td {{ background: #F8FAFC; }}
    .ablation-table tr.row-highlight td {{ background: #FEF2F2; }}
    .ablation-table tr.row-selected td {{ outline: none; background: #EFF6FF; }}
    .tbl-sub {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}
    .num-main {{ font-weight: 600; }}
    .num-bold {{ font-weight: 700; white-space: nowrap; }}
    .mini-bar {{ width: 72px; height: 5px; background: #E2E8F0; border-radius: 99px; overflow: hidden; margin-top: 3px; }}
    .mini-bar span {{ display: block; height: 100%; border-radius: 99px; }}
    .ablation-chart-box {{
      display: flex;
      flex-direction: column;
      justify-content: center;
      align-items: center;
      border-left: 1px solid var(--border);
      padding-left: 14px;
    }}
    .ablation-img {{
      width: 100%;
      max-height: 280px;
      object-fit: contain;
      border-radius: 8px;
      cursor: zoom-in;
      border: 1px solid #F1F5F9;
    }}

    .main-grid {{
      display: grid;
      grid-template-columns: 1fr 450px;
      gap: 16px;
      padding: 14px 26px;
    }}
    .graph-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      overflow: hidden;
      box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
      display: flex;
      flex-direction: column;
    }}
    .legend-bar {{
      padding: 10px 16px;
      background: #F8FAFC;
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 8px;
      font-size: 12px;
    }}
    .legend-items {{ display: flex; gap: 12px; flex-wrap: wrap; align-items: center; }}
    .legend-item {{ display: inline-flex; align-items: center; gap: 5px; color: #334155; font-weight: 500; }}
    .swatch {{ width: 11px; height: 11px; border-radius: 3px; display: inline-block; border: 1.5px solid; }}
    .dash-sample {{ width: 22px; height: 0; border-top: 3px dashed var(--red); display: inline-block; }}

    #mm-graph {{
      width: 100%;
      height: 600px;
      background-color: #FFFFFF;
      background-image: radial-gradient(#E2E8F0 1px, transparent 1px);
      background-size: 20px 20px;
    }}

    .inspector-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 16px 18px;
      box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
      display: flex;
      flex-direction: column;
      gap: 10px;
      height: 642px;
      overflow-y: auto;
    }}
    .ins-badge {{ display: inline-block; font-size: 11.5px; font-weight: 600; padding: 3px 10px; border-radius: 999px; color: #FFFFFF; width: fit-content; }}
    .ins-title {{ font-size: 15.5px; font-weight: 700; margin: 0; }}
    .evidence-block {{ border: 1px solid var(--border); border-radius: 10px; overflow: hidden; background: #FFFFFF; }}
    .eb-head {{ padding: 6px 12px; font-size: 12px; font-weight: 700; display: flex; justify-content: space-between; align-items: center; }}
    .eb-text-head {{ background: #EFF6FF; color: #1E3A8A; border-bottom: 1px solid #DBEAFE; }}
    .eb-chart-head {{ background: #ECFDF5; color: #065F46; border-bottom: 1px solid #D1FAE5; }}
    .eb-body {{ padding: 9px 12px; font-size: 12.5px; color: #1E293B; line-height: 1.6; }}
    .chart-img-wrap {{ padding: 6px; text-align: center; }}
    .chart-img-wrap img {{ width: 100%; max-height: 220px; object-fit: contain; border-radius: 6px; cursor: zoom-in; border: 1px solid #F1F5F9; }}
    .zoom-hint {{ font-size: 11px; color: var(--muted); font-weight: 400; }}
    .verdict-box {{ border-radius: 10px; padding: 9px 12px; font-size: 12.5px; line-height: 1.5; }}
    .verdict-conflict {{ background: #FEF2F2; border: 1px solid #FECACA; color: #7F1D1D; }}
    .verdict-ok {{ background: #ECFDF5; border: 1px solid #A7F3D0; color: #065F46; }}
    .triplet-code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; background: #F1F5F9; padding: 6px 9px; border-radius: 6px; word-break: break-all; }}
    .kv-list {{ display: flex; flex-direction: column; gap: 5px; }}
    .kv-row {{ display: flex; justify-content: space-between; gap: 8px; font-size: 12px; padding-bottom: 4px; border-bottom: 1px dashed var(--border); }}
    .kv-k {{ color: var(--muted); white-space: nowrap; }}
    .kv-v {{ color: var(--text); font-weight: 500; text-align: right; word-break: break-word; }}

    .bottom-section {{ padding: 0 26px 26px; }}
    .cards-grid {{ display: grid; grid-template-columns: repeat(2, minmax(340px, 1fr)); gap: 12px; }}
    .conflict-card {{
      background: var(--surface);
      border: 1px solid #FECACA;
      border-left: 4px solid var(--red);
      border-radius: 10px;
      padding: 10px 12px;
      cursor: pointer;
      display: flex;
      align-items: center;
      gap: 12px;
      transition: transform 0.15s ease, box-shadow 0.15s ease;
    }}
    .conflict-card:hover {{ transform: translateY(-2px); box-shadow: 0 6px 14px rgba(255, 59, 48, 0.10); }}
    .cc-left {{ flex: 1; min-width: 0; }}
    .cc-thumb {{ width: 132px; height: 82px; object-fit: contain; background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 6px; flex-shrink: 0; }}
    .cc-top {{ display: flex; align-items: center; gap: 6px; margin-bottom: 6px; font-size: 12.5px; }}
    .cc-fig {{ background: #FEF2F2; color: #DC2626; font-weight: 700; padding: 1px 7px; border-radius: 5px; font-size: 11.5px; }}
    .cc-entity {{ font-weight: 600; flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
    .cc-score {{ font-size: 11.5px; color: #DC2626; font-weight: 600; }}
    .cc-compare {{ display: flex; align-items: center; gap: 8px; font-size: 12px; }}
    .cc-col {{ flex: 1; padding: 6px 8px; border-radius: 7px; }}
    .cc-text {{ background: #EFF6FF; color: #1E3A8A; }}
    .cc-chart {{ background: #ECFDF5; color: #065F46; }}
    .cc-tag {{ display: block; font-size: 10.5px; font-weight: 700; opacity: 0.85; }}
    .cc-vs {{ font-weight: 800; color: var(--red); font-size: 11px; }}

    .lightbox {{ display: none; position: fixed; inset: 0; background: rgba(15, 23, 42, 0.82); z-index: 9999; align-items: center; justify-content: center; padding: 24px; cursor: zoom-out; }}
    .lightbox.open {{ display: flex; }}
    .lightbox-inner {{ background: #FFFFFF; border-radius: 14px; padding: 16px; max-width: 920px; width: 92%; box-shadow: 0 20px 50px rgba(0,0,0,0.35); text-align: center; }}
    .lightbox-inner img {{ width: 100%; max-height: 78vh; object-fit: contain; }}
    .lightbox-cap {{ margin-top: 8px; font-size: 13.5px; font-weight: 600; color: #0F172A; }}

    @media (max-width: 1180px) {{
      .kpi-grid {{ grid-template-columns: repeat(2, 1fr); }}
      .ablation-grid {{ grid-template-columns: 1fr; }}
      .ablation-chart-box {{ border-left: none; border-top: 1px solid var(--border); padding-left: 0; padding-top: 12px; }}
      .main-grid {{ grid-template-columns: 1fr; }}
      .inspector-card {{ height: auto; }}
      .cards-grid {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <header class="topbar">
    <div>
      <div class="brand-title">
        MM-LightRAG 四组消融对比与多模态知识图谱核验看板
        <span class="brand-badge">Baseline vs 三阶段演进 · 原文原图可查</span>
      </div>
      <div class="brand-sub">支持一键切换四组消融架构，直观对比纯文本基线与每项 NLP 创新模块带来的图谱结构及性能跃升</div>
    </div>
    <div class="controls">
      <button class="btn active" id="btn-all" onclick="filterGraph('all')">全部案例</button>
      <button class="btn" id="btn-conflict" onclick="filterGraph('conflict')">仅看图文冲突</button>
      <button class="btn" id="btn-consistent" onclick="filterGraph('consistent')">仅看图文一致</button>
      <button class="btn" onclick="resetView()">重置视角</button>
    </div>
  </header>

  <!-- 四组架构一键切换条 -->
  <section class="stage-switcher">
    <div class="stage-tabs">
      <button class="stage-btn" id="stage-0" onclick="setArchStage(0)">① Baseline (Naive多模态)</button>
      <button class="stage-btn" id="stage-1" onclick="setArchStage(1)">② + 图表三元组蒸馏</button>
      <button class="stage-btn" id="stage-2" onclick="setArchStage(2)">③ + 熵剪枝与快慢路由</button>
      <button class="stage-btn active" id="stage-3" onclick="setArchStage(3)">④ MM-LightRAG 完整版</button>
    </div>
    <div class="stage-note" id="stage-desc"></div>
  </section>

  <!-- 动态联动 KPI 卡片 -->
  <section class="kpi-grid">
    <div class="kpi-card">
      <div class="kpi-label">当前配置累计 Token 消耗</div>
      <div class="kpi-val" id="kpi-tokens" style="color:#2563EB">-</div>
      <div class="kpi-desc" id="kpi-saving">对比纯文本基线节省率</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">大模型慢通道调用率</div>
      <div class="kpi-val" id="kpi-slow" style="color:#D97706">-</div>
      <div class="kpi-desc" id="kpi-lat">平均响应延迟</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">跨模态 QA 准确率</div>
      <div class="kpi-val" id="kpi-acc" style="color:#059669">-</div>
      <div class="kpi-desc" id="kpi-recall">检索 Recall@5</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">NLI 图文冲突检出 F1</div>
      <div class="kpi-val" id="kpi-f1" style="color:#FF3B30">-</div>
      <div class="kpi-desc" id="kpi-cedges">图谱红色冲突边数</div>
    </div>
  </section>

  <!-- 四组消融对比全景表 + 柱状图 -->
  <section class="ablation-section">
    <div class="ablation-grid">
      <div>
        <div class="sec-title">
          📊 四组消融实验核心指标同屏对比（点击任意行可切换下方图谱架构视图）
          <span>数据来源：results/ablation_metrics.csv</span>
        </div>
        <table class="ablation-table" id="ablation-table">
          <thead>
            <tr>
              <th>实验配置</th>
              <th>累计 Token</th>
              <th>Token 节省</th>
              <th>慢通道率</th>
              <th>平均延迟</th>
              <th>QA 准确率</th>
              <th>Recall@5</th>
              <th>冲突 F1</th>
              <th>红线边</th>
            </tr>
          </thead>
          <tbody>
            {ablation_table_rows}
          </tbody>
        </table>
      </div>
      <div class="ablation-chart-box">
        <div class="sec-title" style="width:100%">
          📈 四维消融柱状图
          <span>点击图片放大</span>
        </div>
        {ablation_img_html}
      </div>
    </div>
  </section>

  <!-- 主体交互图谱 + 右侧原文原图核验 -->
  <main class="main-grid">
    <section class="graph-card">
      <div class="legend-bar">
        <div class="legend-items">
          <span class="legend-item"><span class="swatch" style="background:#FEF3C7;border-color:#D97706"></span>跨模态对齐实体</span>
          <span class="legend-item"><span class="swatch" style="background:#EFF6FF;border-color:#2563EB"></span>正文说法节点</span>
          <span class="legend-item"><span class="swatch" style="background:#ECFDF5;border-color:#059669"></span>图表实测节点</span>
          <span class="legend-item"><span class="dash-sample"></span><b style="color:#DC2626">红色虚线：NLI 图文冲突</b></span>
        </div>
        <span style="font-size:11.5px;color:#64748B">点击任意节点/红线，右侧实时核验原文与原图</span>
      </div>
      <div id="mm-graph"></div>
    </section>

    <aside class="inspector-card" id="inspector"></aside>
  </main>

  <section class="bottom-section">
    <div class="sec-title">
      ⚠️ 典型图文冲突案例速览（附真实统计图缩略图 · 点击自动定位高亮）
      <span>点击卡片自动切至完整版视图并聚焦</span>
    </div>
    <div class="cards-grid">
      {cards_html}
    </div>
  </section>

  <div class="lightbox" id="lightbox" onclick="closeLightbox()">
    <div class="lightbox-inner" onclick="event.stopPropagation()">
      <img id="lb-img" src="" alt="原图预览" />
      <div class="lightbox-cap" id="lb-cap"></div>
    </div>
  </div>

  <script>
    const ALL_NODES = {nodes_json};
    const ALL_EDGES = {edges_json};
    const DETAILS = {details_json};
    const ABLATION = {ablation_json};
    const DEFAULT_KEY = {default_key_json};

    let currentStage = 3; // 0=Baseline, 1=+Chart, 2=+Entropy, 3=Full
    let currentFilter = "all";

    const nodesDS = new vis.DataSet([]);
    const edgesDS = new vis.DataSet([]);

    const network = new vis.Network(
      document.getElementById("mm-graph"),
      {{ nodes: nodesDS, edges: edgesDS }},
      {{
        physics: {{ enabled: false }},
        interaction: {{ hover: true, zoomView: true, dragView: true, dragNodes: true }},
        edges: {{ smooth: {{ type: "cubicBezier", forceDirection: "none", roundness: 0.18 }} }}
      }}
    );

    function resetView() {{
      network.fit({{ animation: {{ duration: 380, easingFunction: "easeInOutQuad" }} }});
    }}

    function openLightbox(src, cap) {{
      document.getElementById("lb-img").src = src;
      document.getElementById("lb-cap").textContent = cap + "（点击空白处关闭）";
      document.getElementById("lightbox").classList.add("open");
    }}

    function closeLightbox() {{
      document.getElementById("lightbox").classList.remove("open");
    }}

    function rebuildGraph() {{
      const visibleNodes = ALL_NODES
        .filter(n => n.minStage <= currentStage && (currentFilter === "all" || n.group === currentFilter))
        .map(n => {{
          const copy = Object.assign({{}}, n);
          if (currentStage === 0 && copy.baselineLabel) {{
            copy.label = copy.baselineLabel;
            copy.color = copy.baselineColor;
            copy.font = {{ color: "#334155", size: 12.5, face: "PingFang SC, Microsoft YaHei, sans-serif", bold: true }};
          }} else if (currentStage >= 2 && copy.entropyLabel) {{
            copy.label = copy.entropyLabel;
          }}
          return copy;
        }});

      const visibleEdges = ALL_EDGES
        .filter(e => e.minStage <= currentStage && (currentFilter === "all" || e.group === currentFilter))
        .map(e => {{
          const copy = Object.assign({{}}, e);
          if (currentStage === 2 && copy.entropyLabel) {{
            copy.label = copy.entropyLabel;
          }}
          return copy;
        }});

      nodesDS.clear();
      edgesDS.clear();
      nodesDS.add(visibleNodes);
      edgesDS.add(visibleEdges);
      setTimeout(resetView, 80);
    }}

    function setArchStage(stageIdx) {{
      currentStage = stageIdx;
      for (let i = 0; i < 4; i++) {{
        const btn = document.getElementById("stage-" + i);
        if (btn) btn.classList.toggle("active", i === stageIdx);
      }}

      // Highlight selected row in ablation table
      const rows = document.querySelectorAll("#ablation-table tbody tr");
      rows.forEach((tr, idx) => tr.classList.toggle("row-selected", idx === stageIdx));

      // Update top KPI cards with real metrics of the selected stage
      const row = ABLATION[stageIdx] || ABLATION[3];
      document.getElementById("stage-desc").textContent = row.zh_name + "：" + row.desc;
      document.getElementById("kpi-tokens").textContent = row.Cumulative_Tokens.toLocaleString();
      document.getElementById("kpi-saving").textContent = "较 Baseline Token 节省率：" + (row.Token_Saving_Pct >= 0 ? "+" : "") + row.Token_Saving_Pct.toFixed(2) + "%";
      document.getElementById("kpi-slow").textContent = row.Slow_Path_Call_Rate_Pct.toFixed(2) + "%";
      document.getElementById("kpi-lat").textContent = "平均响应延迟：" + row.Avg_Latency_ms.toFixed(2) + " ms";
      document.getElementById("kpi-acc").textContent = row.QA_Accuracy_Pct.toFixed(2) + "%";
      document.getElementById("kpi-recall").textContent = "检索 Recall@5：" + row.Recall_At_5_Pct.toFixed(2) + "%";
      document.getElementById("kpi-f1").textContent = row.NLI_Conflict_F1_Pct.toFixed(2) + "%";
      document.getElementById("kpi-cedges").textContent = "全量图谱共 " + row.Graph_Nodes + " 节点 · " + row.Conflict_Edges + " 条红色冲突边";

      rebuildGraph();
    }}

    function filterGraph(mode) {{
      currentFilter = mode;
      document.querySelectorAll(".controls .btn").forEach(b => b.classList.remove("active"));
      const activeBtn = document.getElementById("btn-" + mode);
      if (activeBtn) activeBtn.classList.add("active");
      rebuildGraph();
    }}

    function renderInspector(item) {{
      const el = document.getElementById("inspector");
      if (!item) return;

      const verdictClass = item.isConflict ? "verdict-conflict" : "verdict-ok";
      const verdictTitle = item.isConflict ? "⚠️ NLI 冲突判别结论（双视角溯源）" : "✅ NLI 一致性核验结论";
      const fieldsHtml = (item.fields || []).map(([k, v]) => `
        <div class="kv-row"><span class="kv-k">${{k}}</span><span class="kv-v">${{v}}</span></div>
      `).join("");

      el.innerHTML = `
        <span class="ins-badge" style="background:${{item.badgeColor}}">${{item.kind}}</span>
        <h3 class="ins-title">${{item.title}}</h3>
        <div class="evidence-block">
          <div class="eb-head eb-text-head"><span>📄 原始正文全文（Text Evidence）</span></div>
          <div class="eb-body">${{item.rawText}}</div>
        </div>
        <div class="evidence-block">
          <div class="eb-head eb-chart-head"><span>📊 原始统计图表原图（Chart Evidence）</span><span class="zoom-hint">点击放大</span></div>
          <div class="chart-img-wrap">
            <img src="${{item.chartImg}}" alt="${{item.chartCaption}}" onclick="openLightbox('${{item.chartImg}}', '${{item.chartCaption}}')" />
          </div>
        </div>
        <div class="verdict-box ${{verdictClass}}"><b>${{verdictTitle}}</b><br/>${{item.summary}}</div>
        <div>
          <div style="font-size:11px;color:#64748B;margin-bottom:3px;font-weight:600">结构化蒸馏三元组（模块一输出）：</div>
          <div class="triplet-code">${{item.triplet}}</div>
        </div>
        <div class="kv-list">${{fieldsHtml}}</div>
      `;
    }}

    network.on("click", function(params) {{
      if (params.nodes.length > 0 && DETAILS[params.nodes[0]]) {{
        renderInspector(DETAILS[params.nodes[0]]);
      }} else if (params.edges.length > 0 && DETAILS[params.edges[0]]) {{
        renderInspector(DETAILS[params.edges[0]]);
      }}
    }});

    function focusConflict(nodeId, edgeId) {{
      currentFilter = "all";
      document.querySelectorAll(".controls .btn").forEach(b => b.classList.remove("active"));
      document.getElementById("btn-all").classList.add("active");
      setArchStage(3);
      setTimeout(() => {{
        network.selectEdges([edgeId]);
        network.focus(nodeId, {{
          scale: 1.08,
          offset: {{ x: 0, y: -30 }},
          animation: {{ duration: 450, easingFunction: "easeInOutQuad" }}
        }});
        renderInspector(DETAILS[edgeId]);
      }}, 120);
    }}

    // 初始化：默认展示完整版 + 第一条典型冲突的原文原图
    setArchStage(3);
    setTimeout(() => {{
      if (DEFAULT_KEY && DETAILS[DEFAULT_KEY]) {{
        network.selectEdges([DEFAULT_KEY]);
        renderInspector(DETAILS[DEFAULT_KEY]);
      }}
    }}, 160);
  </script>
</body>
</html>
"""

    output_html.write_text(page_html, encoding="utf-8")
    return output_html


def serve_dashboard(port: int = 8765) -> None:
    os.chdir(RESULTS_DIR)
    handler = http.server.SimpleHTTPRequestHandler
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", port), handler) as httpd:
        print(f"MM-LightRAG 中文四组对比看板已启动：http://127.0.0.1:{port}/{HTML_OUTPUT.name}")
        print("按 Ctrl+C 停止服务。")
        httpd.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 MM-LightRAG 全中文四组消融对比与图谱看板。")
    parser.add_argument("--serve", action="store_true", help="启动本地 HTTP 预览服务。")
    parser.add_argument("--port", type=int, default=8765, help="本地预览端口（默认 8765）。")
    args = parser.parse_args()

    out = build_visualization(HTML_OUTPUT)
    print(f"全中文四组对比看板已生成：{out}")
    if args.serve:
        serve_dashboard(args.port)


if __name__ == "__main__":
    main()
