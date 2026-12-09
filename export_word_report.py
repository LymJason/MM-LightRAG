#!/usr/bin/env python3
"""
导出 MM-LightRAG 消融实验 Word 报告 (`results/MM-LightRAG_消融实验报告.docx`)
=============================================================================
- 精简研究背景，聚焦多模态 RAG 中的核心问题
- 消融对比表不含“图谱红线冲突边”列，确保四组指标公平可比
- 自动重新渲染全中文高清四维消融对比柱状图并嵌入 Word
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor


PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
METRICS_CSV = RESULTS_DIR / "ablation_metrics.csv"
ZH_CHART_PATH = RESULTS_DIR / "ablation_charts_zh.png"
DOCX_OUTPUT = RESULTS_DIR / "MM-LightRAG_消融实验报告.docx"


def _load_metrics() -> List[Dict[str, Any]]:
    with open(METRICS_CSV, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    zh_names = [
        "Baseline（常规多模态基线）",
        "+ Chart Distillation（模块一）",
        "+ Entropy Pruning（模块一+二）",
        "MM-LightRAG（完整版）",
    ]
    parsed: List[Dict[str, Any]] = []
    for idx, r in enumerate(rows[:4]):
        parsed.append(
            {
                "name": zh_names[idx] if idx < len(zh_names) else r["Config"],
                "short": ["Baseline", "+图表蒸馏", "+熵剪枝路由", "MM-LightRAG\n(完整版)"][idx],
                "tokens": int(float(r["Cumulative_Tokens"])),
                "saving": float(r["Token_Saving_Pct"]),
                "slow_rate": float(r["Slow_Path_Call_Rate_Pct"]),
                "latency": float(r["Avg_Latency_ms"]),
                "qa_acc": float(r["QA_Accuracy_Pct"]),
                "recall": float(r["Recall_At_5_Pct"]),
                "conflict_f1": float(r["NLI_Conflict_F1_Pct"]),
            }
        )
    return parsed


def _render_zh_ablation_chart(rows: List[Dict[str, Any]], out_path: Path) -> Path:
    """Render a crisp, publication-grade Chinese 4-panel ablation comparison chart."""
    plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "STHeiti", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    labels = [r["short"] for r in rows]
    colors = ["#64748B", "#3B82F6", "#10B981", "#EF4444"]

    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.0), dpi=200)
    fig.patch.set_facecolor("#FFFFFF")
    fig.suptitle(
        "MM-LightRAG 长文档多模态 RAG 四组消融实验对比（qwen3.7-plus 实测）",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        y=0.97,
    )

    panels = [
        (
            axes[0, 0],
            [r["tokens"] / 1000.0 for r in rows],
            "累计 Token 消耗（千 Tokens）",
            "累计 Token 消耗（越低越好）",
            [f"{r['tokens']/1000:.1f}k\n({r['saving']:+.1f}%)" if i > 0 else f"{r['tokens']/1000:.1f}k" for i, r in enumerate(rows)],
        ),
        (
            axes[0, 1],
            [r["latency"] for r in rows],
            "平均响应延迟（ms）",
            "平均响应延迟（越低越好）",
            [f"{r['latency']:.0f} ms" for r in rows],
        ),
        (
            axes[1, 0],
            [r["qa_acc"] for r in rows],
            "跨模态 QA 准确率（%）",
            "跨模态 QA 准确率（越高越好）",
            [f"{r['qa_acc']:.1f}%" for r in rows],
        ),
        (
            axes[1, 1],
            [r["conflict_f1"] for r in rows],
            "NLI 图文冲突检出 F1（%）",
            "图文冲突检出 F1（越高越好）",
            [f"{r['conflict_f1']:.1f}%" for r in rows],
        ),
    ]

    for ax, vals, ylabel, title, annos in panels:
        ax.set_facecolor("#FAFCFF")
        bars = ax.bar(labels, vals, color=colors, width=0.52, edgecolor="#1E293B", linewidth=0.7)
        ax.set_title(title, fontsize=11, fontweight="bold", color="#1E293B", pad=8)
        ax.set_ylabel(ylabel, fontsize=9.5, color="#334155")
        ax.grid(axis="y", linestyle="--", alpha=0.35, color="#CBD5E1")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ymax = max(vals) if vals else 1.0
        ax.set_ylim(0, ymax * 1.28 + 2.0)
        for bar, txt in zip(bars, annos):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + ymax * 0.03,
                txt,
                ha="center",
                va="bottom",
                fontsize=8.8,
                fontweight="bold",
                color="#0F172A",
            )

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell, top=80, bottom=80, left=100, right=100) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_table_borders(table) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="10" w:space="0" w:color="1E3A8A"/>'
        '<w:bottom w:val="single" w:sz="10" w:space="0" w:color="1E3A8A"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:left w:val="none"/>'
        '<w:right w:val="none"/>'
        '<w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def _add_heading(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14 if level == 1 else 10)
    p.paragraph_format.space_after = Pt(6 if level == 1 else 4)
    run = p.add_run(text)
    run.bold = True
    run.font.name = "PingFang SC"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "PingFang SC")
    run.font.size = Pt(14 if level == 1 else 11.5)
    run.font.color.rgb = RGBColor(0x1E, 0x3A, 0x8A) if level == 1 else RGBColor(0x0F, 0x17, 0x2A)


def _add_body(doc: Document, text: str, bold_prefix: str = "", space_after: float = 5.0) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.35
    if bold_prefix:
        r_pre = p.add_run(bold_prefix)
        r_pre.bold = True
        r_pre.font.name = "PingFang SC"
        r_pre._element.rPr.rFonts.set(qn("w:eastAsia"), "PingFang SC")
        r_pre.font.size = Pt(10.5)
        r_pre.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
    r = p.add_run(text)
    r.font.name = "PingFang SC"
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "PingFang SC")
    r.font.size = Pt(10.5)
    r.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)


def build_word_report() -> Path:
    rows = _load_metrics()
    chart_path = _render_zh_ablation_chart(rows, ZH_CHART_PATH)

    doc = Document()

    # Page margins (2.2 cm)
    for sec in doc.sections:
        sec.top_margin = Cm(2.0)
        sec.bottom_margin = Cm(2.0)
        sec.left_margin = Cm(2.2)
        sec.right_margin = Cm(2.2)

    # Document Title
    title_p = doc.add_paragraph()
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_p.paragraph_format.space_after = Pt(4)
    tr = title_p.add_run("MM-LightRAG 研究背景与消融实验结果分析报告")
    tr.bold = True
    tr.font.name = "PingFang SC"
    tr._element.rPr.rFonts.set(qn("w:eastAsia"), "PingFang SC")
    tr.font.size = Pt(18)
    tr.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

    sub_p = doc.add_paragraph()
    sub_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub_p.paragraph_format.space_after = Pt(12)
    sr = sub_p.add_run("基于 HKUDS/LightRAG 的多模态轻量化知识图谱与跨模态冲突核验（实测模型：qwen3.7-plus）")
    sr.font.name = "PingFang SC"
    sr._element.rPr.rFonts.set(qn("w:eastAsia"), "PingFang SC")
    sr.font.size = Pt(9.5)
    sr.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)

    # ---------------- Section 1: Research Background (Concise, RAG-focused) ----------------
    _add_heading(doc, "一、 研究背景：多模态 RAG 中的核心痛点", level=1)
    _add_body(
        doc,
        "当前主流检索增强生成（RAG）系统在面对包含大量统计图表的跨文档知识库时，存在三个直接制约落地效果的核心问题：",
    )
    _add_body(
        doc,
        "传统纯文本 RAG（如原版 LightRAG）无法读取图表中的数值信息；而若直接将整张高清图表输入多模态大模型（VLM），单张图片即消耗上千个视觉 Token，导致长文档与多图检索下的算力成本和推理延迟居高不下。",
        bold_prefix="1. 视觉 Token 成本高、响应慢：",
    )
    _add_body(
        doc,
        "在真实多文档检索库中，正文通常使用完整实体名称（如「核心推理引擎」），而附在文末或跨页的统计图图例往往采用英文代号（如 Core-Eng-v4）。传统向量检索缺乏跨模态实体对齐能力，容易只召回正文切片而漏掉对应图表，造成跨模态检索断链。",
        bold_prefix="2. 跨模态实体脱节、图表漏召回：",
    )
    _add_body(
        doc,
        "多模态 RAG 检索出的文本块与图表可能来自不同来源、不同时间版本，甚至存在正文夸大或笔误（如正文声称指标上升，但图表实测呈下降趋势）。ACL 2026 Workshop 论文《When Image and Text Disagree: Cross-Modal Evidence Conflict in Multimodal RAG》指出，当图文证据相互矛盾时，大模型并不会理性仲裁，而是因固定模态偏见导致准确率暴跌 17%~46%。",
        bold_prefix="3. 图文证据冲突导致模型盲信幻觉：",
    )
    _add_body(
        doc,
        "为此，我们在 LightRAG 基础上提出非破坏性增量框架 MM-LightRAG，通过“图表三元组蒸馏与实体对齐（模块一）”、“语用快慢路由与信息熵子图剪枝（模块二）”和“NLI 跨模态冲突检测与双视角溯源（模块三）”协同解决上述痛点。",
    )

    # ---------------- Section 2: Experiment Setup ----------------
    _add_heading(doc, "二、 实验设置与四组消融配置", level=1)
    _add_body(
        doc,
        "实验采用阿里云百炼真实大模型 qwen3.7-plus（累计成功调用 64 次），构建覆盖 8 大行业（技术白皮书、金融风控、临床医疗、新能源、供应链、自动驾驶、生物计算、云算力治理）的 20 章节、20 图表跨文档知识库（含 14 处图文一致、6 处无剧透隐蔽图文冲突），设计 20 道盲测题（8 道单跳数值直查 + 6 道跨实体多跳对比 + 6 道隐蔽冲突盲测）。四组对比配置如下：",
    )
    _add_body(doc, "原生向量检索，将正文切片与未对齐的原始图表块直接送入大模型推理。", bold_prefix="• Baseline（常规多模态基线）：", space_after=3)
    _add_body(doc, "将图表蒸馏为紧凑结构化三元组，并自动合并正文全称与图表缩写实体。", bold_prefix="• + Chart Distillation（模块一）：", space_after=3)
    _add_body(doc, "叠加单跳数值 0-Token 快通道路由与基于信息熵的慢通道子图剪枝。", bold_prefix="• + Entropy Pruning（模块一+二）：", space_after=3)
    _add_body(doc, "叠加 NLI 跨模态冲突检测器，在剪枝时保护冲突证据并生成双视角溯源。", bold_prefix="• MM-LightRAG（完整版）：", space_after=6)

    # ---------------- Section 3: Results Table & Chart ----------------
    _add_heading(doc, "三、 消融实验结果对比", level=1)
    _add_body(doc, "表 1 展示了四组配置在同一套 20 样本长文档盲测任务上的真实实测指标对比：")

    headers = [
        "实验配置",
        "累计 Token",
        "Token 节省率",
        "慢通道率",
        "平均延迟 (ms)",
        "QA 准确率",
        "图表 Recall@5",
        "冲突检出 F1",
    ]
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(table)

    col_widths = [Cm(4.5), Cm(1.8), Cm(1.9), Cm(1.6), Cm(2.1), Cm(1.6), Cm(1.9), Cm(1.7)]

    # Header row
    hdr_cells = table.rows[0].cells
    for i, text in enumerate(headers):
        cell = hdr_cells[i]
        cell.width = col_widths[i]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _set_cell_shading(cell, "1E3A8A")
        _set_cell_margins(cell, top=90, bottom=90, left=70, right=70)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(text)
        r.bold = True
        r.font.name = "PingFang SC"
        r._element.rPr.rFonts.set(qn("w:eastAsia"), "PingFang SC")
        r.font.size = Pt(9.0)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    # Data rows
    for row_idx, rdata in enumerate(rows):
        cells = table.rows[row_idx + 1].cells
        is_full = row_idx == len(rows) - 1
        bg_hex = "EFF6FF" if is_full else ("F8FAFC" if row_idx % 2 == 1 else "FFFFFF")
        values = [
            rdata["name"],
            f"{rdata['tokens']:,}",
            f"{rdata['saving']:+.2f}%",
            f"{rdata['slow_rate']:.2f}%",
            f"{rdata['latency']:.1f}",
            f"{rdata['qa_acc']:.2f}%",
            f"{rdata['recall']:.2f}%",
            f"{rdata['conflict_f1']:.2f}%",
        ]
        for i, val in enumerate(values):
            cell = cells[i]
            cell.width = col_widths[i]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _set_cell_shading(cell, bg_hex)
            _set_cell_margins(cell, top=75, bottom=75, left=70, right=70)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(val)
            run.bold = is_full or (i == 0)
            run.font.name = "PingFang SC"
            run._element.rPr.rFonts.set(qn("w:eastAsia"), "PingFang SC")
            run.font.size = Pt(9.0)
            run.font.color.rgb = RGBColor(0x1E, 0x3A, 0x8A) if is_full else RGBColor(0x1E, 0x29, 0x3B)

    # Embed Chinese 4-panel chart
    cap_gap = doc.add_paragraph()
    cap_gap.paragraph_format.space_before = Pt(10)
    cap_gap.paragraph_format.space_after = Pt(2)
    cap_gap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap_gap.add_run().add_picture(str(chart_path), width=Cm(16.2))

    cap_p = doc.add_paragraph()
    cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap_p.paragraph_format.space_after = Pt(8)
    cr = cap_p.add_run("图 1  MM-LightRAG 四组消融配置在 Token 消耗、响应延迟、QA 准确率与冲突检出 F1 上的对比")
    cr.font.name = "PingFang SC"
    cr._element.rPr.rFonts.set(qn("w:eastAsia"), "PingFang SC")
    cr.font.size = Pt(9.0)
    cr.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)

    # ---------------- Section 4: Plain-Language Analysis ----------------
    _add_heading(doc, "四、 实验结果分析与结论", level=1)
    _add_body(
        doc,
        "常规多模态基线消耗了最高的 58,330 Tokens，但跨模态 QA 准确率仅为 70.00%，隐蔽冲突检出 F1 为 0.00%。核心原因在于未做跨模态实体对齐：当用户用中文全称盲问时，向量检索未能召回文末采用英文缩写的 6 张图表（图表 Recall@5 跌至 70%），大模型只看到片面正文，全部被错误正文误导。",
        bold_prefix="1. Baseline 的局限（检索脱节且成本高）：",
    )
    _add_body(
        doc,
        "引入图表三元组蒸馏与跨模态实体对齐后，系统自动打通了正文全称与图例缩写（如「核心推理引擎 ⇄ Core-Eng-v4」），同时以紧凑三元组替代高开销原图。累计 Token 消耗大幅下降 59.03%（58,330 → 23,898），图表 Recall@5、跨模态 QA 准确率与冲突检出 F1 均跃升至 100.00%。但由于未对候选子图进行剪枝，全量邻域进入慢通道导致平均延迟升至 5,257.5 ms。",
        bold_prefix="2. 模块一的作用（显著省流并打通跨模态召回）：",
    )
    _add_body(
        doc,
        "叠加语用快慢路由与信息熵子图剪枝后，40% 的单跳数值直查题直接命中 0-Token 图谱快通道，慢通道调用率降至 60.00%，Token 节省率达到全场最高的 80.15%，平均延迟较模块一降低 46.4%（降至 2,815.9 ms），且 QA 准确率依然保持 100.00%。但实验也暴露了一个真实权衡：激进剪枝在过滤噪声边时误剪了 2 条正文声明边，导致冲突主动预警 F1 从 100% 回落至 80.00%。",
        bold_prefix="3. 模块二的作用（极致提速降本与剪枝权衡）：",
    )
    _add_body(
        doc,
        "完整版 MM-LightRAG 叠加 NLI 冲突检测模块，在建图阶段主动识别图文矛盾并在信息熵剪枝时对冲突边实施保护，避免关键反证被误删。最终完整版仅多付出约 5.6% 的溯源 Token 成本（总体仍较基线节省 74.57% Token，延迟 3,420.9 ms 优于基线），即可同时实现 100.00% 的 QA 准确率与 100.00% 的图文冲突检出 F1，在“轻量化高效”与“高可信防幻觉”之间取得了最优平衡。",
        bold_prefix="4. MM-LightRAG 完整版的综合优势（兼顾效率与可信度）：",
    )

    doc.save(str(DOCX_OUTPUT))
    return DOCX_OUTPUT


if __name__ == "__main__":
    out = build_word_report()
    print(f"Word 报告已生成：{out}")
