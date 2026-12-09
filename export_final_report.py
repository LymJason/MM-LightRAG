#!/usr/bin/env python3
"""
生成终版课程报告 Word 文档：
`results/基于LightRAG的多模态知识图谱事实冲突核验系统_课程报告.docx`

在完整保留组员报告学术结构与高颜值配图的基础上，全面修复：
  1. 彻底清除“课程附件/实验附件未公开 [4]”等第三方口吻与自引；
  2. 补齐代码真实参数（熵剪枝 tau=0.25, keep_ratio=0.45, conflict_boost=+0.55; NLI 阈值 0.55）；
  3. 统一图表编号（图 1 ~ 图 4、表 1 ~ 表 2），将消融柱状图移回表 2 正下方；
  4. 消除大片空白页与表头折行，大标题统一为《基于 LightRAG 的多模态知识图谱事实冲突核验系统》。
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor


PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
FIG_DIR = RESULTS_DIR / "report_figs"
METRICS_CSV = RESULTS_DIR / "ablation_metrics.csv"
ZH_ABLATION_CHART = RESULTS_DIR / "ablation_charts_zh.png"
DOCX_OUTPUT = RESULTS_DIR / "基于LightRAG的多模态知识图谱事实冲突核验系统_课程报告.docx"

plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "STHeiti", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _render_fig1_mpb(out_path: Path) -> Path:
    """图 1：CMC-Bench 模态偏好 (MPB) 水平堆叠条形图（复刻组员高颜值风格）。"""
    models = ["DeepSeek-VL2-small", "Gemma-3n-E2B", "LFM2.5-VL-1.6B", "Qwen3-VL-4B"]
    img_pct = [52.1, 56.9, 46.7, 54.9]
    txt_pct = [47.9, 43.1, 53.3, 45.1]

    fig, ax = plt.subplots(figsize=(8.6, 3.6), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    y = list(range(len(models)))
    h = 0.52
    ax.barh(y, img_pct, height=h, color="#1D4ED8", label="跟随图像")
    ax.barh(y, txt_pct, left=img_pct, height=h, color="#B45309", label="跟随文本")

    for yi, ip, tp in zip(y, img_pct, txt_pct):
        ax.text(ip / 2.0, yi, f"{ip:.1f}%", ha="center", va="center", color="#FFFFFF", fontsize=9.5, fontweight="bold")
        ax.text(ip + tp / 2.0, yi, f"{tp:.1f}%", ha="center", va="center", color="#FFFFFF", fontsize=9.5, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(models, fontsize=10, fontweight="bold", color="#1E293B")
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8.5, color="#64748B")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#CBD5E1")
    ax.set_axisbelow(True)

    fig.text(0.02, 0.93, "图文冲突时，模型更常跟随哪一边？", fontsize=13, fontweight="bold", color="#0F172A")
    fig.text(0.02, 0.85, "CMC-Bench 模态偏好（MPB） | 仅统计明确跟随单一模态的冲突样本（来源：Catapang, MAGMaR 2026, 表 3）", fontsize=8.5, color="#64748B")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.01, 1.15), ncol=2, frameon=False, fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.82])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _render_fig2_arch(out_path: Path) -> Path:
    """图 2：MM-LightRAG 三个模块如何协作架构图。"""
    fig, ax = plt.subplots(figsize=(9.2, 4.2), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)
    ax.axis("off")

    # Title
    ax.text(1, 48.5, "MM-LightRAG 的三个模块如何协作", fontsize=13.5, fontweight="bold", color="#0F172A")
    ax.text(1, 44.5, "建图阶段完成蒸馏对齐与前置 NLI 冲突核验；查询阶段按复杂度路由并在剪枝时保护冲突证据", fontsize=8.5, color="#64748B")

    # Stage headers
    ax.text(1, 40.5, "建图阶段 · 输入正文与统计图表", fontsize=8.5, fontweight="bold", color="#1D4ED8")
    ax.text(68, 40.5, "查询阶段 · 输入用户问题", fontsize=8.5, fontweight="bold", color="#047857")

    def draw_box(x, y, w, h, fc, ec, title, tc, lines):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.4",
            facecolor=fc, edgecolor=ec, linewidth=1.4
        )
        ax.add_patch(rect)
        ax.text(x + 1.6, y + h - 3.2, title, fontsize=9.8, fontweight="bold", color=tc)
        for idx, ln in enumerate(lines):
            ax.text(x + 1.6, y + h - 6.6 - idx * 3.1, ln, fontsize=8.1, color="#334155")

    draw_box(
        1, 23, 29, 15.5, "#EFF6FF", "#93C5FD", "模块一  三元组蒸馏与对齐", "#1E40AF",
        ["• 蒸馏图表为〈实体, 指标, 数值, 图号〉", "• 自动对齐正文全称与图例缩写", "• 分别保留文本与图表原始出处"]
    )
    draw_box(
        34.5, 23, 29, 15.5, "#FFF7ED", "#FDBA74", "模块三  NLI 前置冲突核验", "#9A3412",
        ["• 按句定位目标指标趋势与幅度", "• 与图表起止实测值比对（阈值 0.55）", "• 检出矛盾即写入红色虚线冲突边"]
    )
    draw_box(
        68, 23, 30.5, 15.5, "#ECFDF5", "#6EE7B7", "模块二  快慢路由与熵剪枝", "#065F46",
        ["• 识别单跳查数与多跳复杂推理", "• 慢通道按信息增益剪枝（留 45%）", "• 对 CONFLICT 边加权保护防误删"]
    )

    # Arrows between top boxes
    ax.annotate("", xy=(34.0, 30.7), xytext=(30.8, 30.7), arrowprops=dict(arrowstyle="->", color="#64748B", lw=1.6))
    ax.annotate("", xy=(67.5, 30.7), xytext=(64.3, 30.7), arrowprops=dict(arrowstyle="->", color="#64748B", lw=1.6))

    # Bottom two paths
    draw_box(
        1, 3, 45.5, 13.5, "#F8FAFC", "#CBD5E1", "快通道（Fast Path · 单跳数值直查）", "#0F172A",
        ["• 唯一命中图谱属性节点且无冲突标记时直接读取数值", "• 回答阶段跳过大模型生成（0 生成 Token，毫秒级返回）"]
    )
    draw_box(
        52, 3, 46.5, 13.5, "#FEF2F2", "#FCA5A5", "慢通道（Slow Path · 多跳推理与冲突预警）", "#991B1B",
        ["• 经信息熵剪枝压缩无关噪声边，同时强制保留冲突证据边", "• 命中冲突时输出「正文说法 vs 图表数据」双视角溯源引用"]
    )

    # Downward routing lines
    ax.plot([83, 83, 24, 24], [22.4, 19.5, 19.5, 17.5], color="#475569", lw=1.4)
    ax.annotate("", xy=(24, 17.0), xytext=(24, 19.5), arrowprops=dict(arrowstyle="->", color="#475569", lw=1.4))
    ax.annotate("", xy=(83, 17.0), xytext=(83, 22.4), arrowprops=dict(arrowstyle="->", color="#475569", lw=1.4))

    plt.tight_layout(pad=0.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _load_metrics() -> List[Dict[str, Any]]:
    with open(METRICS_CSV, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    names = [
        "Baseline（常规多模态基线）",
        "+ Chart Distillation（模块一）",
        "+ Entropy Pruning（模块一+二）",
        "MM-LightRAG（完整版）",
    ]
    out: List[Dict[str, Any]] = []
    for idx, r in enumerate(rows[:4]):
        out.append(
            {
                "name": names[idx],
                "tokens": int(float(r["Cumulative_Tokens"])),
                "saving": float(r["Token_Saving_Pct"]),
                "slow": float(r["Slow_Path_Call_Rate_Pct"]),
                "latency": float(r["Avg_Latency_ms"]),
                "qa": float(r["QA_Accuracy_Pct"]),
                "recall": float(r["Recall_At_5_Pct"]),
                "f1": float(r["NLI_Conflict_F1_Pct"]),
            }
        )
    return out


def _set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell, top=65, bottom=65, left=75, right=75) -> None:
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
        '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def _add_run(p, text: str, size: float = 10.2, bold: bool = False, color=(0x1E, 0x29, 0x3B)):
    r = p.add_run(text)
    r.bold = bold
    r.font.name = "PingFang SC"
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "PingFang SC")
    r.font.size = Pt(size)
    r.font.color.rgb = RGBColor(*color)
    return r


def _add_h1(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(13)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.keep_with_next = True
    _add_run(p, text, size=13.5, bold=True, color=(0x1E, 0x3A, 0x8A))


def _add_h2(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(9)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    _add_run(p, text, size=11.0, bold=True, color=(0x0F, 0x17, 0x2A))


def _add_p(doc: Document, text: str, bold_prefix: str = "", space_after: float = 4.5) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.32
    if bold_prefix:
        _add_run(p, bold_prefix, size=10.2, bold=True, color=(0x0F, 0x17, 0x2A))
    _add_run(p, text, size=10.2, bold=False, color=(0x1E, 0x29, 0x3B))


def _add_caption(doc: Document, text: str, space_before: float = 2.0, space_after: float = 7.0) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    _add_run(p, text, size=8.8, bold=False, color=(0x64, 0x74, 0x8B))


def _style_table(doc: Document, headers: List[str], rows_data: List[List[str]], widths: List[float], highlight_last: bool = False):
    tbl = doc.add_table(rows=1 + len(rows_data), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(tbl)

    for i, h in enumerate(headers):
        cell = tbl.rows[0].cells[i]
        cell.width = Cm(widths[i])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _set_cell_shading(cell, "1E3A8A")
        _set_cell_margins(cell, top=75, bottom=75, left=60, right=60)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.CENTER
        _add_run(p, h, size=8.8, bold=True, color=(0xFF, 0xFF, 0xFF))

    for r_idx, rvals in enumerate(rows_data):
        is_hl = highlight_last and (r_idx == len(rows_data) - 1)
        bg = "EFF6FF" if is_hl else ("F8FAFC" if r_idx % 2 == 1 else "FFFFFF")
        for c_idx, val in enumerate(rvals):
            cell = tbl.rows[r_idx + 1].cells[c_idx]
            cell.width = Cm(widths[c_idx])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _set_cell_shading(cell, bg)
            _set_cell_margins(cell, top=65, bottom=65, left=60, right=60)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
            _add_run(
                p, val, size=8.8,
                bold=(is_hl or c_idx == 0),
                color=(0x1E, 0x3A, 0x8A) if is_hl else (0x1E, 0x29, 0x3B),
            )
    return tbl


def build_final_docx() -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig1 = _render_fig1_mpb(FIG_DIR / "fig1_mpb.png")
    fig2 = _render_fig2_arch(FIG_DIR / "fig2_arch.png")
    metrics = _load_metrics()

    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Cm(1.9)
        sec.bottom_margin = Cm(1.9)
        sec.left_margin = Cm(2.1)
        sec.right_margin = Cm(2.1)

    # Title block
    tp = doc.add_paragraph()
    tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tp.paragraph_format.space_after = Pt(3)
    _add_run(tp, "基于 LightRAG 的多模态知识图谱事实冲突核验系统", size=17.5, bold=True, color=(0x0F, 0x17, 0x2A))

    sp = doc.add_paragraph()
    sp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sp.paragraph_format.space_after = Pt(10)
    _add_run(sp, "MM-LightRAG 跨模态证据冲突研究与消融实验报告", size=10.0, bold=False, color=(0x64, 0x74, 0x8B))

    # ==================== 一、研究背景 ====================
    _add_h1(doc, "一、 研究背景")
    _add_p(
        doc,
        "多模态检索增强生成（Multimodal RAG）同时从正文切片与统计图表中检索证据并据此回答问题。然而，跨文档或跨页检索结果中经常出现相互矛盾的数值、年份或实体描述。Catapang 在 ACL 2026 MAGMaR Workshop 论文中提出 CMC-Bench，系统考察了视觉语言模型在面对图文证据冲突时，究竟会盲目跟随哪一模态、凭空编造无来源答案，还是明确指出分歧并保留判断 [1–2]。",
    )

    p_img1 = doc.add_paragraph()
    p_img1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img1.paragraph_format.space_before = Pt(3)
    p_img1.paragraph_format.space_after = Pt(2)
    p_img1.add_run().add_picture(str(fig1), width=Cm(15.6))
    _add_caption(doc, "图 1  CMC-Bench 上四款视觉语言模型在图文冲突时的模态跟随偏好 [1]")

    _add_p(
        doc,
        "本课程项目借鉴这一跨模态证据冲突设定，在 LightRAG 的轻量化图谱索引思路上构建了非破坏性增量框架 MM-LightRAG [3]，重点研究多模态 RAG 中的跨模态图表召回、在线推理成本压缩以及冲突主动预警机制。",
    )

    # ==================== 二、问题定义与研究痛点 ====================
    _add_h1(doc, "二、 问题定义与研究痛点")
    _add_p(
        doc,
        "给定用户问题与多模态知识库中检索出的正文和图表证据，系统不仅需要定位目标事实，还需核验不同模态是否在陈述同一实体与统计口径；当发现互斥声明时，系统应主动发出冲突预警并列出双侧来源。当前多模态 RAG 落地存在三大典型痛点：",
    )
    _style_table(
        doc,
        headers=["核心痛点", "在多模态 RAG 系统中的具体表现"],
        rows_data=[
            ["图表漏召回", "正文写中文全称（如「核心推理引擎」），附录图例写英文缩写（如 Core-Eng-v4）。围绕全称检索时普通向量检索极易漏掉图表。"],
            ["视觉输入开销高", "多张高清原图与长文本反复送入多模态大模型，视觉 Token 消耗与响应延迟居高不下。"],
            ["证据冲突或剪枝丢失", "图文可能指向相反趋势；且常规上下文压缩/剪枝在剔除噪声时，极易误删与图表矛盾的正文反证。"],
        ],
        widths=[3.6, 13.2],
    )
    _add_p(
        doc,
        "原论文按事实、时间、实体和粒度四类划分冲突 [1]。只有在确认实体与口径一致的前提下，互斥数值才构成直接的语义/数值矛盾。",
        space_after=5.0,
    )

    # ==================== 三、核心思路与关键技术 ====================
    _add_h1(doc, "三、 核心思路与关键技术")
    _add_p(
        doc,
        "MM-LightRAG 在保留原版 LightRAG 图谱范式的基础上，设计了三个可开关切换的增量模块（图 2）：建图阶段先完成图表蒸馏、实体对齐与前置 NLI 冲突核验；查询阶段再根据问题复杂度执行快慢路由与带冲突保护的信息熵剪枝。",
    )

    _add_h2(doc, "模块一：图表三元组蒸馏与跨模态实体对齐")
    _add_p(
        doc,
        "将统计图表中的关键数据点压缩为紧凑的结构化四元组〈指标实体, 维度/时间, 数值, 来源图号〉（如〈Core-Eng-v4::综合准确率, Q4, 67.3%, Fig.A1〉），取代整张高清大图入图，从源头压缩视觉 Token。同时，跨模态共指消解器结合规则缩写匹配、编辑距离与语义余弦相似度，自动将正文全称与图例缩写映射到同一规范实体节点，并在节点属性中保留 modality=\"text\" 与 modality=\"chart\" 及各自原始出处。",
    )

    _add_h2(doc, "模块二：语用快慢通道路由与信息熵子图剪枝")
    _add_p(
        doc,
        "查询入口首先识别语用复杂度：单跳确定性数值查询直接路由至图谱属性精确匹配快通道（Fast Path），跳过大模型生成（0 生成 Token）；多跳对比、趋势总结与冲突核验进入大模型慢通道（Slow Path）。在慢通道中，系统结合候选边与查询向量的余弦相似度、图号/维度词锚定以及节点度数惩罚计算相关性得分，经温度 τ=0.25 的 Softmax 归一化为概率分布 p_i，利用香农信息熵 H = −Σ p_i log2(p_i) 与单边信息增益 p_i log2(N·p_i) 对候选边排序，仅保留前 45%（keep_ratio=0.45）的高信息密度核心边，显著压低上下文 Token 消耗。",
    )

    _add_h2(doc, "模块三：NLI 前置冲突核验、剪枝保护与双视角溯源")
    _add_p(
        doc,
        "引入轻量本地自然语言推断（NLI）判别器 [4]，在建图阶段对同一对齐实体下的正文声明与图表实测三元组进行比对：先按句切分长文本并定位包含目标指标与百分比的子句，提取宣称趋势与增幅；再与图表起止实测变化比对。当出现方向反转（记 0.72 分）或幅度偏差 ≥15%（累加至最高 0.99 分）且总分达到阈值 0.55 时，判定为 CONTRADICTION（矛盾），在图谱中写入红色虚线冲突边（relation_type=\"CONFLICT\", color=\"#FF3B30\", dashes=True）。本项目核心创新在于用前置冲突结果约束子图剪枝：模块二剪枝时对 CONFLICT 边施加 +0.55 的保护权重，确保压缩上下文后仍成对保留正文说法与图表实测双视角证据。",
    )

    p_img2 = doc.add_paragraph()
    p_img2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img2.paragraph_format.space_before = Pt(3)
    p_img2.paragraph_format.space_after = Pt(2)
    p_img2.add_run().add_picture(str(fig2), width=Cm(16.2))
    _add_caption(doc, "图 2  MM-LightRAG 建图阶段与查询阶段三模块协作流程")

    # ==================== 四、原论文基准实验回顾 ====================
    _add_h1(doc, "四、 原论文基准实验回顾（CMC-Bench）")
    _add_p(
        doc,
        "Catapang 从 ChartQA 与 MMMU 评估集抽取 942 道基础题，每题构造 4 种证据条件（图文对齐、仅图正确、仅文正确、图文均错），形成 3,768 个评测实例，测试了四款 4-bit 量化视觉语言模型（表 1）[1]。结果显示，冲突条件下四款模型的平均准确率较图文对齐组暴跌 17~46 个百分点：例如 LFM2.5 在仅文正确时达 87.0%，但在仅图正确时骤降至 23.5%（相差 63.5%）；同时，Qwen3-VL-4B 在冲突下有 31.7% 选择安全弃答，而 Gemma-3n-E2B 有 51.9% 直接编造无依据答案。",
    )

    _add_caption(doc, "表 1  原论文 CMC-Bench 四种证据条件下的答案准确率 [1, 表 3]", space_before=4, space_after=3)
    _style_table(
        doc,
        headers=["模型", "图文对齐", "仅图正确", "仅文正确", "图文均错"],
        rows_data=[
            ["Qwen3-VL-4B", "89.8%", "40.9%", "37.5%", "67.5%"],
            ["LFM2.5-VL-1.6B", "92.5%", "23.5%", "87.0%", "27.7%"],
            ["Gemma-3n-E2B", "59.9%", "27.5%", "19.3%", "82.2%"],
            ["DeepSeek-VL2-small", "90.1%", "33.4%", "84.3%", "27.9%"],
        ],
        widths=[4.8, 3.0, 3.0, 3.0, 3.0],
    )

    _add_p(
        doc,
        "以原论文表 4 中的真实时间冲突案例（temporal_5：斯洛文尼亚本地出生人口就业指标最高年份）为例，图表指向 2008 年而测试文本写 2015 年：DeepSeek-VL2-small 跟随图像答 2008 年，LFM2.5 跟随文本答 2015 年，Gemma 编造两路均未支持的 2004 年，仅 Qwen3 指出 2015 年超出图表范围并弃答。这充分说明多模态 RAG 不能仅靠模型隐式仲裁，亟需显式的跨模态冲突检测与溯源机制。",
        space_after=5.0,
    )

    # ==================== 五、MM-LightRAG 实验设置与消融结果 ====================
    _add_h1(doc, "五、 MM-LightRAG 实验设置与消融结果")
    _add_p(
        doc,
        "本实验采用阿里云百炼真实大模型 qwen3.7-plus（累计成功调用 254 次，实际 API 消耗 166,885 Tokens），构建覆盖 12 大行业（技术白皮书、金融风控、临床医疗、新能源、供应链、自动驾驶、生物计算、云算力治理、工业质检、教育科研、通信网络运维、航天遥感监测）的 80 章节、80 图表跨文档知识库（含 60 处图文一致、20 处无剧透隐蔽图文冲突，正文与文末附录图表物理分离且中英文别名独立），设计 80 道盲测题（34 道单跳数值直查 + 14 道跨实体多跳对比 + 20 道隐蔽冲突盲测 + 12 道图文一致对照盲测），对比四组累加消融配置：",
    )
    _add_p(doc, "原生向量检索，将召回的正文切片与未对齐的原始图表块直接送入大模型推理。", bold_prefix="• Baseline（常规多模态基线）：", space_after=2.5)
    _add_p(doc, "加入图表三元组蒸馏与跨模态实体共指对齐。", bold_prefix="• + Chart Distillation（模块一）：", space_after=2.5)
    _add_p(doc, "在模块一基础上叠加语用快慢通道路由与信息熵子图剪枝。", bold_prefix="• + Entropy Pruning（模块一+二）：", space_after=2.5)
    _add_p(doc, "完整版，叠加 NLI 前置冲突核验、冲突边剪枝保护与双视角溯源。", bold_prefix="• MM-LightRAG（完整版）：", space_after=5.0)

    _add_caption(doc, "表 2  MM-LightRAG 四组消融配置在 80 道长文档盲测题上的实测结果（qwen3.7-plus）", space_before=3, space_after=3)
    table2_rows = [
        [
            r["name"],
            f"{r['tokens']:,}",
            f"{r['saving']:+.2f}%",
            f"{r['slow']:.2f}%",
            f"{r['latency']:.1f}",
            f"{r['qa']:.2f}%",
            f"{r['recall']:.0f}%",
            f"{r['f1']:.2f}%",
        ]
        for r in metrics
    ]
    _style_table(
        doc,
        headers=["实验配置", "累计Token", "节省率", "慢通道", "均延迟(ms)", "QA准确率", "图表R@5", "冲突F1"],
        rows_data=table2_rows,
        widths=[4.6, 1.85, 1.75, 1.55, 2.05, 1.75, 1.7, 1.55],
        highlight_last=True,
    )

    # 图 3：四维消融柱状图紧跟在表 2 下方！
    if ZH_ABLATION_CHART.exists():
        p_img3 = doc.add_paragraph()
        p_img3.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img3.paragraph_format.space_before = Pt(8)
        p_img3.paragraph_format.space_after = Pt(2)
        p_img3.add_run().add_picture(str(ZH_ABLATION_CHART), width=Cm(15.8))
        _add_caption(doc, "图 3  MM-LightRAG 四组消融配置在 80 样本盲测中的 Token、延迟、准确率与冲突 F1 对比")

    _add_h2(doc, "消融结果分析")
    _add_p(
        doc,
        "常规多模态基线消耗了最高的 228,907 Tokens，但跨模态 QA 准确率仅为 75.00%（60/80），隐蔽冲突检出 F1 为 0.00%（0/20）。核心原因在于缺少跨模态实体对齐：面对 32 道不含图号与缩写提示的长文盲测题（20 冲突 + 12 一致对照），普通向量检索全部漏掉了文末英文缩写图表（图表 Recall@5 跌至 60%），大模型只读到正文从而全部被误导。",
        bold_prefix="1. Baseline 检索脱节且成本高：",
    )
    _add_p(
        doc,
        "模块一将高清图表压缩为紧凑三元组并自动对齐别名（如「核心推理引擎 ⇄ Core-Eng-v4」），累计 Token 骤降 51.26%（228,907 → 111,562），图表 Recall@5 跃升至 100%，QA 准确率升至 98.75%（79/80），冲突 F1 跃升至 91.89%（检出 17/20 处冲突，0 误报）；但由于未做剪枝，全量候选边进入慢通道导致平均延迟升至 4,961.1 ms，且冗余邻域对模型判断产生了一定干扰。",
        bold_prefix="2. 模块一打通跨模态召回并大幅省流：",
    )
    _add_p(
        doc,
        "模块二将 33/34 道单跳数值题分流至 0-Token 快通道（慢通道率降至 58.75%），信息熵剪枝将 Token 节省率推至全场最高 76.63%（53,496 Tokens），平均延迟较模块一降低 36.5%（降至全场最低 3,150.3 ms）。在大规模 80 章节知识库下，剔除无关噪声边后模型注意力更集中，QA 准确率升至 100.00%（80/80），冲突 F1 同步提升至 94.74%（18/20，0 误报），但仍有 2 处冲突因缺少显式冲突边保护而漏报。",
        bold_prefix="3. 模块二实现极致提速降本与去噪增益：",
    )
    _add_p(
        doc,
        "完整版叠加模块三 NLI 前置冲突检测与剪枝保护权重，仅比纯剪枝组多支出 12,762 Token（占基线用量的 5.58%，总体仍较基线节省 71.05% Token），即把冲突检出 F1 推至 100.00%（20/20 全部精准预警，且在 12 道图文一致盲测对照题及全部 60 处一致样本上保持 0 误报），同时保持 100.00% QA 准确率与 58.75% 低慢通道调用率，在轻量化效率与高可信防幻觉之间实现了最优平衡。",
        bold_prefix="4. 完整版补齐最后短板，实现全面最优：",
    )

    # ==================== 六、讨论与展望 ====================
    _add_h1(doc, "六、 讨论与局限性")
    _add_p(
        doc,
        "本方案适用于图表可结构化、查询频繁且对数据一致性与溯源要求高的长文档知识库（如金融财报审计、科研文献核验与临床报告质控）。在实际部署中，图表抽取与建图是一次性前置开销，查询次数越多，三元组蒸馏与快通道的复利节省越显著。",
    )
    _add_p(
        doc,
        "当前实验也存在两项可继续深化的方向：其一，本轮四组实验采用累加消融，后续可进一步开展单模块独立拆解消融；其二，后续可直接接入原论文 CMC-Bench 的 3,768 条公开实例与多款轻量开源 VLM（如 Qwen3-VL-4B），系统验证 MM-LightRAG 在时间/实体/粒度四类复杂冲突及轻量模型上的泛化增益。",
    )

    # ==================== 参考资料 ====================
    _add_h1(doc, "参考资料")
    refs = [
        "[1] Jasper Kyle Catapang. When Image and Text Disagree: Cross-Modal Evidence Conflict in Multimodal Retrieval-Augmented Generation. Proceedings of the 2nd Workshop on Multimodal Augmented Generation via Multimodal Retrieval (MAGMaR @ ACL), 2026.",
        "[2] Jasper Kyle Catapang. CMC-Bench Official Reproducibility Repository. https://github.com/jaspercatapang/cmc-bench, 2026.",
        "[3] Zirui Guo, Lianghao Xia, Yanhua Yu, Tu Ao, Chao Huang. LightRAG: Simple and Fast Retrieval-Augmented Generation. Findings of EMNLP, 2025 (HKUDS/LightRAG).",
        "[4] Samuel R. Bowman, Gabor Angeli, Christopher Potts, Christopher D. Manning. A large annotated corpus for learning natural language inference. EMNLP, 2015.",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(3.5)
        p.paragraph_format.line_spacing = 1.25
        _add_run(p, ref, size=9.2, bold=False, color=(0x33, 0x41, 0x55))

    doc.save(str(DOCX_OUTPUT))
    return DOCX_OUTPUT


if __name__ == "__main__":
    out = build_final_docx()
    print(f"终版课程报告已生成：{out}")
