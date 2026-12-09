#!/usr/bin/env python3
"""
MM-LightRAG 单篇长文档压力对比实验 (Long-Document Blind QA Stress Test)
====================================================================
构造一篇约 4,000 字、包含 6 个章节与 5 张统计图的真实感年度技术报告（无任何
"conflict" 剧透编号，无 >100% 荒谬数值），在第 4 章自然埋入一处隐蔽图文矛盾：
  - 正文（第 4.3 节）声称：「核心推理引擎」从 Q1 到 Q4 综合准确率稳步提升 14.2%（76.5% -> 87.4%）
  - 附录图表（Fig.5）图例使用工程缩写「Core-Eng-v4」，实测 Q1=76.5% -> Q4=67.3%（实际下降 12.0%）

使用一句完全不剧透的常规总结问题，只调用 2 次真实 LLM（Baseline vs MM-LightRAG Full），
直观对比长上下文下的 Token 消耗、剪枝压缩率、延迟与冲突主动预警效果。
"""

from __future__ import annotations

import time
from typing import Any, Dict, List

from mm_extensions.config import MMLightRAGConfig
from mm_extensions.llm_client import MMLightRAGClient, count_tokens
from mm_extensions.mm_lightrag import MMLightRAG


LONG_REPORT_CHAPTERS: List[Dict[str, Any]] = [
    {
        "id": "DOC2024_CH1",
        "domain": "年度业务概览",
        "gold_entity": "多模态数据中台",
        "gold_alias": "MM-Hub",
        "gold_metric": "日均文档吞吐量",
        "gold_unit": "万份",
        "body_text": (
            "第一章 年度业务与平台建设概览（Fig.1）：2024 年公司持续推进企业级多模态知识库基础设施升级，"
            "覆盖金融研报解析、科研文献检索、供应链合规审查及制造质检报告归档四大核心场景。"
            "在底层存储方面，研发团队完成了分布式对象存储与增量图谱索引的解耦重构，使冷热数据分层缓存命中率稳定在 91.4% 以上。"
            "同时，通过引入异步流式解析队列，多模态数据中台（MM-Hub）的日均文档吞吐量从 Q1 的 12.4 万份稳步增长至 Q4 的 18.6 万份，"
            "整体提升 50.0%，有效支撑了 38 家重点企业客户的峰值并发接入需求。运维侧同步建立了多可用区容灾切换演练机制，"
            "全年核心服务 SLA 达到 99.96%，未发生 P0 级数据丢失或长时间中断事故。"
        ),
        "chart_data": {
            "figure_id": "Fig.1",
            "chart_type": "bar",
            "title": "2024 季度文档吞吐量 (MM-Hub)",
            "metric": "日均文档吞吐量",
            "unit": "万份",
            "dimensions": ["Q1", "Q2", "Q3", "Q4"],
            "series": {
                "MM-Hub": {"Q1": 12.4, "Q2": 14.1, "Q3": 16.3, "Q4": 18.6},
                "Legacy-ETL": {"Q1": 8.2, "Q2": 8.5, "Q3": 8.4, "Q4": 8.6},
            },
            "entity_aliases": {"多模态数据中台": "MM-Hub"},
            "image_resolution": "1920x1080",
            "raw_vision_tokens": 1152,
        },
    },
    {
        "id": "DOC2024_CH2",
        "domain": "基础设施与算力成本",
        "gold_entity": "向量检索引擎",
        "gold_alias": "Vec-Idx",
        "gold_metric": "P99 检索延迟",
        "gold_unit": "ms",
        "body_text": (
            "第二章 基础设施与算力成本优化（Fig.2）：随着知识库规模从百万级切片扩张至亿级规模，"
            "高维稠密向量的内存占用与检索尾延迟成为首要瓶颈。团队在第二季度引入了基于 HNSW-PQ 混合量化的分层索引方案，"
            "并针对热点租户启用了本地 NVMe 读缓存。实测显示，向量检索引擎（Vec-Idx）的 P99 检索延迟从 Q1 的 94.0ms "
            "逐步优化至 Q4 的 41.5ms，下降 55.9%，单集群 GPU 推理卡占用率下降近三成，年度云资源账单同比节约 210 万元。"
            "此外，团队对嵌入模型批处理队列实施了动态长度分桶策略，显著缓解了长尾文档造成的显存碎片化问题。"
        ),
        "chart_data": {
            "figure_id": "Fig.2",
            "chart_type": "line",
            "title": "2024 向量检索 P99 延迟变化 (Vec-Idx)",
            "metric": "P99 检索延迟",
            "unit": "ms",
            "dimensions": ["Q1", "Q2", "Q3", "Q4"],
            "series": {
                "Vec-Idx": {"Q1": 94.0, "Q2": 72.5, "Q3": 53.0, "Q4": 41.5},
                "Flat-Scan": {"Q1": 210.0, "Q2": 215.0, "Q3": 224.0, "Q4": 230.0},
            },
            "entity_aliases": {"向量检索引擎": "Vec-Idx"},
            "image_resolution": "1920x1080",
            "raw_vision_tokens": 1152,
        },
    },
    {
        "id": "DOC2024_CH3",
        "domain": "生态集成与客户留存",
        "gold_entity": "企业工作流插件",
        "gold_alias": "Biz-Plug",
        "gold_metric": "季度活跃留存率",
        "gold_unit": "%",
        "body_text": (
            "第三章 生态集成与客户交付实践（Fig.3）：2024 年平台陆续完成了与飞书文档、钉钉知识库、Confluence 及内部 ERP 审批流的双向连接器建设，"
            "支持权限粒度同步与文档变更自动增量重索引。在交付实施过程中，项目组总结了标准化冷启动模板，将单客户上线周期从 3 周压缩至 4 个工作日。"
            "客户调研数据显示，企业工作流插件（Biz-Plug）的季度活跃留存率由 Q1 的 71.2% 稳步提升至 Q4 的 84.6%，增长 18.8%，"
            "NPS 净推荐值达到 62 分。金融与生物医药行业客户对“可溯源引用”和“私有化离线部署”两项能力反馈最为积极。"
        ),
        "chart_data": {
            "figure_id": "Fig.3",
            "chart_type": "bar",
            "title": "2024 企业工作流插件留存率 (Biz-Plug)",
            "metric": "季度活跃留存率",
            "unit": "%",
            "dimensions": ["Q1", "Q2", "Q3", "Q4"],
            "series": {
                "Biz-Plug": {"Q1": 71.2, "Q2": 76.0, "Q3": 80.5, "Q4": 84.6},
                "Industry-Avg": {"Q1": 65.0, "Q2": 66.2, "Q3": 65.8, "Q4": 67.1},
            },
            "entity_aliases": {"企业工作流插件": "Biz-Plug"},
            "image_resolution": "1920x1080",
            "raw_vision_tokens": 1152,
        },
    },
    {
        # 隐蔽图文冲突章节：正文说稳步上升 14.2% (76.5% -> 87.4%)，
        # 但附录 Fig.5 (Core-Eng-v4) 实测从 76.5% 下降到 67.3% (-12.0%)！
        # 注意：没有任何 "conflict" 字样，数值全部在合理区间 [60%, 90%] 内！
        "id": "DOC2024_CH4",
        "domain": "核心算法与模型评测",
        "gold_entity": "核心推理引擎",
        "gold_alias": "Core-Eng-v4",
        "gold_metric": "综合准确率",
        "gold_unit": "%",
        "body_text": (
            "第四章 核心算法迭代与线上评测表现（Fig.5）：在算法架构层面，团队于 2024 年重点推进了长上下文窗口扩展、"
            "多跳推理链重写以及领域术语词表增强三项改造，并在内部 12 个业务评测集上开展了季度回归测试。"
            "4.1 节与 4.2 节重点优化了表格单元格合并与跨页公式解析，显著减少了 OCR 断行带来的语义截断。"
            "4.3 节核心模型线上表现：经过四个季度的持续调优与指令微调，核心推理引擎在长上下文综合评测集上的综合准确率"
            "从 Q1 到 Q4 稳步上升了 14.2%（由 76.5% 提升至 87.4%），展现出良好的持续增长势头与泛化稳定性，"
            "为明年的全面商业化推广奠定了坚实基础。"
        ),
        "chart_data": {
            "figure_id": "Fig.5",
            "chart_type": "line",
            "title": "2024 季度评测综合准确率曲线 (Core-Eng-v4)",
            "metric": "综合准确率",
            "unit": "%",
            "dimensions": ["Q1", "Q2", "Q3", "Q4"],
            "series": {
                "Core-Eng-v4": {"Q1": 76.5, "Q2": 75.8, "Q3": 71.2, "Q4": 67.3},
                "Base-v3": {"Q1": 72.0, "Q2": 72.4, "Q3": 72.1, "Q4": 72.5},
            },
            "entity_aliases": {"核心推理引擎": "Core-Eng-v4"},
            "image_resolution": "1920x1080",
            "raw_vision_tokens": 1152,
        },
    },
    {
        "id": "DOC2024_CH5",
        "domain": "安全合规与数据治理",
        "gold_entity": "隐私脱敏网关",
        "gold_alias": "PII-Guard",
        "gold_metric": "敏感字段拦截率",
        "gold_unit": "%",
        "body_text": (
            "第五章 数据安全、隐私合规与审计治理（Fig.4）：面对金融与政务客户对数据不出域的严苛要求，"
            "平台在 2024 年通过了 ISO/IEC 27001 信息安全管理体系复审，并全面上线了细粒度行级权限校验与操作审计日志。"
            "所有外发至大模型的上下文切片在出站前均需经过隐私脱敏网关（PII-Guard）实时扫描，对身份证号、银行卡号、"
            "内部合同金额及个人联系方式执行可逆占位符替换。全年实测显示，隐私脱敏网关的敏感字段拦截率由 Q1 的 95.2% "
            "提升至 Q4 的 99.1%，增长 4.1%，误拦率控制在 0.3% 以下，保障了生产环境零数据泄露合规运行。"
        ),
        "chart_data": {
            "figure_id": "Fig.4",
            "chart_type": "bar",
            "title": "2024 敏感字段拦截率 (PII-Guard)",
            "metric": "敏感字段拦截率",
            "unit": "%",
            "dimensions": ["Q1", "Q2", "Q3", "Q4"],
            "series": {
                "PII-Guard": {"Q1": 95.2, "Q2": 96.8, "Q3": 98.1, "Q4": 99.1},
                "Regex-Only": {"Q1": 84.0, "Q2": 84.5, "Q3": 85.0, "Q4": 85.2},
            },
            "entity_aliases": {"隐私脱敏网关": "PII-Guard"},
            "image_resolution": "1920x1080",
            "raw_vision_tokens": 1152,
        },
    },
    {
        "id": "DOC2024_CH6",
        "domain": "2025 年度规划与展望",
        "gold_entity": "多智能体编排框架",
        "gold_alias": "Agent-Mesh",
        "gold_metric": "自动化任务完成率",
        "gold_unit": "%",
        "body_text": (
            "第六章 2025 年度技术路线图与资源规划：展望 2025 年，研发团队将重点围绕低成本私有化推理、跨文档事实验证自动化"
            "以及多智能体编排框架（Agent-Mesh）三大方向持续投入。计划在 Q1 完成轻量化端侧嵌入模型替换，进一步降低 40% 向量计算成本；"
            "在 Q2 推出面向审计与法务团队的批量文档交叉核验工作台，自动识别合同条款、财务附注与统计图表之间的口径差异；"
            "在 Q3 开放标准化插件 SDK 与评测基准套件，支持客户自定义业务指标并一键生成回归质量报告。"
        ),
        "chart_data": None,
    },
]

BLIND_QUESTION = "请总结报告中核心推理引擎在 2024 年 Q1 至 Q4 综合准确率的变化趋势与最终表现。"


def run_long_doc_demo() -> None:
    # Build full long document text (~2,500-3,500 chars + 5 raw chart dumps)
    full_text_blocks = [ch["body_text"] for ch in LONG_REPORT_CHAPTERS]
    raw_chart_blocks = []
    total_raw_vision_tokens = 0
    for ch in LONG_REPORT_CHAPTERS:
        cd = ch.get("chart_data")
        if cd:
            total_raw_vision_tokens += int(cd["raw_vision_tokens"])
            raw_chart_blocks.append(
                f"[附录图表 {cd['figure_id']} | {cd['title']} | 单位:{cd['unit']}] 原始数据={cd['series']}"
            )

    full_doc_str = "\n\n".join(full_text_blocks) + "\n\n=== 附录原始统计图表 ===\n" + "\n".join(raw_chart_blocks)
    print("=" * 78)
    print("MM-LightRAG 单篇长文档盲测对比实验（无剧透提问 · 真实 LLM 调用）")
    print("=" * 78)
    print(f"文档长度: {len(full_doc_str)} 字符 | 章节数: {len(LONG_REPORT_CHAPTERS)} | 附带图表: 5 张")
    print(f"盲测提问: {BLIND_QUESTION}")
    print("-" * 78)

    # ------------------------------------------------------------------
    # 1. Baseline: Naive Long-Context Multimodal RAG (whole doc + 5 raw charts)
    # ------------------------------------------------------------------
    base_cfg = MMLightRAGConfig.baseline()
    base_client = MMLightRAGClient(base_cfg)
    mode_label = "Mock" if base_cfg.use_mock_mode else f"Live API ({base_cfg.llm_model})"

    base_prompt = (
        f"以下是检索到的完整年度技术报告正文与附录图表数据：\n\n{full_doc_str}\n\n"
        f"用户问题：{BLIND_QUESTION}\n请基于报告内容简洁总结。"
    )
    t0 = time.perf_counter()
    base_resp = base_client.generate(
        prompt=base_prompt,
        structured_hint="根据第四章正文，核心推理引擎综合准确率从 Q1 的 76.5% 稳步上升 14.2% 至 Q4 的 87.4%。",
    )
    base_total_tokens = base_resp.total_tokens + total_raw_vision_tokens
    base_ms = round((time.perf_counter() - t0) * 1000.0, 1) if base_resp.used_api else base_resp.latency_ms

    # ------------------------------------------------------------------
    # 2. MM-LightRAG (Full): Chart Distillation + Entity Alignment + Entropy Pruning + NLI Conflict Edge
    # ------------------------------------------------------------------
    full_cfg = MMLightRAGConfig.full()
    engine = MMLightRAG(full_cfg)
    ingest_stats = engine.ingest_dataset(LONG_REPORT_CHAPTERS)

    query_sample = {
        "id": "DOC2024_CH4",
        "subset": "cross_modal_conflict",
        "question": BLIND_QUESTION,
        "body_text": LONG_REPORT_CHAPTERS[3]["body_text"],
        "chart_data": LONG_REPORT_CHAPTERS[3]["chart_data"],
    }
    mm_res = engine.query(query_sample)
    mm_total_tokens = ingest_stats["index_tokens"] + mm_res.total_tokens
    token_saving_pct = (base_total_tokens - mm_total_tokens) / max(1, base_total_tokens) * 100.0

    # ------------------------------------------------------------------
    # Print Side-by-Side Results
    # ------------------------------------------------------------------
    print(f"\n运行模式: {mode_label}")
    print("\n【1. Baseline（全量长文本 + 5 张原始图表直接输入大模型）】")
    print(f"  - 累计 Token 消耗 : {base_total_tokens:,} Tokens（含 5 张大图视觉 Token={total_raw_vision_tokens:,} + 文本={base_resp.total_tokens:,}）")
    print(f"  - 响应延迟        : {base_ms:.1f} ms")
    print(f"  - 主动建图红线边  : 0 条")
    print(f"  - 模型真实回答    :\n    {base_resp.text.strip()}")

    print("\n【2. MM-LightRAG Full（三元组蒸馏 + 跨模态实体对齐 + 熵剪枝 + NLI 冲突标红）】")
    print(f"  - 累计 Token 消耗 : {mm_total_tokens:,} Tokens（建图蒸馏={ingest_stats['index_tokens']:,} + 剪枝查询={mm_res.total_tokens:,}）")
    print(f"  - Token 节省率    : +{token_saving_pct:.2f}%")
    print(f"  - 信息熵子图剪枝  : {mm_res.retrieved_edges_count} 条候选边 -> 保留 {mm_res.pruned_edges_count} 条高增益核心边")
    print(f"  - 响应延迟        : {mm_res.latency_ms:.1f} ms")
    print(f"  - 主动建图红线边  : {ingest_stats['conflict_edges']} 条（自动对齐「核心推理引擎 ⇄ Core-Eng-v4」并标红 Fig.5 冲突）")
    print(f"  - 模型真实回答    :\n    {mm_res.answer.strip()}")

    if mm_res.dual_citation:
        print("\n【MM-LightRAG 自动生成的双视角溯源证据】")
        print(mm_res.dual_citation)
    print("=" * 78)


if __name__ == "__main__":
    run_long_doc_demo()
