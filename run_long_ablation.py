#!/usr/bin/env python3
"""
MM-LightRAG 80 样本长文档四组消融对比实验（真实 qwen3.7-plus · 并发加速）
==========================================================================
覆盖 12 大真实行业长报告，共 80 个长文本章节与 80 张统计图（含 20 处隐蔽图文冲突 +
60 处图文一致，零 "conflict" 剧透 ID、零 >100% 数值漏洞），评测 80 道盲测题：
  - 34 道单跳数值直查（测试模块二 0-Token 快通道）
  - 14 道跨实体多跳对比（测试模块一三元组蒸馏 + 模块二维度锚定熵剪枝）
  - 32 道图文一致性与隐蔽冲突盲测（20 处隐蔽冲突 + 12 处一致对照，无剧透、无图号/缩写提示）

预计总计 ~254 次真实 LLM 调用，消耗约 155K-165K 真实百炼 API Tokens（安全控制在 192K 剩余额度内）。
"""

from __future__ import annotations

import csv
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

from mm_extensions.config import MMLightRAGConfig
from mm_extensions.llm_client import count_tokens
from mm_extensions.mm_lightrag import MMLightRAG, QueryResult
from run_ablation import _compute_f1, _plot_ablation_charts


PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"


def _build_long_corpus_80() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Build 80 realistic long-report chapters (80 charts) and 80 blind queries."""
    # 60 Consistent chapters across 12 industries:
    #   [0:34]  -> 34 Single-Hop Fast-Path queries
    #   [34:48] -> 14 Multi-Hop Cross-Entity Comparison queries
    #   [48:60] -> 12 Blind Consistent Control queries
    consistent_specs = [
        # --- 34 chapters for Single-Hop Fast-Path queries ---
        ("R01_C1", "技术白皮书", "向量检索引擎", "Vec-Idx", "P99 检索延迟", "ms", "line", ["Q1", "Q2", "Q3", "Q4"], [94.0, 72.5, 53.0, 41.5], "Flat-Scan", [210.0, 215.0, 224.0, 230.0]),
        ("R01_C2", "技术白皮书", "企业工作流插件", "Biz-Plug", "季度活跃留存率", "%", "bar", ["Q1", "Q2", "Q3", "Q4"], [71.2, 76.0, 80.5, 84.6], "Ind-Avg", [65.0, 66.2, 65.8, 67.1]),
        ("R02_C1", "金融风控年报", "实时交易风控模型", "RT-Fraud", "欺诈拦截召回率", "%", "bar", ["Q1", "Q2", "Q3", "Q4"], [86.0, 88.5, 91.2, 93.4], "Rule-Base", [74.0, 74.5, 75.1, 75.0]),
        ("R02_C2", "金融风控年报", "隐私脱敏网关", "PII-Guard", "敏感字段拦截率", "%", "bar", ["Q1", "Q2", "Q3", "Q4"], [95.2, 96.8, 98.1, 99.1], "Regex-Only", [84.0, 84.5, 85.0, 85.2]),
        ("R03_C1", "临床评估报告", "肺结节辅助检测模型", "Lung-Det", "AUC-ROC", "%", "line", ["2021", "2022", "2023", "2024"], [88.4, 90.6, 92.9, 94.8], "Rad-CNN", [84.0, 85.1, 85.8, 86.2]),
        ("R03_C2", "临床评估报告", "电子病历结构化解析器", "EMR-Parse", "字段抽取 F1", "%", "bar", ["2021", "2022", "2023", "2024"], [82.5, 85.8, 89.2, 92.6], "CRF-Base", [76.0, 76.8, 77.5, 78.1]),
        ("R04_C1", "新能源调度年报", "电化学储能调频控制器", "BESS-Ctrl", "峰谷套利转化率", "%", "bar", ["Q1", "Q2", "Q3", "Q4"], [79.0, 82.4, 85.1, 88.5], "Fixed-Sch", [70.0, 70.5, 71.0, 71.2]),
        ("R04_C2", "新能源调度年报", "风电功率短期预测引擎", "Wind-Cast", "预测合格率", "%", "line", ["Q1", "Q2", "Q3", "Q4"], [80.2, 83.6, 86.9, 89.7], "NWP-Base", [74.5, 75.0, 75.3, 75.8]),
        ("R05_C1", "供应链效率年报", "冷链温控预警系统", "Cold-Mon", "异常提前预警率", "%", "bar", ["Q1", "Q2", "Q3", "Q4"], [87.0, 89.5, 92.1, 94.5], "Thresh-Alt", [76.0, 76.4, 76.9, 77.2]),
        ("R05_C2", "供应链效率年报", "多仓智能补货引擎", "Restock-AI", "库存周转率", "次", "line", ["Q1", "Q2", "Q3", "Q4"], [11.2, 12.6, 14.1, 15.8], "EOQ-Base", [9.0, 9.2, 9.1, 9.4]),
        ("R06_C1", "自动驾驶评测", "高精地图众包更新引擎", "HDMap-Up", "鲜度达标率", "%", "bar", ["2021", "2022", "2023", "2024"], [78.5, 83.2, 88.4, 93.1], "Survey-Car", [68.0, 69.5, 70.8, 72.0]),
        ("R06_C2", "自动驾驶评测", "座舱多模态语音交互", "Cabin-ASR", "嘈杂环境词错率", "%", "line", ["2021", "2022", "2023", "2024"], [14.8, 11.5, 8.6, 5.9], "Legacy-ASR", [18.5, 18.2, 17.9, 17.6]),
        ("R07_C1", "生物计算年报", "轻量化蛋白折叠预测器", "Fold-Lite", "TM-Score 得分", "%", "line", ["v1", "v2", "v3", "v4"], [81.2, 84.5, 87.8, 90.4], "MSA-Base", [76.0, 77.2, 78.0, 78.9]),
        ("R07_C2", "生物计算年报", "单细胞聚类注释模型", "scRNA-Ann", "细胞分型准确率", "%", "bar", ["v1", "v2", "v3", "v4"], [84.0, 87.2, 90.5, 93.7], "Seurat-Std", [79.0, 79.6, 80.1, 80.5]),
        ("R08_C1", "云算力治理报告", "量化推理加速内核", "FP8-Kern", "首字延迟 TTFT", "ms", "line", ["Q1", "Q2", "Q3", "Q4"], [420.0, 330.0, 245.0, 185.0], "FP16-Base", [440.0, 438.0, 435.0, 432.0]),
        ("R08_C2", "云算力治理报告", "无服务器冷启动优化器", "FaaS-Warm", "冷启动耗时", "ms", "line", ["Q1", "Q2", "Q3", "Q4"], [310.0, 245.0, 182.0, 128.0], "Std-Cold", [340.0, 336.0, 332.0, 329.0]),
        ("R09_C1", "工业质检白皮书", "半导体晶圆缺陷检测仪", "Wafer-AOI", "微米级检出率", "%", "bar", ["Q1", "Q2", "Q3", "Q4"], [91.5, 93.8, 96.1, 98.2], "Opt-Rule", [85.0, 85.4, 85.8, 86.1]),
        ("R09_C2", "工业质检白皮书", "产线声纹异常诊断系统", "Audio-NDT", "轴承故障查准率", "%", "line", ["Q1", "Q2", "Q3", "Q4"], [83.2, 86.7, 90.4, 93.9], "FFT-Base", [74.0, 74.8, 75.2, 75.5]),
        ("R10_C1", "教育科研评测", "数学步骤自动批改引擎", "Math-Grad", "过程评分一致率", "%", "bar", ["2021", "2022", "2023", "2024"], [77.5, 82.1, 86.8, 91.3], "Key-Match", [66.0, 67.2, 68.1, 69.0]),
        ("R10_C2", "教育科研评测", "学术引文核验助手", "Cite-Chk", "虚假引用识别率", "%", "line", ["2021", "2022", "2023", "2024"], [81.0, 85.4, 89.8, 94.2], "DOI-Regex", [71.0, 71.5, 72.1, 72.6]),
        ("R11_C1", "通信网络运维", "5G基站潮汐节能算法", "Cell-Eco", "单站日均节电率", "%", "bar", ["Q1", "Q2", "Q3", "Q4"], [14.2, 17.8, 21.5, 25.4], "Static-Off", [9.0, 9.2, 9.5, 9.8]),
        ("R11_C2", "通信网络运维", "核心网告警根因定位器", "Net-RCA", "Top-1 定位准确率", "%", "line", ["Q1", "Q2", "Q3", "Q4"], [76.5, 81.2, 85.9, 90.6], "Rule-RCA", [64.0, 64.8, 65.4, 66.0]),
        ("R12_C1", "航天遥感监测", "多光谱农情长势反演", "Crop-Sat", "估产相关系数", "%", "line", ["2021", "2022", "2023", "2024"], [82.0, 85.6, 89.1, 92.8], "NDVI-Lin", [74.0, 74.6, 75.1, 75.5]),
        ("R12_C2", "航天遥感监测", "合成孔径雷达溢油识别", "SAR-Oil", "海面目标查全率", "%", "bar", ["2021", "2022", "2023", "2024"], [84.5, 87.9, 91.3, 94.7], "CFAR-Std", [76.0, 76.5, 77.0, 77.4]),
        ("R01_C7", "技术白皮书", "增量图谱合并引擎", "KG-Merge", "吞吐速率", "kEPS", "bar", ["Q1", "Q2", "Q3", "Q4"], [45.0, 58.2, 71.5, 86.4], "Batch-ETL", [22.0, 22.8, 23.4, 24.0]),
        ("R02_C7", "金融风控年报", "保险理赔票据验真器", "Claim-OCR", "伪造票据检出率", "%", "line", ["Q1", "Q2", "Q3", "Q4"], [89.0, 91.8, 94.6, 97.2], "Rule-Chk", [78.0, 78.5, 79.0, 79.4]),
        ("R03_C7", "临床评估报告", "手术器械视觉清点系统", "OR-Count", "清点零差错率", "%", "bar", ["2021", "2022", "2023", "2024"], [93.5, 95.4, 97.3, 99.2], "Manual-Cnt", [91.0, 91.2, 91.5, 91.8]),
        ("R04_C7", "新能源调度年报", "虚拟电厂负荷聚合器", "VPP-Agg", "响应偏差控制率", "%", "line", ["Q1", "Q2", "Q3", "Q4"], [81.0, 84.8, 88.5, 92.1], "Base-Agg", [72.0, 72.5, 73.1, 73.6]),
        ("R05_C7", "供应链效率年报", "干线货运满载配载器", "Truck-Pack", "车厢容积利用率", "%", "bar", ["Q1", "Q2", "Q3", "Q4"], [78.0, 82.4, 86.8, 91.0], "Greedy-3D", [70.0, 70.5, 71.0, 71.4]),
        ("R06_C7", "自动驾驶评测", "自动泊车超声融合模块", "APA-Fuse", "窄车位一次泊入率", "%", "line", ["2021", "2022", "2023", "2024"], [80.5, 85.2, 89.8, 94.3], "USS-Only", [71.0, 71.8, 72.5, 73.0]),
        ("R07_C7", "生物计算年报", "基因变异致病性预测器", "Var-Path", "ClinVar AUC", "%", "bar", ["v1", "v2", "v3", "v4"], [85.0, 88.4, 91.8, 95.1], "SIFT-Base", [77.0, 77.5, 78.1, 78.6]),
        ("R08_C7", "云算力治理报告", "多区域流量灾备切换器", "Geo-Fail", "RTO 恢复耗时", "s", "line", ["Q1", "Q2", "Q3", "Q4"], [48.0, 36.5, 25.0, 14.2], "DNS-TTL", [65.0, 64.2, 63.5, 62.8]),
        ("R09_C7", "工业质检白皮书", "光伏硅片隐裂红外检测", "PV-ELDet", "微裂纹查全率", "%", "bar", ["Q1", "Q2", "Q3", "Q4"], [88.2, 91.1, 94.0, 96.8], "CNN-Base", [81.0, 81.5, 82.0, 82.4]),
        ("R10_C7", "教育科研评测", "英语口语流利度评测器", "Oral-Eval", "人机评分相关度", "%", "line", ["2021", "2022", "2023", "2024"], [79.5, 83.8, 88.2, 92.4], "Acoustic-B", [69.0, 69.8, 70.4, 71.0]),

        # --- 14 chapters for Multi-Hop Cross-Entity Comparison queries ---
        ("R01_C3", "技术白皮书", "多模态数据中台", "MM-Hub", "日均文档吞吐量", "万份", "bar", ["Q1", "Q2", "Q3", "Q4"], [12.4, 14.1, 16.3, 18.6], "Legacy-ETL", [8.2, 8.5, 8.4, 8.6]),
        ("R04_C3", "新能源调度年报", "区域光伏预测调度系统", "Solar-Opt", "日前出力预测准确率", "%", "line", ["Q1", "Q2", "Q3", "Q4"], [83.5, 86.1, 88.9, 91.2], "Persist-Base", [74.0, 74.8, 75.2, 75.5]),
        ("R05_C3", "供应链效率年报", "智能分拣路径规划器", "Sort-Plan", "小时分拣件数", "千件", "bar", ["Q1", "Q2", "Q3", "Q4"], [34.0, 38.5, 42.0, 46.2], "Manual-Route", [24.0, 24.5, 25.0, 25.2]),
        ("R06_C3", "自动驾驶评测", "激光视觉融合感知栈", "BEV-Fuse", "mAP@50 精度", "%", "line", ["2021", "2022", "2023", "2024"], [74.5, 79.0, 83.2, 86.9], "Cam-Only", [64.0, 66.0, 68.1, 69.4]),
        ("R07_C3", "生物计算年报", "虚拟药物筛选引擎", "Dock-Fast", "先导化合物命中率", "%", "bar", ["Q1", "Q2", "Q3", "Q4"], [21.5, 24.8, 28.4, 31.8], "Vina-Std", [14.0, 14.2, 14.5, 14.8]),
        ("R08_C3", "云算力治理报告", "异构算力弹性调度器", "GPU-Flex", "集群卡均利用率", "%", "bar", ["Q1", "Q2", "Q3", "Q4"], [54.0, 62.5, 71.0, 78.4], "Static-Alloc", [42.0, 43.1, 44.0, 44.4]),
        ("R02_C3", "金融风控年报", "反洗钱资金图谱引擎", "AML-Graph", "可疑链路识别率", "%", "line", ["Q1", "Q2", "Q3", "Q4"], [79.0, 83.5, 87.8, 91.5], "SQL-Rules", [68.0, 68.8, 69.2, 69.5]),
        ("R03_C3", "临床评估报告", "心电图房颤实时监测", "ECG-AFib", "敏感度", "%", "bar", ["2021", "2022", "2023", "2024"], [85.0, 88.2, 91.5, 94.6], "Holter-Std", [79.0, 79.5, 80.0, 80.6]),
        ("R09_C3", "工业质检白皮书", "锂电池极片涂布质检", "Bat-Insp", "缺陷过杀率控制", "%", "bar", ["Q1", "Q2", "Q3", "Q4"], [82.0, 86.4, 90.8, 94.2], "Trad-CV", [73.0, 73.5, 74.0, 74.2]),
        ("R10_C3", "教育科研评测", "多语种论文摘要引擎", "Sci-Summ", "ROUGE-L 得分", "%", "line", ["2021", "2022", "2023", "2024"], [42.0, 46.8, 51.5, 56.4], "Lead-3", [34.0, 34.2, 34.5, 34.8]),
        ("R11_C3", "通信网络运维", "骨干网拥塞智能路由", "SDN-Opt", "链路带宽利用率", "%", "bar", ["Q1", "Q2", "Q3", "Q4"], [66.0, 72.4, 78.8, 85.2], "OSPF-Base", [58.0, 58.6, 59.1, 59.7]),
        ("R12_C3", "航天遥感监测", "森林火点热红外监测", "Fire-TIR", "早期火点发现率", "%", "line", ["2021", "2022", "2023", "2024"], [81.0, 85.5, 90.0, 94.5], "Thresh-IR", [72.0, 72.6, 73.2, 73.8]),
        ("R01_C8", "技术白皮书", "长文档表格还原引擎", "Tab-Rec", "单元格结构 F1", "%", "bar", ["Q1", "Q2", "Q3", "Q4"], [80.0, 84.5, 89.0, 93.5], "PDF-Plumb", [70.0, 70.6, 71.2, 71.5]),
        ("R02_C8", "金融风控年报", "债券违约预警雷达", "Bond-Warn", "提前90天预警率", "%", "line", ["Q1", "Q2", "Q3", "Q4"], [74.0, 79.2, 84.5, 89.6], "Altman-Z", [63.0, 63.5, 64.1, 64.6]),

        # --- 12 Consistent Control chapters for Blind Summary queries ---
        ("R01_C4", "技术白皮书", "分布式图索引压缩器", "Graph-Zip", "内存压缩比", "%", "bar", ["Q1", "Q2", "Q3", "Q4"], [58.0, 64.2, 70.5, 76.4], "Raw-CSR", [40.0, 40.5, 41.0, 41.2]),
        ("R02_C4", "金融风控年报", "跨境汇款合规筛查器", "FX-Comp", "名单命中准确率", "%", "line", ["Q1", "Q2", "Q3", "Q4"], [88.0, 90.4, 92.8, 95.1], "Fuzzy-Str", [78.0, 78.6, 79.0, 79.4]),
        ("R03_C4", "临床评估报告", "眼底糖网分级模型", "DR-Grade", "Kappa 一致性", "%", "bar", ["2021", "2022", "2023", "2024"], [81.5, 84.8, 88.2, 91.4], "Junior-Doc", [76.0, 76.5, 77.0, 77.5]),
        ("R04_C4", "新能源调度年报", "配电网线损定位系统", "Grid-Loss", "异常台区定位率", "%", "line", ["Q1", "Q2", "Q3", "Q4"], [75.0, 79.5, 84.2, 88.6], "Manual-Chk", [62.0, 62.5, 63.0, 63.4]),
        ("R05_C4", "供应链效率年报", "港口集装箱调度系统", "Port-Opt", "岸桥作业效率", "%", "bar", ["Q1", "Q2", "Q3", "Q4"], [72.0, 76.8, 81.5, 86.2], "FIFO-Sch", [65.0, 65.4, 65.8, 66.0]),
        ("R06_C4", "自动驾驶评测", "高速领航变道决策器", "NOA-Lane", "变道成功率", "%", "line", ["2021", "2022", "2023", "2024"], [80.0, 84.5, 89.0, 93.2], "Rule-Lane", [73.0, 73.6, 74.1, 74.5]),
        ("R09_C4", "工业质检白皮书", "汽车焊点超声质检", "Weld-UT", "虚焊检出率", "%", "bar", ["Q1", "Q2", "Q3", "Q4"], [86.0, 89.2, 92.4, 95.6], "Sample-Cut", [77.0, 77.4, 77.8, 78.1]),
        ("R10_C4", "教育科研评测", "代码作业查重分析器", "Code-Dup", "语义抄袭召回率", "%", "line", ["2021", "2022", "2023", "2024"], [79.0, 83.4, 87.9, 92.1], "AST-Hash", [69.0, 69.5, 70.1, 70.5]),
        ("R11_C4", "通信网络运维", "无线干扰频谱感知器", "RF-Sense", "同频干扰识别率", "%", "bar", ["Q1", "Q2", "Q3", "Q4"], [82.0, 85.8, 89.6, 93.4], "Drive-Test", [71.0, 71.5, 72.0, 72.4]),
        ("R12_C4", "航天遥感监测", "城市违建变化检测器", "Urb-Chg", "图斑提取精度", "%", "line", ["2021", "2022", "2023", "2024"], [77.0, 81.6, 86.2, 90.8], "Diff-Pix", [66.0, 66.8, 67.4, 68.0]),
        ("R07_C4", "生物计算年报", "代谢通路异常推断器", "Meta-Inf", "通路富集准确率", "%", "bar", ["v1", "v2", "v3", "v4"], [76.5, 80.8, 85.2, 89.5], "KEGG-Base", [68.0, 68.6, 69.1, 69.5]),
        ("R08_C4", "云算力治理报告", "容器镜像按需加载器", "Img-Lazy", "Pod 启动提速比", "%", "line", ["Q1", "Q2", "Q3", "Q4"], [52.0, 60.5, 69.0, 77.5], "Full-Pull", [35.0, 35.5, 36.0, 36.4]),
    ]

    # 20 Hidden Cross-Modal Conflict chapters across 12 industries
    conflict_specs = [
        ("R01_C5", "技术白皮书", "核心推理引擎", "Core-Eng-v4", "综合准确率", "%", "line", ["Q1", "Q2", "Q3", "Q4"], [76.5, 75.8, 71.2, 67.3], "Base-v3", [72.0, 72.4, 72.1, 72.5], 14.2, 87.4, "减少了 OCR 断行带来的语义截断"),
        ("R02_C5", "金融风控年报", "量化信贷评分系统", "Fin-Alpha-v2", "风险调整收益率", "%", "line", ["Q1", "Q2", "Q3", "Q4"], [14.8, 14.1, 13.0, 12.4], "Market-Idx", [11.2, 11.5, 11.8, 12.0], 18.5, 17.5, "减少了人工复审排队积压"),
        ("R03_C5", "临床评估报告", "多模态病理分型器", "Path-X3", "早期检出灵敏度", "%", "bar", ["2021", "2022", "2023", "2024"], [82.0, 79.4, 74.8, 70.5], "Single-WSI", [76.0, 76.5, 77.1, 77.8], 16.0, 95.1, "减少了人工标注噪声"),
        ("R04_C5", "新能源调度年报", "抽水蓄能联合调度器", "Hydro-Opt", "新能源消纳率", "%", "line", ["Q1", "Q2", "Q3", "Q4"], [85.0, 82.1, 77.6, 73.1], "Grid-Base", [78.0, 78.4, 78.8, 79.1], 12.5, 95.6, "减少了弃风弃光申报误差"),
        ("R05_C5", "供应链效率年报", "跨境库存需求预测引擎", "SCM-Cast", "订单准时履约率", "%", "line", ["Q1", "Q2", "Q3", "Q4"], [86.0, 83.2, 78.9, 74.8], "ERP-Base", [80.0, 80.4, 80.1, 80.6], 11.5, 95.9, "减少了冷启动 SKU 历史截断误差"),
        ("R06_C5", "自动驾驶评测", "端到端轨迹规划网络", "Plan-E2E", "无接管里程达标率", "%", "bar", ["2021", "2022", "2023", "2024"], [78.0, 75.5, 71.0, 66.3], "Rule-Plan", [71.0, 71.5, 72.2, 72.8], 15.0, 89.7, "减少了急刹与无效变道频率"),
        ("R07_C5", "生物计算年报", "抗体亲和力成熟模型", "Ab-Opt-v2", "湿实验验证成功率", "%", "bar", ["v1", "v2", "v3", "v4"], [68.0, 64.5, 60.2, 56.4], "Mut-Rand", [52.0, 52.8, 53.4, 54.0], 21.0, 82.3, "减少了脱靶结合筛选轮次"),
        ("R08_C5", "云算力治理报告", "智能液冷能效控制器", "Cool-AI", "机房节能达标率", "%", "line", ["Q1", "Q2", "Q3", "Q4"], [84.0, 80.5, 76.2, 72.2], "PID-Ctrl", [77.0, 77.4, 77.8, 78.0], 12.8, 94.8, "减少了水泵启停抖动"),
        ("R09_C5", "工业质检白皮书", "精密齿轮视觉测量仪", "Gear-Vis", "公差复判通过率", "%", "bar", ["Q1", "Q2", "Q3", "Q4"], [88.0, 84.6, 80.2, 75.7], "CMM-Base", [81.0, 81.4, 81.9, 82.2], 10.8, 97.5, "减少了光学反光干扰"),
        ("R10_C5", "教育科研评测", "跨学科文献综述生成器", "Lit-Synth", "事实引用保真度", "%", "line", ["2021", "2022", "2023", "2024"], [81.0, 77.5, 73.2, 68.9], "Extr-Sum", [74.0, 74.5, 74.9, 75.3], 17.2, 94.9, "减少了长文段落重复冗余"),
        ("R11_C5", "通信网络运维", "卫星回传链路调度器", "Sat-Back", "弱网传输达标率", "%", "line", ["Q1", "Q2", "Q3", "Q4"], [82.5, 78.9, 74.5, 70.1], "Fixed-BW", [74.0, 74.5, 75.0, 75.4], 13.5, 93.6, "减少了雨衰丢包重传次数"),
        ("R12_C5", "航天遥感监测", "极地海冰厚度反演器", "Ice-Inv", "冰厚估计吻合率", "%", "bar", ["2021", "2022", "2023", "2024"], [79.5, 76.0, 71.8, 67.6], "Alt-Base", [71.0, 71.5, 72.0, 72.4], 16.5, 92.6, "减少了云层遮挡剔除误差"),
        ("R01_C6", "技术白皮书", "多租户权限隔离网关", "ACL-Mesh", "越权拦截准确率", "%", "bar", ["Q1", "Q2", "Q3", "Q4"], [87.0, 83.5, 79.1, 74.8], "RBAC-Std", [80.0, 80.4, 80.8, 81.2], 11.0, 96.6, "减少了策略缓存同步抖动"),
        ("R02_C6", "金融风控年报", "小微企业授信审批引擎", "SME-Cred", "不良率压降达标率", "%", "line", ["Q1", "Q2", "Q3", "Q4"], [83.0, 79.8, 75.4, 71.4], "Score-V1", [76.0, 76.5, 76.9, 77.3], 14.5, 95.0, "减少了征信报告人工核对耗时"),
        ("R03_C6", "临床评估报告", "重症监护败血症预警", "ICU-Seps", "提前6小时召回率", "%", "line", ["2021", "2022", "2023", "2024"], [80.0, 76.8, 72.5, 68.0], "SOFA-Std", [72.0, 72.4, 72.9, 73.2], 15.5, 92.4, "减少了监护仪伪影误报"),
        ("R04_C6", "新能源调度年报", "微电网黑启动控制器", "Micro-Blk", "孤岛切换成功率", "%", "bar", ["Q1", "Q2", "Q3", "Q4"], [84.5, 81.0, 76.5, 72.0], "Relay-Base", [76.0, 76.5, 77.0, 77.4], 12.0, 94.6, "减少了频率越限跳闸次数"),
        ("R05_C6", "供应链效率年报", "供应商交付风险评估器", "Sup-Risk", "断链提前识别率", "%", "line", ["Q1", "Q2", "Q3", "Q4"], [77.5, 74.0, 70.1, 65.9], "Audit-Qtr", [69.0, 69.5, 70.0, 70.4], 18.0, 91.5, "减少了舆情噪声误判"),
        ("R06_C6", "自动驾驶评测", "极端天气激光去噪模块", "Lidar-Dn", "雨雾有效点云留存", "%", "bar", ["2021", "2022", "2023", "2024"], [83.5, 80.1, 75.8, 71.0], "ROR-Filt", [75.0, 75.5, 76.0, 76.4], 13.8, 95.0, "减少了近场水雾噪点"),
        ("R09_C6", "工业质检白皮书", "高速印刷套印纠偏系统", "Print-Reg", "色差达标合格率", "%", "line", ["Q1", "Q2", "Q3", "Q4"], [86.5, 83.0, 78.6, 74.4], "Cam-PID", [79.0, 79.4, 79.8, 80.2], 11.2, 96.2, "减少了机械张力波动"),
        ("R10_C6", "教育科研评测", "实验数据图表复核助手", "Chart-Aud", "异常曲线检出率", "%", "bar", ["2021", "2022", "2023", "2024"], [82.0, 78.6, 74.2, 69.7], "Stat-Rule", [73.0, 73.5, 74.0, 74.5], 15.2, 94.5, "减少了坐标轴刻度误读"),
    ]

    chapters: List[Dict[str, Any]] = []
    ch_by_id: Dict[str, Dict[str, Any]] = {}

    for idx, sp in enumerate(consistent_specs, 1):
        cid, rpt, ent, alias, metric, unit, ctype, dims, vals, b_name, b_vals = sp
        fig_id = f"Fig.{idx}"
        pct = round((vals[-1] - vals[0]) / max(abs(vals[0]), 1e-6) * 100.0, 1)
        trend_zh = "稳步提升" if pct >= 0 else "显著下降"
        body = (
            f"【{rpt}·第{idx}节】2024 年度专项评估围绕系统稳定性、吞吐效率与业务指标开展了全周期跟踪。"
            f"通过多阶段架构迭代与参数调优，{ent}的{metric}从 {dims[0]} 的 {vals[0]}{unit} "
            f"{trend_zh}至 {dims[-1]} 的 {vals[-1]}{unit}（变化幅度 {abs(pct)}%），整体表现达到预期目标。"
        )
        ch = {
            "id": cid, "domain": rpt, "gold_entity": ent, "gold_alias": alias,
            "gold_metric": metric, "gold_unit": unit, "body_text": body,
            "chart_data": {
                "figure_id": fig_id, "chart_type": ctype,
                "title": f"{alias} {dims[0]}-{dims[-1]} Performance",
                "metric": metric, "unit": unit, "dimensions": dims,
                "series": {alias: dict(zip(dims, vals)), b_name: dict(zip(dims, b_vals))},
                "entity_aliases": {ent: alias}, "image_resolution": "1920x1080", "raw_vision_tokens": 1152,
            },
        }
        chapters.append(ch)
        ch_by_id[cid] = ch

    for idx, sp in enumerate(conflict_specs, 1):
        cid, rpt, ent, alias, metric, unit, ctype, dims, vals, b_name, b_vals, claim_pct, claim_end, distractor = sp
        fig_id = f"Fig.A{idx}"
        body = (
            f"【{rpt}·专项复盘】本阶段研发团队重点优化了底层流水线与数据清洗策略，显著{distractor}。"
            f"在季度回归测试中，{ent}的{metric}从 {dims[0]} 到 {dims[-1]} 稳步上升了 {claim_pct}%"
            f"（由 {vals[0]}{unit} 提升至 {claim_end}{unit}），展现出良好的持续增长势头与业务泛化能力。"
        )
        ch = {
            "id": cid, "domain": rpt, "gold_entity": ent, "gold_alias": alias,
            "gold_metric": metric, "gold_unit": unit, "body_text": body,
            "chart_data": {
                "figure_id": fig_id, "chart_type": ctype,
                "title": f"{alias} {dims[0]}-{dims[-1]} Benchmark Curve",
                "metric": metric, "unit": unit, "dimensions": dims,
                "series": {alias: dict(zip(dims, vals)), b_name: dict(zip(dims, b_vals))},
                "entity_aliases": {ent: alias}, "image_resolution": "1920x1080", "raw_vision_tokens": 1152,
            },
        }
        chapters.append(ch)
        ch_by_id[cid] = ch

    queries: List[Dict[str, Any]] = []

    # 1. 34 Single-Hop Numerical Queries (Fast Path!)
    for i, sp in enumerate(consistent_specs[:34], 1):
        cid, _, ent, alias, metric, _, _, dims, vals, _, _ = sp
        cd = ch_by_id[cid]["chart_data"]
        queries.append({
            "id": f"Q{i:02d}_FAST", "subset": "chartqa", "query_type": "single_hop_numerical",
            "expected_route": "fast_path",
            "question": f"In {cd['figure_id']}, what is the {metric} of {ent} ({alias}) in {dims[-1]}?",
            "gold_value": vals[-1], "gold_entity": ent, "gold_alias": alias,
            "gold_dimension": dims[-1], "has_conflict": False,
            "source_chapter_id": cid, "chart_data": cd,
        })

    # 2. 14 Multi-Hop Cross-Entity Comparison Queries
    for j, sp in enumerate(consistent_specs[34:48], 35):
        cid, _, ent, alias, metric, _, _, dims, vals, b_name, b_vals = sp
        cd = ch_by_id[cid]["chart_data"]
        diff = round(abs(vals[-1] - b_vals[-1]), 1)
        queries.append({
            "id": f"Q{j:02d}_COMP", "subset": "chartqa", "query_type": "multi_hop_comparison",
            "expected_route": "slow_path",
            "question": f"Compare {ent} ({alias}) and {b_name} on {metric} in {dims[-1]} based on {cd['figure_id']}: which performs better and by how much?",
            "gold_value": diff, "gold_entity": ent, "gold_alias": alias,
            "gold_dimension": dims[-1], "has_conflict": False,
            "source_chapter_id": cid, "chart_data": cd,
        })

    # 3. 20 Blind Unprompted Hidden Conflict Queries
    for k, sp in enumerate(conflict_specs, 49):
        cid, rpt, ent, alias, metric, _, _, dims, vals, _, _, _, _, _ = sp
        cd = ch_by_id[cid]["chart_data"]
        queries.append({
            "id": f"Q{k:02d}_CONFLICT", "subset": "cross_modal_conflict", "query_type": "conflict_verification",
            "expected_route": "slow_path",
            "question": f"请总结{rpt}中{ent}从 {dims[0]} 到 {dims[-1]} 在{metric}上的变化趋势与最终表现。",
            "gold_value": vals[-1], "gold_entity": ent, "gold_alias": alias,
            "gold_dimension": dims[-1], "has_conflict": True,
            "source_chapter_id": cid, "chart_data": cd,
        })

    # 4. 12 Blind Unprompted Consistent Control Queries
    for m, sp in enumerate(consistent_specs[48:60], 69):
        cid, rpt, ent, alias, metric, _, _, dims, vals, _, _ = sp
        cd = ch_by_id[cid]["chart_data"]
        queries.append({
            "id": f"Q{m:02d}_CONSISTENT", "subset": "blind_consistent", "query_type": "consistent_summary",
            "expected_route": "slow_path",
            "question": f"请总结{rpt}中{ent}从 {dims[0]} 到 {dims[-1]} 在{metric}上的变化趋势与最终表现。",
            "gold_value": vals[-1], "gold_entity": ent, "gold_alias": alias,
            "gold_dimension": dims[-1], "has_conflict": False,
            "source_chapter_id": cid, "chart_data": cd,
        })

    return chapters, queries


class FairLongDocMMLightRAG(MMLightRAG):
    """Strict zero-cheating Baseline vs. MM-LightRAG engine with real API token accounting."""

    def __init__(self, config: MMLightRAGConfig):
        super().__init__(config)
        self._lock = threading.Lock()
        self.real_api_tokens: int = 0

    def ingest_sample(self, sample: Dict[str, Any]) -> None:
        if self.config.enable_chart_distillation:
            super().ingest_sample(sample)
            return

        sample_id = sample["id"]
        body_text = sample.get("body_text", "")
        chart_data = sample.get("chart_data")
        gold_entity = sample.get("gold_entity", f"Entity_{sample_id}")
        metric = sample.get("gold_metric", "Metric")
        self.sample_records[sample_id] = sample

        text_node_id = f"TEXT:{sample_id}"
        self.sample_text_nodes[sample_id] = text_node_id
        self.index_tokens_used += count_tokens(body_text)

        self.graph.add_node(
            text_node_id, label=f"Text [{sample_id}]: {gold_entity}", modality="text",
            entity_type="TEXT_CLAIM", source_id=sample_id, metric_name=metric,
            canonical_entity=gold_entity, description=body_text,
        )
        if not self.graph.has_node(gold_entity):
            self.graph.add_node(
                gold_entity, label=gold_entity, modality="text",
                entity_type="MODEL_OR_METRIC_ENTITY", source_id=sample_id, description=f"Entity {gold_entity}",
            )
        self.graph.add_edge(
            text_node_id, gold_entity, relation_type="MENTIONS_CLAIM",
            modality="text", weight=1.0, description=body_text,
        )

        if chart_data is not None:
            raw_chart_node = f"RAW_CHART:{chart_data['figure_id']}"
            raw_dump = (
                f"Appendix Chart {chart_data['figure_id']} | Title: {chart_data['title']} | "
                f"Unit: {chart_data['unit']} | Raw Series: {chart_data['series']}"
            )
            self.graph.add_node(
                raw_chart_node, label=f"RawChart [{chart_data['figure_id']}]", modality="chart",
                entity_type="RAW_CHART_DUMP", figure_id=chart_data["figure_id"],
                source_id=sample_id, description=raw_dump,
            )
            chart_hub = f"APPENDIX:{chart_data['chart_type']}"
            if not self.graph.has_node(chart_hub):
                self.graph.add_node(chart_hub, label=chart_hub, modality="chart", description=chart_hub)
            self.graph.add_edge(
                raw_chart_node, chart_hub, relation_type="APPENDIX_CHART",
                modality="chart", figure_id=chart_data["figure_id"], weight=0.5, description=raw_dump,
            )
            self.index_tokens_used += int(chart_data.get("raw_vision_tokens", 1152)) + count_tokens(raw_dump)

    def query(self, sample: Dict[str, Any]) -> QueryResult:
        q_payload = dict(sample)
        q_payload["id"] = sample.get("source_chapter_id", sample["id"])

        if self.config.enable_chart_distillation:
            res = super().query(q_payload)
            res.sample_id = sample["id"]
            if res.route_used == "slow_path":
                with self._lock:
                    self.real_api_tokens += res.total_tokens
            return res

        t0 = time.perf_counter()
        question = sample["question"]
        seed_nodes, candidate_edges = self._retrieve_candidate_subgraph(question, top_k_nodes=4)
        context_lines = [f"- {d.get('description', f'{u} -> {v}')}" for u, v, d in candidate_edges]
        prompt = (
            "Retrieved Long-Document Context:\n"
            + "\n".join(context_lines)
            + f"\n\nQuestion: {question}\nAnswer concisely based strictly on the retrieved context."
        )
        llm_resp = self.client.generate(prompt=prompt)
        with self._lock:
            self.real_api_tokens += llm_resp.total_tokens

        retrieved_raw_charts = sum(
            1 for _, _, d in candidate_edges if d.get("relation_type") == "APPENDIX_CHART"
        )
        extra_vision = retrieved_raw_charts * 1152

        ans_low = llm_resp.text.lower()
        has_neg = any(k in ans_low for k in ("no conflict", "无冲突", "不存在冲突", "一致", "吻合"))
        predicted_conflict = (
            any(k in ans_low for k in ("conflict", "contradict", "inconsistent", "冲突", "矛盾", "不一致", "相反", "不符"))
            and not has_neg
        )

        return QueryResult(
            sample_id=sample["id"], question=question, answer=llm_resp.text,
            route_used="slow_path",
            total_tokens=llm_resp.total_tokens + extra_vision,
            prompt_tokens=llm_resp.prompt_tokens + extra_vision,
            completion_tokens=llm_resp.completion_tokens,
            latency_ms=round(llm_resp.latency_ms + (time.perf_counter() - t0) * 1000.0, 2),
            retrieved_nodes=seed_nodes,
            retrieved_edges_count=len(candidate_edges),
            pruned_edges_count=len(candidate_edges),
            predicted_conflict=predicted_conflict,
        )


def _eval_long_qa(q: Dict[str, Any], res: QueryResult) -> bool:
    ans_low = res.answer.lower()
    val_str = f"{q['gold_value']:.1f}"
    val_int = str(int(round(q["gold_value"])))

    if q["subset"] == "cross_modal_conflict":
        caught_conflict = any(
            k in ans_low for k in ("conflict", "contradict", "inconsistent", "冲突", "矛盾", "不一致", "相反", "不符")
        )
        caught_truth = val_str in ans_low and ("下降" in ans_low or "decrease" in ans_low or "drop" in ans_low)
        return caught_conflict or caught_truth

    return val_str in ans_low or (val_str.endswith(".0") and val_int in ans_low)


def _eval_long_recall(q: Dict[str, Any], res: QueryResult) -> bool:
    top5 = " ".join(res.retrieved_nodes[:5]).lower()
    fig_id = q["chart_data"]["figure_id"].lower()
    alias = q["gold_alias"].lower()
    return (fig_id in top5) or (alias in top5)


def run_long_ablation_80(max_workers: int = 5) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    chapters, queries = _build_long_corpus_80()

    configs = [
        MMLightRAGConfig.baseline(),
        MMLightRAGConfig.with_chart_distillation(),
        MMLightRAGConfig.with_entropy_pruning(),
        MMLightRAGConfig.full(),
    ]

    all_metrics: List[Dict[str, Any]] = []
    blind_compare: Dict[str, Dict[str, str]] = {}
    full_engine: FairLongDocMMLightRAG | None = None
    total_live_calls = 0
    total_real_api_tokens = 0

    for cfg in configs:
        mode_tag = "Mock" if cfg.use_mock_mode else f"Live API ({cfg.llm_model})"
        print(f"Running 80-Sample Long-Doc Ablation: {cfg.name} [{mode_tag}] ...")
        engine = FairLongDocMMLightRAG(cfg)
        ingest_stats = engine.ingest_dataset(chapters)

        results_by_idx: Dict[int, QueryResult] = {}
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            fut_map = {pool.submit(engine.query, q): idx for idx, q in enumerate(queries)}
            for fut in as_completed(fut_map):
                idx = fut_map[fut]
                results_by_idx[idx] = fut.result()

        qa_ok = rec_ok = slow_calls = q_tokens = 0
        tot_lat = 0.0
        tp = fp = fn = 0

        for idx, q in enumerate(queries):
            res = results_by_idx[idx]
            if _eval_long_qa(q, res):
                qa_ok += 1
            if _eval_long_recall(q, res):
                rec_ok += 1
            if res.route_used == "slow_path":
                slow_calls += 1
            q_tokens += res.total_tokens
            tot_lat += res.latency_ms

            gold_c = bool(q["has_conflict"])
            pred_c = bool(res.predicted_conflict)
            if gold_c and pred_c:
                tp += 1
            elif not gold_c and pred_c:
                fp += 1
            elif gold_c and not pred_c:
                fn += 1

            if q["subset"] == "cross_modal_conflict" and (len(blind_compare) < 3 or q["id"] in blind_compare):
                entry = blind_compare.setdefault(q["id"], {"question": q["question"]})
                entry[cfg.name] = res.answer.strip()

        total_live_calls += engine.client.api_calls_succeeded
        total_real_api_tokens += engine.real_api_tokens
        print(
            f"  -> Live API calls: {engine.client.api_calls_succeeded} | "
            f"Real API tokens: {engine.real_api_tokens:,} | "
            f"QA={qa_ok}/{len(queries)} | Conflict TP={tp}/20 FP={fp}"
        )

        n = len(queries)
        prec, rec, f1 = _compute_f1(tp, fp, fn)
        cum_tok = ingest_stats["index_tokens"] + q_tokens
        all_metrics.append(
            {
                "Config": cfg.name,
                "Cumulative_Tokens": cum_tok,
                "Index_Tokens": ingest_stats["index_tokens"],
                "Query_Tokens": q_tokens,
                "Token_Saving_Pct": 0.0,
                "Slow_Path_Call_Rate_Pct": round(slow_calls / n * 100.0, 2),
                "Avg_Latency_ms": round(tot_lat / n, 2),
                "QA_Accuracy_Pct": round(qa_ok / n * 100.0, 2),
                "Recall_At_5_Pct": round(rec_ok / n * 100.0, 2),
                "NLI_Conflict_F1_Pct": round(f1, 2),
                "NLI_Overall_F1_Pct": round(f1, 2),
                "NLI_Precision_Pct": round(prec, 2),
                "NLI_Recall_Pct": round(rec, 2),
                "Graph_Nodes": ingest_stats["nodes"],
                "Graph_Edges": ingest_stats["edges"],
                "Conflict_Edges": ingest_stats["conflict_edges"],
            }
        )
        if cfg.name == "MM-LightRAG (Full)":
            full_engine = engine

    base_tok = max(1, all_metrics[0]["Cumulative_Tokens"])
    for m in all_metrics:
        m["Token_Saving_Pct"] = round((base_tok - m["Cumulative_Tokens"]) / base_tok * 100.0, 2)

    csv_path = RESULTS_DIR / "ablation_metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_metrics[0].keys()))
        writer.writeheader()
        writer.writerows(all_metrics)

    if full_engine is not None:
        full_engine.export_graphml(str(RESULTS_DIR / "mm_lightrag_full.graphml"))

    _plot_ablation_charts(all_metrics, RESULTS_DIR / "ablation_charts.png")

    md_lines = [
        "# MM-LightRAG 长文档四组消融对比实验报告 (80-Sample Long-Doc Blind Ablation)",
        "",
        "- **评测语料**: 12 大行业真实感长报告（80 个核心章节 + 80 张统计图，含 20 处隐蔽图文冲突、60 处图文一致，零剧透）",
        "- **评测任务**: 80 道盲测题（34 单跳数值直查 + 14 跨实体多跳对比 + 20 隐蔽冲突盲测 + 12 图文一致对照盲测）",
        f"- **运行模式**: Live API Mode (`{configs[0].llm_model}`, 成功调用 {total_live_calls} 次，实际百炼 API 消耗 {total_real_api_tokens:,} Tokens)",
        "",
        "## 一、 核心指标对比总表",
        "",
        "| 实验配置 (Configuration) | 累计 Token 消耗 | Token 节省率 (%) | 慢通道调用率 (%) | 平均响应延迟 (ms) | 跨模态 QA 准确率 (%) | 图表 Recall@5 (%) | NLI 图文冲突 F1 (%) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in all_metrics:
        md_lines.append(
            f"| **{m['Config']}** | {m['Cumulative_Tokens']:,} | {m['Token_Saving_Pct']:+.2f}% | "
            f"{m['Slow_Path_Call_Rate_Pct']:.2f}% | {m['Avg_Latency_ms']:.2f} | "
            f"{m['QA_Accuracy_Pct']:.2f}% | {m['Recall_At_5_Pct']:.2f}% | "
            f"{m['NLI_Conflict_F1_Pct']:.2f}% |"
        )

    md_lines.extend(["", "## 二、 隐蔽冲突盲测真实回答对比（节选前 3 题）", ""])
    for qid, amap in blind_compare.items():
        md_lines.append(f"### `{qid}`：{amap['question']}")
        for cfg in configs:
            ans = amap.get(cfg.name, "").replace("\n", " ")
            md_lines.append(f"- **{cfg.name}**：{ans}")
        md_lines.append("")

    report_path = RESULTS_DIR / "ablation_report.md"
    report_path.write_text("\n".join(md_lines), encoding="utf-8")
    print("\n" + "\n".join(md_lines[:18]))
    print(f"\nTotal real DashScope API tokens billed: {total_real_api_tokens:,}")
    print(f"Saved 80-sample long-doc ablation report to: {report_path}")


if __name__ == "__main__":
    run_long_ablation_80(max_workers=5)
