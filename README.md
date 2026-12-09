# MM-LightRAG：基于 LightRAG 的多模态知识图谱事实冲突核验系统

[![Base](https://img.shields.io/badge/Base-HKUDS%2FLightRAG-blue)](https://github.com/HKUDS/LightRAG)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![LLM](https://img.shields.io/badge/Tested%20on-Qwen3.7--Plus%20%26%20Offline%20Mock-orange)](#四80-样本真实消融实验结果)

> 本项目基于 [HKUDS/LightRAG](https://github.com/HKUDS/LightRAG) 进行**非破坏性增量扩展**（原版 `lightrag/` 核心代码保持零改动），聚焦多模态 RAG 中的**视觉 Token 成本高、跨模态实体脱节漏召回、图文证据冲突盲信**三大痛点，结合 ACL 2026 MAGMaR Workshop 论文 *When Image and Text Disagree* 提出的跨模态证据冲突挑战，构建轻量化多模态知识图谱与图文冲突核验系统。

---

## 一、 系统架构与三大核心模块

![MM-LightRAG 架构图](results/report_figs/fig2_arch.png)

所有创新模块均集中在 [`mm_extensions/`](mm_extensions/) 目录，通过 [`MMLightRAGConfig`](mm_extensions/config.py) 一键开关切换：

1. **模块一｜图表三元组蒸馏与跨模态实体对齐（[`mm_extensions/chart_distiller.py`](mm_extensions/chart_distiller.py)）**
   - 将统计图表压缩为紧凑结构化四元组 `<指标实体, 维度/时间, 数值, 来源图号>` 再写入图谱，避免高清原图直接输入造成的视觉 Token 爆炸；
   - 自动对齐正文中文全称与附录图例英文缩写（如 `核心推理引擎 ⇄ Core-Eng-v4`），在图谱节点显式标注 `modality="text"` 与 `modality="chart"`。
2. **模块二｜语用快慢路由与信息熵子图剪枝（[`mm_extensions/entropy_pruner.py`](mm_extensions/entropy_pruner.py)）**
   - **快慢路由**：单跳确定性数值查询直走图谱属性匹配快通道（Fast Path，0 生成 Token）；多跳对比与趋势核验进入大模型慢通道（Slow Path）；
   - **信息熵剪枝**：结合余弦相似度、图号/维度词锚定与节点度数惩罚，经温度 $\tau=0.25$ Softmax 归一化后按信息增益保留前 `45%` 高价值核心边，显著压低上下文 Token。
3. **模块三｜NLI 前置冲突核验、剪枝保护与双视角溯源（[`mm_extensions/nli_conflict.py`](mm_extensions/nli_conflict.py)）**
   - 建图阶段按句定位目标指标的宣称趋势与增幅，与图表起止实测值比对（判定阈值 `0.55`）；
   - 检出矛盾即在图谱中写入**红色虚线冲突边**（`relation_type="CONFLICT"`, `color="#FF3B30"`, `dashes=True`），并在模块二剪枝时给予 `+0.55` 保护权重防误删，输出“正文说法 vs 图表数据”双视角溯源引用。

---

## 二、 项目目录结构

```text
MM-LightRAG/
├── lightrag/                       # 原版 HKUDS/LightRAG 核心（零破坏）
├── mm_extensions/                  # MM-LightRAG 核心创新模块
│   ├── config.py                   # 配置与四组消融预设开关
│   ├── llm_client.py               # OpenAI 兼容 API（含百炼/DeepSeek）+ 离线 Mock 客户端
│   ├── chart_distiller.py          # 模块一：图表三元组蒸馏 + 跨模态实体对齐
│   ├── entropy_pruner.py           # 模块二：语用快慢路由 + 信息熵子图剪枝
│   ├── nli_conflict.py             # 模块三：NLI 图文冲突检测 + 红色虚线冲突边
│   └── mm_lightrag.py              # 统一多模态图谱推理引擎与 GraphML 导出
├── data_pipeline/
│   └── build_benchmark.py          # ChartQA + SciFact + 跨模态冲突基准构建
├── run_long_ablation.py            # 80 样本 12 行业长文档四组消融实验（主实验）
├── run_ablation.py                 # 120 样本标准基准消融实验
├── demo_long_doc.py                # 单篇多章节长文档盲测对比脚本
├── visualize_demo.py               # 全中文四组消融对比与原文/原图交互看板生成器
├── export_final_report.py          # 导出排版完整的课程/实验 Word 报告 (.docx)
├── .env.mm.example                 # 安全配置模板（请复制为 .env 使用）
├── requirements-mm.txt             # 专属轻量依赖清单
└── results/                        # 实验产物（CSV、Markdown 报告、高清图表、HTML 看板、Word 报告）
```

---

## 三、 快速开始（虚拟环境隔离）

### 1. 克隆并创建专属 `.venv`
```bash
git clone <your-github-repo-url> MM-LightRAG
cd MM-LightRAG
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-mm.txt
```

### 2. 配置 `.env`（支持真实 API 与零成本离线 Mock）
```bash
cp .env.mm.example .env
```
- **在线真实模型模式**（兼容阿里云百炼 `qwen3.7-plus`、OpenAI、DeepSeek 等 OpenAI 兼容接口）：在 `.env` 中填入 `OPENAI_API_KEY` 并设置 `MM_USE_MOCK=false`。
- **离线零成本复现模式**：保持 `OPENAI_API_KEY` 为空或设置 `MM_USE_MOCK=true`，即可断网完整跑通建图、推理、消融与可视化。

### 3. 运行实验与启动交互式可视化看板
```bash
# 1) 运行 80 样本长文档四组消融实验（输出至 results/ablation_report.md & ablation_metrics.csv）
python run_long_ablation.py

# 2) 生成并启动全中文四组对比 & 原文/原图核验看板
python visualize_demo.py --serve --port 8765
# 浏览器打开：http://127.0.0.1:8765/mm_lightrag_graph.html

# 3) （可选）一键导出排版好的 Word 课程报告
python export_final_report.py
```

---

## 四、 80 样本真实消融实验结果

在 **12 大行业、80 个长报告章节、80 张统计图、80 道盲测题**（34 单跳查数 + 14 多跳对比 + 20 隐蔽图文冲突 + 12 图文一致对照）上，基于阿里云百炼 **`qwen3.7-plus`**（累计真实调用 254 次）的四组实测对比如下：

| 实验配置 | 累计 Token 消耗 | Token 节省率 | 慢通道率 | 平均延迟 (ms) | 跨模态 QA 准确率 | 图表 Recall@5 | 冲突检出 F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline（常规多模态基线）** | 228,907 | +0.00% | 100.00% | 3,259.6 | 75.00% (60/80) | 60.00% | 0.00% (0/20) |
| **+ Chart Distillation（模块一）** | 111,562 | **+51.26%** | 100.00% | 4,961.1 | 98.75% (79/80) | **100.00%** | **91.89%** (17/20) |
| **+ Entropy Pruning（模块一+二）** | **53,496** | **+76.63%** | **58.75%** | **3,150.3** | **100.00%** (80/80) | **100.00%** | **94.74%** (18/20) |
| **MM-LightRAG（完整版）** | 66,258 | **+71.05%** | **58.75%** | 3,367.8 | **100.00%** (80/80) | **100.00%** | **100.00%** (20/20, 0 误报) |

![四维消融对比柱状图](results/ablation_charts_zh.png)

**核心结论**：
- **模块一**通过图表三元组蒸馏与实体对齐，将图表 Recall@5 从 `60%` 拉升至 `100%`，Token 消耗直降 **51.26%**；
- **模块二**将 41.25% 的单跳查数卸载至 0-Token 快通道，Token 节省率最高达 **76.63%**，平均延迟降至全场最低 `3,150.3 ms`；
- **模块三**通过前置 NLI 冲突建边与剪枝保护，以不到 `5.6%` 的额外 Token 代价（总体仍省 **71.05%**）将冲突检出 F1 提升至 **100.00%**（20/20 精准预警，60/60 一致样本 0 误报）。

---

## 五、 参考文献与致谢

- **Base Framework**: Zirui Guo et al., *LightRAG: Simple and Fast Retrieval-Augmented Generation*, Findings of EMNLP 2025 ([HKUDS/LightRAG](https://github.com/HKUDS/LightRAG)).
- **Cross-Modal Conflict Motivation**: Jasper Kyle Catapang, *When Image and Text Disagree: Cross-Modal Evidence Conflict in Multimodal Retrieval-Augmented Generation*, MAGMaR Workshop @ ACL 2026 ([CMC-Bench](https://github.com/jaspercatapang/cmc-bench)).
- **NLI Foundation**: Samuel R. Bowman et al., *A large annotated corpus for learning natural language inference*, EMNLP 2015.
