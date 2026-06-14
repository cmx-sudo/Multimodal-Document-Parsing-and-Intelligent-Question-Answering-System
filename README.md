---
title: 多模态文档问答系统
emoji: 📄
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 6.13.0
app_file: space_app.py
pinned: false
---

# 多模态文档问答系统

基于多模态大模型的文档智能助手，配套《本科生毕业论文（设计）开题报告：基于多模态大模型的文档理解与检索问答系统》。

> 关于研究背景、相关工作、评测设计、时间计划等详见仓库根目录 `开题报告.tex`。

## 1. 系统能力

- **文档结构化解析**：PyMuPDF 提取 + PP-StructureV3 版面分析（识别文本/标题/表格/图/公式/页眉页脚等）
- **智能分块（SmartChunker）**：按版面区域分块，保留表格 / 公式结构完整性
- **语义标签自动生成（doc2query）**：可选启用，用 Qwen-Turbo 给每个 chunk 生成 3–5 个同义词标签，专门补 BM25 同义词召回死角
- **混合检索 + RRF 融合**：FAISS（BGE-M3 稠密）+ BM25 稀疏 + Reciprocal Rank Fusion
- **多模态生成（VisRAG 思路）**：把检索到的 chunk 与对应页面 / 图块直接送 Qwen3-VL（或 GLM-4.5V / Doubao Vision）
- **可信引用**：自动解析 `[Page X]` / `[Figure X]` / `[Table X]` / `[图 X]` / `[表 X]`，并在前端高亮
- **效率与成本跟踪**：每次调用自动累计 token 与人民币成本，支持评测报告聚合

## 2. 与开题报告的对应关系

| 报告章节 | 代码位置 |
|---|---|
| §三（一）整体架构 | `app/services/parser/` + `chunker/` + `tagger/` + `retriever/` + `generator/` |
| §三（二）模型与组件选型 | `app/core/config.py`、`.env`，模型走 OpenAI 兼容接口 |
| §三（三）评测指标 | `evaluation/metrics.py` |
| §四（一）评测数据集 | `evaluation/evaluate_docvqa.py` / `evaluate_chartqa.py` / `run_custom_zh.py` |
| §四（二）5 组消融 | `evaluation/compare_rag_modes.py` |
| §四（三）算力 / 成本预算 | `app/core/cost_tracker.py` |
| §四（四）6 周时间计划 | 第 11 周对应 `parser/`，第 12 周对应 `tagger/`、`retriever/`，第 13 周对应 `generator/` 和 `frontend/`，第 14 周对应 `evaluation/` |

## 3. 快速开始

```bash
cd doc_assistant
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# 编辑 .env，填入 VLM_API_KEY 与 VLM_MODEL（推荐 qwen-vl-max / qwen3-vl）
```

### 启动 Gradio 前端（LangChain 版本，推荐）

```bash
python3 run_langchain.py        # http://localhost:7860
```

### 启动 FastAPI 后端

```bash
python3 run_api.py              # http://localhost:8000/docs
```

### 本地自检（不调用 API）

```bash
python3 scripts/test_metrics.py
python3 scripts/demo_tagger.py       # 演示 +Tags 模块，含 LLM 在线 / jieba 离线两种模式
```

## 4. 评测

### 4.1 DocVQA（ANLS / EM / F1 / Citation Acc / 成本）

```bash
python3 evaluation/evaluate_docvqa.py \
    --data data/docvqa/val.json \
    --images data/docvqa/documents \
    --output results/docvqa.json \
    --max-samples 1000
```

### 4.2 ChartQA（Relaxed Acc / Token-F1 / 成本）

```bash
python3 evaluation/evaluate_chartqa.py \
    --data data/chartqa/test.json \
    --images data/chartqa/images \
    --output results/chartqa.json \
    --max-samples 500
```

### 4.3 自建中文集（含 Recall@K / MRR / Citation Acc）

模板见 `data/custom_zh/benchmark.example.json`，标注页码后即可获得完整检索指标。

```bash
python3 evaluation/run_custom_zh.py \
    --data data/custom_zh/benchmark.json \
    --documents data/custom_zh/documents \
    --output results/custom_zh.json
```

### 4.4 5 组消融对比（开题报告 §四（二）核心实验）

```bash
python3 evaluation/compare_rag_modes.py \
    --data data/custom_zh/benchmark.json \
    --documents data/custom_zh/documents \
    --output results/ablation.json \
    --max-samples 100 --top-k 5
```

5 组配置依次为：

| 配置 | use_layout | use_tags | use_images | use_bm25 |
|---|:---:|:---:|:---:|:---:|
| Baseline | × | × | × | × |
| +Layout  | ✓ | × | × | × |
| +Tags    | ✓ | ✓ | × | ✓ |
| +Image   | ✓ | × | ✓ | × |
| Full     | ✓ | ✓ | ✓ | ✓ |

每个配置输出 9 项指标：ANLS / EM / F1 / Relaxed / Recall@5 / Recall@10 / MRR / Citation Acc / 平均延迟 + 累计 token + 累计成本。

### 4.5 一键跑全部

```bash
DOCVQA_JSON=data/docvqa/val.json   DOCVQA_IMAGES=data/docvqa/documents \
CHARTQA_JSON=data/chartqa/test.json CHARTQA_IMAGES=data/chartqa/images \
CUSTOM_ZH_JSON=data/custom_zh/benchmark.json CUSTOM_ZH_DOCS=data/custom_zh/documents \
MAX_SAMPLES=100 \
bash scripts/run_full_evaluation.sh
```

## 5. 项目结构

```
doc_assistant/
├── app/
│   ├── api/                       # FastAPI 路由
│   ├── core/
│   │   ├── config.py              # 配置项（含 ENABLE_AUTO_TAGGING 等）
│   │   ├── logging.py
│   │   └── cost_tracker.py        # 成本/延迟跟踪
│   ├── models/                    # Pydantic 数据模型
│   └── services/
│       ├── parser/                # 文档解析 + 版面分析
│       ├── chunker/               # SmartChunker（含 +Tags 触发点）
│       ├── tagger/                # 语义标签自动生成（doc2query）
│       ├── retriever/             # FAISS + BM25 + RRF（含 LangChainRetriever）
│       └── generator/             # 多模态生成（含 LangChainGenerator）
├── evaluation/
│   ├── metrics.py                 # ANLS / Relaxed / Recall@K / MRR / Cite Acc / 成本
│   ├── evaluate_docvqa.py
│   ├── evaluate_chartqa.py
│   ├── run_custom_zh.py
│   └── compare_rag_modes.py       # 5 组消融实验
├── data/
│   ├── custom_zh/                 # 自建中文集模板与示例
│   ├── documents/  indexes/  images/
├── frontend/
│   ├── app.py                     # 原生实现
│   └── app_langchain.py           # LangChain 版本（推荐）
├── scripts/
│   ├── test_metrics.py            # 指标本地自检
│   ├── demo_tagger.py             # +Tags 模块演示
│   └── run_full_evaluation.sh     # 一键评测
├── run_api.py / run_gradio.py / run_langchain.py
└── .env / .env.example / requirements.txt
```

## 6. 配置项速查（.env）

| 配置 | 说明 | 默认 |
|---|---|---|
| VLM_PROVIDER | dashscope / deepseek / openai | dashscope |
| VLM_MODEL | 多模态主模型 | qwen-vl-max |
| VLM_API_KEY | 对应 provider 的 key | — |
| EMBEDDING_MODEL | 稠密 embedding | BAAI/bge-m3 |
| EMBEDDING_DEVICE | cpu / cuda / mps | cpu |
| CHUNK_SIZE / CHUNK_OVERLAP | SmartChunker 切片 | 512 / 50 |
| RETRIEVAL_TOP_K | 检索 Top-K | 5 |
| RERANK_ENABLED | 是否开启重排 | false |
| **ENABLE_AUTO_TAGGING** | 是否启用语义标签 | false |
| TAG_MODEL | 标签生成模型 | qwen-turbo |
| TAG_MAX_PER_CHUNK | 单 chunk 标签数上限 | 5 |
| TAG_SKIP_SHORT | 短于此字符数的 chunk 不打标签 | 30 |
| TAG_CONCURRENCY | 标签生成并发 | 5 |
| OCR_LANG / USE_GPU | OCR 配置 | ch / false |

## 7. 常见问题

1. **没有 API Key / 想离线跑**：评测脚本会失败但 `scripts/test_metrics.py` 仍可跑通；`+Tags` 模块在 LLM 失败时自动降级到 jieba TF-IDF。
2. **PaddleOCR 安装失败**：解析器自动降级为「单 OCR + 启发式版面」，对应消融的 Baseline 组。
3. **FAISS 维度报错**：检查 `EMBEDDING_DIMENSION` 与 `EMBEDDING_MODEL` 是否一致（BGE-M3 是 1024）。
4. **端口 7860 被占用**：`lsof -ti:7860 | xargs kill -9`。

## License

MIT License
