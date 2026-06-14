# 自建中文测试集（开题报告 §四（一））

按报告规划：10 篇学术论文 + 10 份财报 + 5 份技术手册，共 100 条人工标注问答。

## 目录结构

```
custom_zh/
├── README.md             # 本文件
├── documents/            # 原始 PDF / PPT 截图
│   ├── papers/           # 学术论文
│   ├── reports/          # 财报
│   └── manuals/          # 技术手册
├── benchmark.json        # 评测条目（见下方 schema）
└── samples/              # 少量示例图（用于 README / 演示）
```

## benchmark.json 规范

每条样本字段：

| 字段 | 必填 | 说明 |
|------|------|------|
| `id` | ✓ | 唯一 ID |
| `category` | ✓ | papers / reports / manuals |
| `doc` | ✓ | 文档相对路径（相对 `documents/`） |
| `question` | ✓ | 中文问题 |
| `answer` | ✓ | 单参考答案 |
| `answers` | ✗ | 多参考答案（提升 ANLS 容忍度） |
| `relevant_pages` | ✗ | 相关页码列表，用于 Recall@K / MRR / Citation Acc |
| `relevant_figures` | ✗ | 相关图编号 |
| `relevant_tables` | ✗ | 相关表编号 |
| `is_chart` | ✗ | 是否触发 Relaxed Accuracy |
| `notes` | ✗ | 标注备注 |

## 跑评测

```bash
# 单独跑（含 Recall@K / MRR / Citation Acc）
python evaluation/run_custom_zh.py \
  --data data/custom_zh/benchmark.json \
  --documents data/custom_zh/documents \
  --output results/custom_zh.json

# 在自建集上跑全部 5 组消融
python evaluation/compare_rag_modes.py \
  --data data/custom_zh/benchmark.json \
  --documents data/custom_zh/documents \
  --output results/ablation_custom_zh.json \
  --top-k 5
```
