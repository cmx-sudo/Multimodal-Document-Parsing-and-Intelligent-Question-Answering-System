#!/usr/bin/env bash
# ============================================================
# 完整评测一键脚本（对齐开题报告 §四（二）消融实验）
#
# 运行内容：
#   1) DocVQA 全 5 组消融   （需要 DocVQA 图像与 JSON）
#   2) ChartQA 全 5 组消融  （需要 ChartQA 图像与 JSON）
#   3) 自建中文集全 5 组消融（需要 data/custom_zh）
#
# 通过环境变量控制输入目录，避免硬编码：
#   DOCVQA_JSON / DOCVQA_IMAGES
#   CHARTQA_JSON / CHARTQA_IMAGES
#   CUSTOM_ZH_JSON / CUSTOM_ZH_DOCS
#   MAX_SAMPLES（每个数据集最多跑多少条，默认 50，开发期建议）
# ============================================================
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

MAX_SAMPLES="${MAX_SAMPLES:-50}"
TOP_K="${TOP_K:-5}"
RESULTS_DIR="${RESULTS_DIR:-results}"
mkdir -p "$RESULTS_DIR"

echo "============================================================"
echo "完整评测启动"
echo "  PROJECT_ROOT = $PROJECT_ROOT"
echo "  MAX_SAMPLES  = $MAX_SAMPLES"
echo "  TOP_K        = $TOP_K"
echo "  RESULTS_DIR  = $RESULTS_DIR"
echo "============================================================"

run_if_present() {
    local name=$1
    local data=$2
    local docs=$3
    local extra_arg=$4   # --documents or --images
    local out="$RESULTS_DIR/ablation_${name}.json"

    if [ -f "$data" ] && [ -d "$docs" ]; then
        echo ""
        echo "[$name] 开始 5 组消融"
        python evaluation/compare_rag_modes.py \
            --data "$data" \
            $extra_arg "$docs" \
            --output "$out" \
            --max-samples "$MAX_SAMPLES" \
            --top-k "$TOP_K"
        echo "[$name] 完成 -> $out"
    else
        echo "[$name] 跳过（缺少 $data 或 $docs）"
    fi
}

# 1) DocVQA（每个样本图像是单图，可以把 --documents 指向图像目录）
DOCVQA_JSON="${DOCVQA_JSON:-data/docvqa/val.json}"
DOCVQA_IMAGES="${DOCVQA_IMAGES:-data/docvqa/documents}"
run_if_present "docvqa" "$DOCVQA_JSON" "$DOCVQA_IMAGES" "--documents"

# 2) ChartQA
CHARTQA_JSON="${CHARTQA_JSON:-data/chartqa/test.json}"
CHARTQA_IMAGES="${CHARTQA_IMAGES:-data/chartqa/images}"
run_if_present "chartqa" "$CHARTQA_JSON" "$CHARTQA_IMAGES" "--documents"

# 3) 自建中文集
CUSTOM_ZH_JSON="${CUSTOM_ZH_JSON:-data/custom_zh/benchmark.json}"
CUSTOM_ZH_DOCS="${CUSTOM_ZH_DOCS:-data/custom_zh/documents}"
run_if_present "custom_zh" "$CUSTOM_ZH_JSON" "$CUSTOM_ZH_DOCS" "--documents"

echo ""
echo "============================================================"
echo "全部完成。所有结果位于：$RESULTS_DIR/"
echo "  ablation_docvqa.json / .md"
echo "  ablation_chartqa.json / .md"
echo "  ablation_custom_zh.json / .md"
echo "============================================================"
