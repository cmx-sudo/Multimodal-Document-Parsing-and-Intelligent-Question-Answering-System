#!/usr/bin/env python3
"""
RAG 消融对比实验脚本

对齐开题报告 §四（二）消融实验设计（5 组对照）：
- Baseline         : 不做版面分析；OCR 纯文本 + 文本向量检索
- +Layout          : 启用 PP-Structure 版面分块；文本向量检索
- +Tags            : +Layout 基础上启用语义标签自动生成（doc2query）
- +Image           : +Layout 基础上把图像送 VLM 生成
- Full             : 完整多模态：版面 + 标签 + 图像 + 混合检索

对齐 §三（四）评测指标体系：
- ANLS / Exact Match / Token-F1 / Relaxed Accuracy
- Recall@5 / Recall@10 / MRR
- Citation Accuracy
- 平均端到端延迟 / 总 token / 总成本（元）/ 单次平均成本

支持的数据集格式（JSON）：
[
  {
    "doc": "doc_a.pdf",            # 相对 --documents 的路径
    "question": "...",
    "answer": "...",                # 单参考
    "answers": ["...", "..."],      # 可选：多参考（用于 ANLS）
    "is_chart": false,              # 可选：触发 ChartQA Relaxed Acc
    "relevant_pages": [3, 4]        # 可选：用于 Recall@K / MRR / Citation Acc
  },
  ...
]
"""

import argparse
import asyncio
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from app.core import logger, get_tracker
from app.services.parser import DocumentParser
from app.services.chunker import SmartChunker
from app.services.retriever import LangChainRetriever
from app.services.generator import LangChainGenerator
from evaluation.metrics import (
    EvaluationResult,
    parse_citations_from_answer,
)


@dataclass
class RAGConfig:
    name: str
    label: str
    use_layout: bool
    use_images: bool
    use_tags: bool
    use_bm25: bool
    description: str


EXPERIMENT_CONFIGS: List[RAGConfig] = [
    RAGConfig(
        name="baseline",
        label="Baseline",
        use_layout=False,
        use_images=False,
        use_tags=False,
        use_bm25=False,
        description="纯文本 RAG（OCR 文本 + FAISS 文本向量检索）",
    ),
    RAGConfig(
        name="layout",
        label="+Layout",
        use_layout=True,
        use_images=False,
        use_tags=False,
        use_bm25=False,
        description="增加版面信息（PP-Structure 按区域分块）",
    ),
    RAGConfig(
        name="tags",
        label="+Tags",
        use_layout=True,
        use_images=False,
        use_tags=True,
        use_bm25=True,
        description="+Layout + 语义标签自动生成（doc2query）+ BM25 混合检索",
    ),
    RAGConfig(
        name="image",
        label="+Image",
        use_layout=True,
        use_images=True,
        use_tags=False,
        use_bm25=False,
        description="+Layout + 图像直送 VLM 生成（VisRAG 思路）",
    ),
    RAGConfig(
        name="full",
        label="Full",
        use_layout=True,
        use_images=True,
        use_tags=True,
        use_bm25=True,
        description="完整多模态 + 标签 + 混合检索 + RRF 融合",
    ),
]


# ====================== 实验运行 ======================
async def run_one_config(
    config: RAGConfig,
    test_samples: List[Dict[str, Any]],
    documents_dir: Path,
    top_k: int = 5,
) -> Dict[str, Any]:
    """在一个配置下跑所有样本"""
    banner = "=" * 60
    logger.info(f"\n{banner}\n实验: {config.label}\n描述: {config.description}\n{banner}")

    parser = DocumentParser(use_layout_analysis=config.use_layout)
    chunker = SmartChunker(enable_auto_tagging=config.use_tags)
    retriever = LangChainRetriever(
        use_bm25=config.use_bm25,
        dense_weight=0.7 if config.use_bm25 else 1.0,
        sparse_weight=0.3 if config.use_bm25 else 0.0,
    )
    generator = LangChainGenerator(include_images=config.use_images)

    get_tracker().reset()
    result = EvaluationResult()

    # 按文档分组以减少重复解析
    by_doc: Dict[str, List[Dict[str, Any]]] = {}
    for s in test_samples:
        by_doc.setdefault(s["doc"], []).append(s)

    for doc_rel, samples in by_doc.items():
        doc_path = documents_dir / doc_rel
        if not doc_path.exists():
            logger.warning(f"文档不存在，跳过: {doc_path}")
            continue

        try:
            document = parser.parse(doc_path)
            document = chunker.chunk_document(document)
            retriever.index_document(document)
        except Exception as e:
            logger.error(f"文档处理失败 {doc_path}: {e}")
            continue

        for s in samples:
            question = s["question"]
            ground_truth = s.get("answer", s.get("answers", [""])[0])
            all_answers = s.get("answers", [ground_truth])
            is_chart = bool(s.get("is_chart", False))
            relevant_pages = s.get("relevant_pages", []) or None

            t0 = time.time()
            try:
                retrieved = retriever.retrieve(question, top_k=top_k)
                retrieved_pages = [c.page_num for c in retrieved]

                response = await generator.generate(
                    question=question,
                    retrieved_chunks=retrieved,
                    document_name=document.name,
                )
                prediction = response.answer
                tokens_used = response.tokens_used
                model_used = response.model_used

            except Exception as e:
                logger.error(f"样本失败: {e}")
                prediction = ""
                tokens_used = 0
                model_used = generator.model
                retrieved_pages = []

            latency_ms = (time.time() - t0) * 1000

            pred_citations = parse_citations_from_answer(prediction)["pages"]

            result.add_sample(
                question=question,
                prediction=prediction,
                ground_truth=ground_truth,
                all_answers=all_answers,
                is_chart=is_chart,
                retrieved_pages=retrieved_pages,
                relevant_pages=relevant_pages,
                tokens_used=tokens_used,
                model_used=model_used,
                latency_ms=latency_ms,
                citations=pred_citations,
                doc=doc_rel,
            )

        # 释放当前文档
        try:
            retriever.remove_document(document.id)
        except Exception:
            pass

    metrics = result.compute_metrics()
    tracker = get_tracker()
    metrics["tracker_total_tokens"] = tracker.total_tokens
    metrics["tracker_total_cost_rmb"] = round(tracker.total_cost_rmb, 4)
    metrics["tracker_breakdown"] = tracker.breakdown()

    logger.info(
        f"实验 {config.label} 完成: ANLS={metrics.get('anls')} | "
        f"F1={metrics.get('f1')} | Recall@5={metrics.get('recall@5')} | "
        f"Cost={metrics.get('tracker_total_cost_rmb')}元"
    )
    return {
        "config": config.name,
        "label": config.label,
        "description": config.description,
        "metrics": metrics,
        "samples": result.samples,
    }


# ====================== 对比报告 ======================
def generate_comparison_report(results: List[Dict[str, Any]]) -> str:
    """生成 markdown 对比报告"""
    lines: List[str] = [
        "# 多模态 RAG 消融实验报告",
        "",
        "对齐《开题报告》§四（二）的 5 组对照与 §三（四）评测指标体系。",
        "",
        "## 综合指标对比",
        "",
        "| 配置 | ANLS | EM | F1 | Relaxed | R@5 | R@10 | MRR | Cite-Acc | 延迟(ms) | 总Cost(元) |",
        "|------|------|----|----|---------|-----|------|-----|----------|----------|------------|",
    ]

    def _fmt(v, d=4):
        if v is None:
            return "-"
        if isinstance(v, float):
            return f"{v:.{d}f}"
        return str(v)

    for r in results:
        m = r.get("metrics", {})
        lines.append(
            "| {label} | {anls} | {em} | {f1} | {rax} | {r5} | {r10} | {mrr} | {ca} | {lat} | {cost} |".format(
                label=r["label"],
                anls=_fmt(m.get("anls")),
                em=_fmt(m.get("exact_match")),
                f1=_fmt(m.get("f1")),
                rax=_fmt(m.get("relaxed_accuracy")),
                r5=_fmt(m.get("recall@5")),
                r10=_fmt(m.get("recall@10")),
                mrr=_fmt(m.get("mrr")),
                ca=_fmt(m.get("citation_accuracy")),
                lat=_fmt(m.get("avg_latency_ms"), 0),
                cost=_fmt(m.get("tracker_total_cost_rmb"), 4),
            )
        )

    # 相对基线的提升
    if len(results) >= 2:
        baseline = results[0]
        bl_anls = baseline["metrics"].get("anls")
        if bl_anls and bl_anls > 0:
            lines += ["", "## 相对 Baseline 的 ANLS 提升", ""]
            lines += ["| 配置 | ΔANLS | 提升幅度 |", "|------|-------|----------|"]
            for r in results:
                cur = r["metrics"].get("anls") or 0
                d = cur - bl_anls
                lines.append(
                    f"| {r['label']} | {d:+.4f} | {(d/bl_anls*100):+.1f}% |"
                )

    lines += ["", "## 配置说明", ""]
    for c in EXPERIMENT_CONFIGS:
        lines.append(f"- **{c.label}** ({c.name}): {c.description}")

    lines += [
        "",
        "## 研究问题（对应开题报告 §四（二）Q1-Q4）",
        "",
        "- **Q1（版面信息是否能改善检索召回？）**：对比 Baseline vs +Layout 的 Recall@5/10 与 ANLS。",
        "- **Q2（语义标签 doc2query 的同义词召回提升？）**：对比 +Layout vs +Tags 的 Recall@5。",
        "- **Q3（视觉图像信息对带图表文档的贡献？）**：对比 +Layout vs +Image 的 Relaxed Accuracy（ChartQA 部分）。",
        "- **Q4（混合检索 + 重排 vs 单一稠密的提升？）**：对比 Baseline vs Full 的 R@5/MRR。",
    ]
    return "\n".join(lines)


# ====================== 入口 ======================
async def run_all(
    data_path: str,
    documents_dir: str,
    output_path: str,
    max_samples: int,
    top_k: int,
    only_configs: Optional[List[str]] = None,
):
    with open(data_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    samples = raw.get("data", raw)[:max_samples] if max_samples else raw.get("data", raw)

    documents_dir = Path(documents_dir)
    logger.info(f"加载 {len(samples)} 个测试样本（来自 {data_path}）")

    configs = EXPERIMENT_CONFIGS
    if only_configs:
        configs = [c for c in EXPERIMENT_CONFIGS if c.name in only_configs]

    results: List[Dict[str, Any]] = []
    for cfg in configs:
        r = await run_one_config(cfg, samples, documents_dir, top_k=top_k)
        results.append(r)

    report_md = generate_comparison_report(results)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            {"experiments": results, "report_md": report_md},
            f,
            ensure_ascii=False,
            indent=2,
        )

    # 同时写一份 markdown 报告便于直接看
    md_path = output_path.with_suffix(".md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(report_md)

    logger.info(f"\n{report_md}")
    logger.info(f"\n结果 JSON: {output_path}\n结果 MD:  {md_path}")


async def main():
    p = argparse.ArgumentParser(description="多模态 RAG 消融实验")
    p.add_argument("--data", required=True, help="测试集 JSON 文件路径")
    p.add_argument("--documents", required=True, help="文档目录（与 data 中 doc 字段相对）")
    p.add_argument("--output", default="results/ablation.json", help="结果输出路径")
    p.add_argument("--max-samples", type=int, default=0, help="0 表示全部")
    p.add_argument("--top-k", type=int, default=5, help="检索 Top-K")
    p.add_argument(
        "--configs",
        nargs="*",
        choices=[c.name for c in EXPERIMENT_CONFIGS],
        default=None,
        help="仅运行指定配置（默认全部）",
    )
    args = p.parse_args()

    await run_all(
        data_path=args.data,
        documents_dir=args.documents,
        output_path=args.output,
        max_samples=args.max_samples,
        top_k=args.top_k,
        only_configs=args.configs,
    )


if __name__ == "__main__":
    asyncio.run(main())
