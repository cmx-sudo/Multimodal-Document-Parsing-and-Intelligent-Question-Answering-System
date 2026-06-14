#!/usr/bin/env python3
"""
自建中文测试集评测脚本

对齐开题报告 §四（一）：在自标注的 100 条中文长文档问答上评测。
相比 DocVQA / ChartQA 多出三组关键指标：
- Recall@5 / Recall@10  （需要 relevant_pages 标注）
- MRR                   （需要 relevant_pages 标注）
- Citation Accuracy     （回答中 [Page X] 是否与 relevant_pages 对齐）

输入格式见 data/custom_zh/README.md
"""

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from tqdm.asyncio import tqdm

from app.core import logger, get_tracker
from app.services.parser import DocumentParser
from app.services.chunker import SmartChunker
from app.services.retriever import LangChainRetriever
from app.services.generator import LangChainGenerator
from evaluation.metrics import EvaluationResult, parse_citations_from_answer


class CustomZhEvaluator:
    def __init__(
        self,
        use_layout: bool = True,
        use_images: bool = True,
        use_tags: bool = True,
        use_bm25: bool = True,
        top_k: int = 5,
    ):
        self.parser = DocumentParser(use_layout_analysis=use_layout)
        self.chunker = SmartChunker(enable_auto_tagging=use_tags)
        self.retriever = LangChainRetriever(
            use_bm25=use_bm25,
            dense_weight=0.7 if use_bm25 else 1.0,
            sparse_weight=0.3 if use_bm25 else 0.0,
        )
        self.generator = LangChainGenerator(include_images=use_images)
        self.top_k = top_k

        self._indexed_docs: Dict[str, Any] = {}

    def _get_or_index(self, doc_path: Path):
        key = str(doc_path)
        if key in self._indexed_docs:
            return self._indexed_docs[key]
        document = self.parser.parse(doc_path)
        document = self.chunker.chunk_document(document)
        self.retriever.index_document(document)
        self._indexed_docs[key] = document
        return document

    async def evaluate_one(
        self,
        document_id: str,
        document_name: str,
        question: str,
    ) -> Dict[str, Any]:
        t0 = time.time()
        try:
            retrieved = self.retriever.retrieve(
                question, top_k=self.top_k, document_ids=[document_id]
            )
            response = await self.generator.generate(
                question=question,
                retrieved_chunks=retrieved,
                document_name=document_name,
            )
            prediction = response.answer
            tokens = response.tokens_used
            model = response.model_used
        except Exception as e:
            logger.error(f"样本失败: {e}")
            prediction, tokens, model, retrieved = "", 0, self.generator.model, []

        latency_ms = (time.time() - t0) * 1000
        return {
            "prediction": prediction,
            "tokens": tokens,
            "model": model,
            "latency_ms": latency_ms,
            "retrieved_pages": [c.page_num for c in retrieved],
            "citations": parse_citations_from_answer(prediction)["pages"],
        }

    async def evaluate_dataset(
        self,
        data_path: str,
        documents_dir: str,
        output_path: str,
        max_samples: Optional[int] = None,
    ):
        with open(data_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        samples = raw.get("data", raw)
        if max_samples:
            samples = samples[:max_samples]

        logger.info(f"自建中文集：评测 {len(samples)} 个样本")
        get_tracker().reset()
        result = EvaluationResult()
        documents_dir = Path(documents_dir)

        # 按文档分组以减少重复解析
        by_doc: Dict[str, List[Dict[str, Any]]] = {}
        for s in samples:
            by_doc.setdefault(s["doc"], []).append(s)

        for doc_rel, group in tqdm(by_doc.items(), desc="文档"):
            doc_path = documents_dir / doc_rel
            if not doc_path.exists():
                logger.warning(f"文档缺失: {doc_path}")
                continue
            try:
                document = self._get_or_index(doc_path)
            except Exception as e:
                logger.error(f"文档处理失败 {doc_path}: {e}")
                continue

            for s in group:
                outcome = await self.evaluate_one(
                    document_id=document.id,
                    document_name=document.name,
                    question=s["question"],
                )

                result.add_sample(
                    question=s["question"],
                    prediction=outcome["prediction"],
                    ground_truth=s.get("answer", ""),
                    all_answers=s.get("answers") or [s.get("answer", "")],
                    is_chart=bool(s.get("is_chart", False)),
                    retrieved_pages=outcome["retrieved_pages"],
                    relevant_pages=s.get("relevant_pages") or None,
                    tokens_used=outcome["tokens"],
                    model_used=outcome["model"],
                    latency_ms=outcome["latency_ms"],
                    citations=outcome["citations"],
                    sample_id=s.get("id", ""),
                    category=s.get("category", ""),
                    doc=doc_rel,
                )

        metrics = result.compute_metrics()
        tracker = get_tracker()
        metrics["tracker_total_tokens"] = tracker.total_tokens
        metrics["tracker_total_cost_rmb"] = round(tracker.total_cost_rmb, 4)

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(result.to_dict(), f, ensure_ascii=False, indent=2)

        md_path = out.with_suffix(".md")
        with open(md_path, "w", encoding="utf-8") as f:
            f.write("# 自建中文测试集评测结果\n\n")
            f.write(result.summary_table())
            f.write("\n")

        logger.info(f"自建中文集完成\n{result.summary_table()}")
        logger.info(f"明细: {out}\n报告: {md_path}")
        return metrics


async def main():
    p = argparse.ArgumentParser(description="自建中文集评测")
    p.add_argument("--data", required=True, help="benchmark.json")
    p.add_argument("--documents", required=True, help="文档目录")
    p.add_argument("--output", default="results/custom_zh.json")
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--no-layout", action="store_true")
    p.add_argument("--no-images", action="store_true")
    p.add_argument("--no-tags", action="store_true")
    p.add_argument("--no-bm25", action="store_true")
    p.add_argument("--top-k", type=int, default=5)
    args = p.parse_args()

    evaluator = CustomZhEvaluator(
        use_layout=not args.no_layout,
        use_images=not args.no_images,
        use_tags=not args.no_tags,
        use_bm25=not args.no_bm25,
        top_k=args.top_k,
    )
    await evaluator.evaluate_dataset(
        data_path=args.data,
        documents_dir=args.documents,
        output_path=args.output,
        max_samples=args.max_samples,
    )


if __name__ == "__main__":
    asyncio.run(main())
