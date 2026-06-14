#!/usr/bin/env python3
"""
ChartQA 评测脚本

对齐开题报告 §四（一）评测数据集：在 ChartQA 测试集采样 500 条评测，
包含人工标注与机器生成两种题型。主指标为 Relaxed Accuracy
（数值答案误差 <= 5% 视为正确）。

期望数据格式（与 ChartQA 官方 JSON 一致 / 简化）：
[
  {
    "imgname": "xxx.png",       # 相对 --images 的图像路径
    "query":   "...",
    "label":   "..."            # 唯一参考答案
  },
  ...
]

或：
{
  "data": [
    {"imgname": "...", "query": "...", "label": "..."}, ...
  ]
}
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


class ChartQAEvaluator:
    def __init__(
        self,
        use_layout: bool = True,
        use_images: bool = True,
        use_tags: bool = False,
        top_k: int = 3,
    ):
        self.use_layout = use_layout
        self.use_images = use_images
        self.use_tags = use_tags
        self.top_k = top_k

        self.parser = DocumentParser(use_layout_analysis=use_layout)
        self.chunker = SmartChunker(enable_auto_tagging=use_tags)
        # ChartQA 单图问答场景，BM25 收益不大，默认仅向量
        self.retriever = LangChainRetriever(
            use_bm25=False, dense_weight=1.0, sparse_weight=0.0
        )
        self.generator = LangChainGenerator(include_images=use_images)

    async def evaluate_one(
        self, image_path: Path, question: str, answer: str
    ) -> Dict[str, Any]:
        t0 = time.time()
        try:
            document = self.parser.parse(image_path)
            document = self.chunker.chunk_document(document)
            self.retriever.index_document(document)

            retrieved = self.retriever.retrieve(question, top_k=self.top_k)
            response = await self.generator.generate(
                question=question,
                retrieved_chunks=retrieved,
                document_name=document.name,
            )
            prediction = response.answer
            tokens = response.tokens_used
            model = response.model_used

            try:
                self.retriever.remove_document(document.id)
            except Exception:
                pass
        except Exception as e:
            logger.error(f"样本失败: {e}")
            prediction = ""
            tokens = 0
            model = self.generator.model
            retrieved = []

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
        images_dir: str,
        output_path: str,
        max_samples: Optional[int] = None,
    ):
        with open(data_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        samples = raw.get("data", raw)
        if max_samples:
            samples = samples[:max_samples]

        logger.info(f"ChartQA：评测 {len(samples)} 个样本")
        get_tracker().reset()
        result = EvaluationResult()
        images_dir = Path(images_dir)

        for sample in tqdm(samples, desc="ChartQA"):
            question = sample.get("query") or sample.get("question", "")
            answer = sample.get("label") or sample.get("answer", "")
            image_rel = sample.get("imgname") or sample.get("image", "")
            image_path = images_dir / image_rel
            if not image_path.exists():
                logger.warning(f"图像缺失: {image_path}")
                continue

            outcome = await self.evaluate_one(image_path, question, answer)
            result.add_sample(
                question=question,
                prediction=outcome["prediction"],
                ground_truth=answer,
                all_answers=[answer],
                is_chart=True,
                tokens_used=outcome["tokens"],
                model_used=outcome["model"],
                latency_ms=outcome["latency_ms"],
                citations=outcome["citations"],
                image=image_rel,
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
            f.write("# ChartQA 评测结果\n\n")
            f.write(result.summary_table())
            f.write("\n")

        logger.info(f"ChartQA 完成\n{result.summary_table()}")
        logger.info(f"明细: {out}\n报告: {md_path}")
        return metrics


async def main():
    p = argparse.ArgumentParser(description="ChartQA 评测")
    p.add_argument("--data", required=True, help="ChartQA JSON")
    p.add_argument("--images", required=True, help="图像目录")
    p.add_argument("--output", default="results/chartqa.json")
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--no-layout", action="store_true")
    p.add_argument("--no-images", action="store_true")
    p.add_argument("--use-tags", action="store_true")
    p.add_argument("--top-k", type=int, default=3)
    args = p.parse_args()

    evaluator = ChartQAEvaluator(
        use_layout=not args.no_layout,
        use_images=not args.no_images,
        use_tags=args.use_tags,
        top_k=args.top_k,
    )
    await evaluator.evaluate_dataset(
        data_path=args.data,
        images_dir=args.images,
        output_path=args.output,
        max_samples=args.max_samples,
    )


if __name__ == "__main__":
    asyncio.run(main())
