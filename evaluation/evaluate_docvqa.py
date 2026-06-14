#!/usr/bin/env python3
"""
DocVQA 评测脚本

对齐开题报告 §四（一）评测数据集：在 DocVQA 测试集采样 1,000 条评测，
覆盖表单、报告等文档类型。

期望数据格式（与 DocVQA 官方 JSON 一致）：
{
  "data": [
    {
      "questionId": ...,
      "question": "...",
      "image": "documents/xxx.png",   # 图像相对路径
      "answers": ["...", "..."]
    },
    ...
  ]
}

输出：
- results/docvqa.json   ：包含全部样本的明细与聚合指标
- results/docvqa.md     ：人类可读的报告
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


class DocVQAEvaluator:
    def __init__(
        self,
        use_layout: bool = True,
        use_images: bool = True,
        use_tags: bool = False,
        use_bm25: bool = True,
        top_k: int = 5,
    ):
        self.use_layout = use_layout
        self.use_images = use_images
        self.use_tags = use_tags
        self.top_k = top_k

        self.parser = DocumentParser(use_layout_analysis=use_layout)
        self.chunker = SmartChunker(enable_auto_tagging=use_tags)
        self.retriever = LangChainRetriever(
            use_bm25=use_bm25,
            dense_weight=0.7 if use_bm25 else 1.0,
            sparse_weight=0.3 if use_bm25 else 0.0,
        )
        self.generator = LangChainGenerator(include_images=use_images)

    async def evaluate_one(
        self, image_path: Path, question: str, answers: List[str]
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
            data = json.load(f)
        samples = data.get("data", data)
        if max_samples:
            samples = samples[:max_samples]

        logger.info(f"DocVQA：评测 {len(samples)} 个样本")
        get_tracker().reset()
        result = EvaluationResult()
        images_dir = Path(images_dir)

        for sample in tqdm(samples, desc="DocVQA"):
            question = sample.get("question", "")
            answers = sample.get("answers") or [sample.get("answer", "")]
            image_rel = sample.get("image") or sample.get("image_id", "")
            image_path = images_dir / image_rel
            if not image_path.exists():
                # 尝试加扩展名
                for ext in (".png", ".jpg", ".jpeg"):
                    if (images_dir / f"{image_rel}{ext}").exists():
                        image_path = images_dir / f"{image_rel}{ext}"
                        break
            if not image_path.exists():
                logger.warning(f"图像缺失: {image_path}")
                continue

            outcome = await self.evaluate_one(image_path, question, answers)

            result.add_sample(
                question=question,
                prediction=outcome["prediction"],
                ground_truth=answers[0] if answers else "",
                all_answers=answers,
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
            f.write("# DocVQA 评测结果\n\n")
            f.write(result.summary_table())
            f.write("\n")

        logger.info(f"DocVQA 完成\n{result.summary_table()}")
        logger.info(f"明细: {out}\n报告: {md_path}")
        return metrics


async def main():
    p = argparse.ArgumentParser(description="DocVQA 评测")
    p.add_argument("--data", required=True, help="DocVQA JSON")
    p.add_argument("--images", required=True, help="图像目录")
    p.add_argument("--output", default="results/docvqa.json")
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--no-layout", action="store_true")
    p.add_argument("--no-images", action="store_true")
    p.add_argument("--use-tags", action="store_true")
    p.add_argument("--top-k", type=int, default=5)
    args = p.parse_args()

    evaluator = DocVQAEvaluator(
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
