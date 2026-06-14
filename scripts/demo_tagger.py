#!/usr/bin/env python3
"""
TagGenerator demo / 验证脚本

用法：
    # 离线降级模式（不调 API，用 jieba 抽取）
    python scripts/demo_tagger.py --offline

    # 在线模式（调用 LLM API 生成更高质量的标签）
    # 需先在 .env 中设置 VLM_API_KEY 与 VLM_PROVIDER
    python scripts/demo_tagger.py --online
"""

import argparse
import asyncio
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from app.models import DocumentChunk, ChunkType
from app.services.tagger import TagGenerator


SAMPLE_TEXTS = [
    (
        "苹果公司在 2024 年第三季度实现营业收入 1000 亿美元，"
        "同比增长 15%，其中 iPhone 业务贡献了 60% 的营收。"
    ),
    (
        "Transformer 架构由 Attention is All You Need 论文于 2017 年提出，"
        "采用自注意力机制替代了传统的 RNN 与 CNN 结构。"
    ),
    (
        "本文提出了一种新的检索增强生成方法，结合稠密向量检索与稀疏关键词检索，"
        "通过 RRF 融合多路结果，在 DocVQA 数据集上取得 SOTA 效果。"
    ),
]


def build_chunks() -> list[DocumentChunk]:
    """构造 demo 用的 chunk"""
    chunks = []
    for i, text in enumerate(SAMPLE_TEXTS):
        chunks.append(
            DocumentChunk(
                document_id="demo_doc",
                content=text,
                chunk_type=ChunkType.TEXT,
                page_num=i + 1,
                metadata={},
            )
        )
    return chunks


async def run(use_llm: bool):
    chunks = build_chunks()

    print("=" * 60)
    print("📄 原始 chunk 内容：")
    print("=" * 60)
    for i, c in enumerate(chunks):
        print(f"\n[Chunk {i + 1}] {c.content}")

    if use_llm:
        tagger = TagGenerator(enabled=True)
    else:
        tagger = _OfflineTagGenerator()

    await tagger.generate_tags_for_chunks(chunks)

    print("\n" + "=" * 60)
    print("🏷️  打完标签后：")
    print("=" * 60)
    for i, c in enumerate(chunks):
        tags = c.metadata.get("semantic_tags", [])
        print(f"\n[Chunk {i + 1}]")
        print(f"  标签: {tags}")
        print(f"  扩展后内容:\n  {c.content}")


class _OfflineTagGenerator(TagGenerator):
    """离线版本：强制使用 jieba 抽取，不调 LLM"""

    async def _generate_tags_one(self, content: str) -> list[str]:
        return self._fallback_extract(content)


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--online", action="store_true", help="使用 LLM API 生成（需要 .env 配置）")
    group.add_argument("--offline", action="store_true", help="使用 jieba 离线抽取（默认）")
    args = parser.parse_args()

    use_llm = args.online and not args.offline
    asyncio.run(run(use_llm=use_llm))


if __name__ == "__main__":
    main()
