"""
语义标签自动生成器（Document Expansion）

为每个 chunk 自动生成 3-5 个语义标签（同义词、相关概念、上位词），
拼接到 chunk 内容中，提升 BM25 在同义词查询场景下的召回率。

技术路线：doc2query 思路的轻量实现
- 用纯文本 LLM（默认 Qwen-Turbo，便宜）批量生成
- 失败时降级为基于 jieba 的关键词抽取
- 支持开关控制（默认关闭，避免不必要的 API 调用）
"""

import asyncio
import json
import re
from typing import List, Optional

from app.core import logger, settings
from app.models import DocumentChunk, ChunkType


# 系统提示词
SYSTEM_PROMPT = """你是一个专业的文档检索助手。
任务：为每个文档片段生成 3-5 个语义标签（同义词、相关概念、行业术语），用于改善关键词检索召回。

要求：
1. 标签必须是用户可能用到的常见查询词
2. 涵盖：同义词、近义词、上位概念、相关行业术语、英文/缩写对照
3. 不要生成过于宽泛的标签（如「内容」「信息」），也不要照抄原文里已有的词
4. 每个片段输出 3-5 个标签
5. 严格按 JSON 数组返回，不要解释

示例：
输入：「公司2024年Q3营收100亿，同比增长15%」
输出：["企业", "销售额", "收入", "财报", "业绩", "revenue"]
"""

USER_TEMPLATE = """请为以下文档片段生成 3-5 个语义标签：

\"\"\"{content}\"\"\"

只返回 JSON 数组，例如：["标签1", "标签2", "标签3"]"""


class TagGenerator:
    """语义标签自动生成器"""

    def __init__(
        self,
        provider: Optional[str] = None,
        model: str = "qwen-turbo",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        max_tags_per_chunk: int = 5,
        skip_short_chunks: int = 30,
        skip_intact_types: bool = True,
        concurrency: int = 5,
        enabled: bool = True,
    ):
        """
        初始化标签生成器

        Args:
            provider: LLM 提供商，默认沿用 settings.VLM_PROVIDER
            model: 文本模型名（推荐 qwen-turbo，便宜快）
            api_key: API key
            base_url: API base url
            max_tags_per_chunk: 单 chunk 最多生成标签数
            skip_short_chunks: 字符数 ≤ 此值的 chunk 跳过（标题/页码无意义）
            skip_intact_types: 是否跳过 figure/table/formula（这些给 caption 加标签即可）
            concurrency: 并发请求数
            enabled: 总开关，关掉就直接 no-op
        """
        self.provider = provider or settings.VLM_PROVIDER
        self.model = model
        self.api_key = api_key or settings.VLM_API_KEY
        self.base_url = base_url or settings.VLM_BASE_URL
        self.max_tags_per_chunk = max_tags_per_chunk
        self.skip_short_chunks = skip_short_chunks
        self.skip_intact_types = skip_intact_types
        self.concurrency = concurrency
        self.enabled = enabled

        self._llm = None

    @property
    def llm(self):
        """延迟加载 LLM"""
        if self._llm is None:
            self._llm = self._create_llm()
        return self._llm

    def _create_llm(self):
        """根据 provider 创建 LangChain 兼容的 LLM"""
        from langchain_openai import ChatOpenAI

        if self.provider == "dashscope":
            return ChatOpenAI(
                model=self.model,
                api_key=self.api_key,
                base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                temperature=0.3,
                max_tokens=200,
            )
        elif self.provider == "deepseek":
            return ChatOpenAI(
                model=self.model,
                api_key=self.api_key,
                base_url=self.base_url or "https://api.siliconflow.cn/v1",
                temperature=0.3,
                max_tokens=200,
            )
        else:
            return ChatOpenAI(
                model=self.model,
                api_key=self.api_key,
                base_url=self.base_url if self.base_url else None,
                temperature=0.3,
                max_tokens=200,
            )

    async def generate_tags_for_chunks(
        self, chunks: List[DocumentChunk]
    ) -> List[DocumentChunk]:
        """
        批量生成标签并写回 chunk
        - 标签存入 chunk.metadata["semantic_tags"]
        - 标签拼接到 chunk.content 末尾，BM25 / BGE-M3 都受益

        Args:
            chunks: 需要打标签的 chunk 列表

        Returns:
            写入标签后的 chunk 列表（同对象）
        """
        if not self.enabled:
            logger.info("TagGenerator 已禁用，跳过标签生成")
            return chunks

        # 筛选需要生成的 chunk
        targets = [c for c in chunks if self._needs_tagging(c)]
        if not targets:
            logger.info("无 chunk 需要生成标签")
            return chunks

        logger.info(f"开始为 {len(targets)} 个 chunk 生成语义标签...")

        semaphore = asyncio.Semaphore(self.concurrency)

        async def _one(chunk: DocumentChunk):
            async with semaphore:
                tags = await self._generate_tags_one(chunk.content)
                if tags:
                    chunk.metadata["semantic_tags"] = tags
                    chunk.content = (
                        chunk.content.rstrip()
                        + f"\n[相关词: {', '.join(tags)}]"
                    )
                return chunk

        await asyncio.gather(*[_one(c) for c in targets])

        logger.info(f"标签生成完成，已写入 {len(targets)} 个 chunk")
        return chunks

    def _needs_tagging(self, chunk: DocumentChunk) -> bool:
        """判断该 chunk 是否需要打标签"""
        if not chunk.content:
            return False
        if len(chunk.content.strip()) < self.skip_short_chunks:
            return False
        if self.skip_intact_types and chunk.chunk_type in (
            ChunkType.FIGURE,
            ChunkType.FORMULA,
            ChunkType.HEADER,
            ChunkType.FOOTER,
        ):
            return False
        return True

    async def _generate_tags_one(self, content: str) -> List[str]:
        """对单个 chunk 调 LLM 生成标签"""
        from langchain_core.messages import SystemMessage, HumanMessage

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=USER_TEMPLATE.format(content=content[:1500])),
        ]

        try:
            response = await self.llm.ainvoke(messages)
            text = response.content
            return self._parse_tags(text)
        except Exception as e:
            logger.warning(f"LLM 生成标签失败，降级到本地抽取: {e}")
            return self._fallback_extract(content)

    def _parse_tags(self, text: str) -> List[str]:
        """从 LLM 返回中提取 JSON 数组"""
        # 尝试找 [..] 形式的 JSON
        match = re.search(r"\[.*?\]", text, re.DOTALL)
        if match:
            try:
                tags = json.loads(match.group(0))
                if isinstance(tags, list):
                    cleaned = [
                        str(t).strip()
                        for t in tags
                        if isinstance(t, (str, int, float)) and str(t).strip()
                    ]
                    return cleaned[: self.max_tags_per_chunk]
            except json.JSONDecodeError:
                pass

        lines = [line.strip(" -*•\"'") for line in text.split("\n") if line.strip()]
        tags = [l for l in lines if 1 < len(l) < 30]
        return tags[: self.max_tags_per_chunk]

    def _fallback_extract(self, content: str) -> List[str]:
        """降级方案：用 jieba TF-IDF 抽关键词"""
        try:
            import jieba.analyse

            tags = jieba.analyse.extract_tags(
                content, topK=self.max_tags_per_chunk, withWeight=False
            )
            return list(tags)
        except Exception as e:
            logger.warning(f"jieba 关键词抽取也失败: {e}")
            return []

    def generate_tags_sync(
        self, chunks: List[DocumentChunk]
    ) -> List[DocumentChunk]:
        """同步版本，便于在非 async 上下文调用"""
        return asyncio.run(self.generate_tags_for_chunks(chunks))
