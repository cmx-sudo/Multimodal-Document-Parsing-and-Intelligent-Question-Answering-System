"""回答生成器：基于检索结果与 VLM 生成带引用的回答。"""

import time
from typing import List, Dict, Any, Optional

from app.core import logger, settings
from app.models import (
    QueryRequest, QueryResponse, Citation,
    RetrievedChunk, ChunkType
)
from .vlm_client import VLMClient
from .citation_utils import extract_citations


class AnswerGenerator:
    """回答生成器"""
    
    SYSTEM_PROMPT = """你是一个专业的文档问答助手。根据提供的文档内容回答用户问题。

要求：
1. 基于提供的文档内容准确回答问题
2. 如果文档中没有相关信息，诚实说明
3. 在回答中使用引用标记 [Page X] 或 [Figure Y] / [Table Z] 标注信息来源
4. 回答要简洁清晰，结构化呈现
5. 如果涉及数据或数字，确保准确引用

输出格式：
- 直接回答问题
- 使用 [Page X] 标注文字来源的页码
- 使用 [Figure X] 或 [Table X] 标注图表来源
"""

    def __init__(
        self,
        vlm_client: Optional[VLMClient] = None,
        include_images: bool = True,
        max_context_length: int = 8000,
    ):
        """
        初始化回答生成器
        
        Args:
            vlm_client: VLM 客户端
            include_images: 是否在提示中包含图像
            max_context_length: 最大上下文长度
        """
        self.vlm_client = vlm_client or VLMClient()
        self.include_images = include_images
        self.max_context_length = max_context_length
    
    async def generate(
        self,
        question: str,
        retrieved_chunks: List[RetrievedChunk],
        document_name: str = "",
    ) -> QueryResponse:
        """根据检索结果生成带引用的回答。"""
        start_time = time.time()

        context, images = self._build_context(retrieved_chunks)
        prompt = self._build_prompt(question, context, document_name)

        gen_start = time.time()
        try:
            if self.include_images and images:
                result = await self.vlm_client.chat(
                    messages=[
                        {"role": "system", "content": self.SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    images=images[:5],
                )
            else:
                result = await self.vlm_client.chat(
                    messages=[
                        {"role": "system", "content": self.SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                )
            
            answer = result["content"]
            tokens_used = result.get("usage", {}).get("total_tokens", 0)
            model_used = result.get("model", "")
            
        except Exception as e:
            logger.error(f"VLM 生成失败: {e}")
            answer = f"抱歉，生成回答时遇到错误：{str(e)}"
            tokens_used = 0
            model_used = ""
        
        gen_time = (time.time() - gen_start) * 1000
        citations = self._extract_citations(answer, retrieved_chunks, document_name)
        total_time = (time.time() - start_time) * 1000
        
        response = QueryResponse(
            question=question,
            answer=answer,
            citations=citations,
            retrieved_chunks=retrieved_chunks,
            retrieval_time_ms=0,
            generation_time_ms=gen_time,
            total_time_ms=total_time,
            model_used=model_used,
            tokens_used=tokens_used,
        )
        
        logger.info(f"回答生成完成, 耗时 {gen_time:.0f}ms, tokens: {tokens_used}")
        return response
    
    def _build_context(
        self, 
        chunks: List[RetrievedChunk]
    ) -> tuple[str, List[str]]:
        """
        构建上下文文本和图像列表
        
        Returns:
            (上下文文本, 图像路径列表)
        """
        context_parts = []
        images = []
        total_length = 0
        
        for i, chunk in enumerate(chunks):
            # 格式化块信息
            chunk_text = self._format_chunk(chunk, i + 1)
            
            # 检查长度限制
            if total_length + len(chunk_text) > self.max_context_length:
                break
            
            context_parts.append(chunk_text)
            total_length += len(chunk_text)
            
            # 收集图像
            if chunk.image_path and self.include_images:
                images.append(chunk.image_path)
        
        return "\n\n".join(context_parts), images
    
    def _format_chunk(self, chunk: RetrievedChunk, index: int) -> str:
        """格式化单个块"""
        type_labels = {
            "text": "文本",
            "title": "标题",
            "table": "表格",
            "figure": "图表",
            "formula": "公式",
            "list": "列表",
        }
        
        type_label = type_labels.get(chunk.chunk_type, "内容")
        
        # 构建头部
        header = f"【参考 {index}】[{type_label}] [Page {chunk.page_num}]"
        
        # 添加图表/表格编号
        if chunk.metadata:
            if "figure_id" in chunk.metadata:
                header += f" [{chunk.metadata['figure_id']}]"
            if "table_id" in chunk.metadata:
                header += f" [{chunk.metadata['table_id']}]"
        
        # 格式化内容
        content = chunk.content
        if len(content) > 1000:
            content = content[:1000] + "..."
        
        return f"{header}\n{content}"
    
    def _build_prompt(
        self, 
        question: str, 
        context: str,
        document_name: str = "",
    ) -> str:
        """构建完整提示"""
        doc_info = f"文档：{document_name}\n\n" if document_name else ""
        
        prompt = f"""{doc_info}以下是从文档中检索到的相关内容：

{context}

---

用户问题：{question}

请基于上述文档内容回答问题。记得在回答中标注信息来源（如 [Page X]、[Figure Y]、[Table Z]）。"""
        
        return prompt
    
    def _extract_citations(
        self,
        answer: str,
        chunks: List[RetrievedChunk],
        document_name: str,
    ) -> List[Citation]:
        return extract_citations(answer, chunks, document_name)
    
    async def generate_with_chain_of_thought(
        self,
        question: str,
        retrieved_chunks: List[RetrievedChunk],
        document_name: str = "",
    ) -> QueryResponse:
        """
        使用思维链生成更准确的回答
        
        先分析问题需要什么信息，再检查检索内容是否足够
        """
        # 第一步：分析问题
        analysis_prompt = f"""分析以下问题，确定需要从文档中找到什么信息：

问题：{question}

请列出：
1. 问题的类型（事实查询/比较分析/趋势分析等）
2. 需要找到的关键信息
3. 可能涉及的文档区域（文本/表格/图表）"""
        
        try:
            analysis = await self.vlm_client.generate(
                analysis_prompt,
                system_prompt="你是一个问题分析专家。"
            )
        except:
            analysis = ""
        
        # 第二步：基于分析生成回答
        context, images = self._build_context(retrieved_chunks)
        
        enhanced_prompt = f"""文档：{document_name}

问题分析：
{analysis}

相关文档内容：
{context}

---

用户问题：{question}

请基于问题分析和文档内容，给出准确的回答。记得标注信息来源。"""
        
        gen_start = time.time()
        
        try:
            if self.include_images and images:
                result = await self.vlm_client.chat(
                    messages=[
                        {"role": "system", "content": self.SYSTEM_PROMPT},
                        {"role": "user", "content": enhanced_prompt},
                    ],
                    images=images[:5],
                )
            else:
                result = await self.vlm_client.chat(
                    messages=[
                        {"role": "system", "content": self.SYSTEM_PROMPT},
                        {"role": "user", "content": enhanced_prompt},
                    ],
                )
            
            answer = result["content"]
            tokens_used = result.get("usage", {}).get("total_tokens", 0)
            model_used = result.get("model", "")
            
        except Exception as e:
            logger.error(f"VLM 生成失败: {e}")
            answer = f"抱歉，生成回答时遇到错误：{str(e)}"
            tokens_used = 0
            model_used = ""
        
        gen_time = (time.time() - gen_start) * 1000
        citations = self._extract_citations(answer, retrieved_chunks, document_name)
        
        return QueryResponse(
            question=question,
            answer=answer,
            citations=citations,
            retrieved_chunks=retrieved_chunks,
            generation_time_ms=gen_time,
            model_used=model_used,
            tokens_used=tokens_used,
        )
