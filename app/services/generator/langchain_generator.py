"""基于 LangChain 的回答生成器。"""

import time
import base64
from typing import List, Dict, Any, Optional
from pathlib import Path

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, SystemMessage

from app.core import logger, settings, get_tracker
from app.models import QueryResponse, Citation, RetrievedChunk
from .citation_utils import extract_citations


# 系统提示词
SYSTEM_TEMPLATE = """你是一个专业的文档问答助手。根据提供的文档内容回答用户问题。

要求：
1. 基于提供的文档内容准确回答问题
2. 如果文档中没有相关信息，诚实说明
3. 在回答中使用引用标记 [Page X] 或 [Figure Y] / [Table Z] 标注信息来源
4. 回答要简洁清晰，结构化呈现
5. 如果涉及数据或数字，确保准确引用"""

# 用户提示词模板
USER_TEMPLATE = """文档：{document_name}

以下是从文档中检索到的相关内容：

{context}

---

用户问题：{question}

请基于上述文档内容回答问题。记得在回答中标注信息来源（如 [Page X]、[Figure Y]、[Table Z]）。"""


class LangChainGenerator:
    """基于 LangChain 的回答生成器"""
    
    def __init__(
        self,
        provider: str = None,
        model: str = None,
        api_key: str = None,
        base_url: str = None,
        include_images: bool = True,
        max_context_length: int = 8000,
    ):
        """
        初始化 LangChain 生成器
        
        Args:
            provider: VLM 提供商 (dashscope, openai, deepseek)
            model: 模型名称
            api_key: API 密钥
            base_url: API 基础 URL
            include_images: 是否包含图像
            max_context_length: 最大上下文长度
        """
        self.provider = provider or settings.VLM_PROVIDER
        self.model = model or settings.VLM_MODEL
        self.api_key = api_key or settings.VLM_API_KEY
        self.base_url = base_url or settings.VLM_BASE_URL
        self.include_images = include_images
        self.max_context_length = max_context_length
        
        self._llm = None
        self._chain = None
    
    @property
    def llm(self):
        """延迟加载 LLM"""
        if self._llm is None:
            self._llm = self._create_llm()
        return self._llm
    
    def _create_llm(self):
        """创建 LangChain LLM 实例"""
        if self.provider == "openai":
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(
                model=self.model,
                api_key=self.api_key,
                base_url=self.base_url if self.base_url else None,
                temperature=0.7,
                max_tokens=2000,
            )
        
        elif self.provider == "dashscope":
            # 阿里云百炼使用 OpenAI 兼容接口
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(
                model=self.model,
                api_key=self.api_key,
                base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                temperature=0.7,
                max_tokens=2000,
            )
        
        elif self.provider == "deepseek":
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(
                model=self.model,
                api_key=self.api_key,
                base_url=self.base_url or "https://api.siliconflow.cn/v1",
                temperature=0.7,
                max_tokens=2000,
            )
        
        else:
            raise ValueError(f"不支持的 VLM 提供商: {self.provider}")
    
    async def generate(
        self,
        question: str,
        retrieved_chunks: List[RetrievedChunk],
        document_name: str = "",
    ) -> QueryResponse:
        """
        生成回答
        
        Args:
            question: 用户问题
            retrieved_chunks: 检索到的文档块
            document_name: 文档名称
            
        Returns:
            查询响应
        """
        start_time = time.time()
        
        context = self._build_context(retrieved_chunks)

        gen_start = time.time()
        tokens_used = 0
        try:
            if self.include_images and self._has_images(retrieved_chunks):
                answer, tokens_used = await self._generate_with_images(
                    question, retrieved_chunks, document_name, context
                )
            else:
                prompt = ChatPromptTemplate.from_messages([
                    ("system", SYSTEM_TEMPLATE),
                    ("human", USER_TEMPLATE),
                ])
                msgs = prompt.format_messages(
                    question=question,
                    context=context,
                    document_name=document_name or "未知文档",
                )
                resp = await self.llm.ainvoke(msgs)
                answer = resp.content
                tokens_used = self._extract_tokens(resp)

        except Exception as e:
            logger.error(f"LangChain 生成失败: {e}")
            answer = f"抱歉，生成回答时遇到错误：{str(e)}"
            tokens_used = 0
        
        gen_time = (time.time() - gen_start) * 1000

        get_tracker().add(
            model=self.model,
            tokens=tokens_used,
            latency_ms=gen_time,
            purpose="generation",
        )
        
        # 提取引用信息
        citations = self._extract_citations(answer, retrieved_chunks, document_name)
        
        # 构建响应
        total_time = (time.time() - start_time) * 1000
        
        response = QueryResponse(
            question=question,
            answer=answer,
            citations=citations,
            retrieved_chunks=retrieved_chunks,
            retrieval_time_ms=0,
            generation_time_ms=gen_time,
            total_time_ms=total_time,
            model_used=self.model,
            tokens_used=tokens_used,
        )
        
        logger.info(
            f"LangChain 回答生成完成, 耗时 {gen_time:.0f}ms, tokens={tokens_used}"
        )
        return response
    
    async def _generate_with_images(
        self,
        question: str,
        retrieved_chunks: List[RetrievedChunk],
        document_name: str,
        context: str,
        max_images: int = 3,
    ) -> str:
        """使用图像生成回答（VisRAG 思路：图像直送 VLM）"""
        images: List[str] = []
        seen = set()

        for chunk in retrieved_chunks:
            for path_attr in (chunk.image_path, chunk.metadata.get("page_image_path") if chunk.metadata else None):
                if path_attr and path_attr not in seen and Path(path_attr).exists():
                    images.append(path_attr)
                    seen.add(path_attr)
                    if len(images) >= max_images:
                        break
            if len(images) >= max_images:
                break
        
        # 构建多模态消息
        content = []
        
        # 添加图像
        for img_path in images:
            try:
                with open(img_path, "rb") as f:
                    image_data = base64.b64encode(f.read()).decode("utf-8")
                
                suffix = Path(img_path).suffix.lower()
                media_type = {
                    ".jpg": "image/jpeg",
                    ".jpeg": "image/jpeg",
                    ".png": "image/png",
                }.get(suffix, "image/png")
                
                content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{media_type};base64,{image_data}"
                    }
                })
            except Exception as e:
                logger.warning(f"图像加载失败: {e}")
        
        # 添加文本
        prompt_text = USER_TEMPLATE.format(
            document_name=document_name or "未知文档",
            context=context,
            question=question,
        )
        content.append({"type": "text", "text": prompt_text})
        
        messages = [
            SystemMessage(content=SYSTEM_TEMPLATE),
            HumanMessage(content=content),
        ]
        
        response = await self.llm.ainvoke(messages)
        return response.content, self._extract_tokens(response)

    @staticmethod
    def _extract_tokens(response) -> int:
        """从 LangChain 响应里尽力提取 token 使用量"""
        try:
            usage = getattr(response, "usage_metadata", None) or getattr(
                response, "response_metadata", {}
            ).get("token_usage")
            if not usage:
                return 0
            if isinstance(usage, dict):
                return int(
                    usage.get("total_tokens")
                    or (usage.get("input_tokens", 0) + usage.get("output_tokens", 0))
                    or 0
                )
            return int(getattr(usage, "total_tokens", 0) or 0)
        except Exception:
            return 0
    
    def _has_images(self, chunks: List[RetrievedChunk]) -> bool:
        """检查是否有图像"""
        return any(
            chunk.image_path and Path(chunk.image_path).exists()
            for chunk in chunks
        )
    
    def _build_context(self, chunks: List[RetrievedChunk]) -> str:
        """构建上下文文本"""
        context_parts = []
        total_length = 0
        
        type_labels = {
            "text": "文本",
            "title": "标题",
            "table": "表格",
            "figure": "图表",
            "formula": "公式",
            "list": "列表",
        }
        
        for i, chunk in enumerate(chunks):
            type_label = type_labels.get(chunk.chunk_type, "内容")
            
            # 构建头部
            header = f"【参考 {i+1}】[{type_label}] [Page {chunk.page_num}]"
            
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
            
            chunk_text = f"{header}\n{content}"
            
            # 检查长度限制
            if total_length + len(chunk_text) > self.max_context_length:
                break
            
            context_parts.append(chunk_text)
            total_length += len(chunk_text)
        
        return "\n\n".join(context_parts)
    
    def _extract_citations(
        self,
        answer: str,
        chunks: List[RetrievedChunk],
        document_name: str,
    ) -> List[Citation]:
        return extract_citations(answer, chunks, document_name)


class LangChainRAGPipeline:
    """完整的 LangChain RAG 管道"""
    
    def __init__(
        self,
        retriever: 'LangChainRetriever' = None,
        generator: 'LangChainGenerator' = None,
    ):
        from .langchain_retriever import LangChainRetriever
        
        self.retriever = retriever or LangChainRetriever()
        self.generator = generator or LangChainGenerator()
    
    def index_document(self, document) -> int:
        """索引文档"""
        return self.retriever.index_document(document)
    
    async def query(
        self,
        question: str,
        top_k: int = 5,
        document_ids: List[str] = None,
        document_name: str = "",
    ) -> QueryResponse:
        """
        完整的 RAG 查询流程
        """
        start_time = time.time()
        
        # 检索
        retrieval_start = time.time()
        retrieved_chunks = self.retriever.retrieve(
            query=question,
            top_k=top_k,
            document_ids=document_ids,
        )
        retrieval_time = (time.time() - retrieval_start) * 1000
        
        if not retrieved_chunks:
            return QueryResponse(
                question=question,
                answer="抱歉，没有找到与问题相关的内容。",
                citations=[],
                retrieved_chunks=[],
                retrieval_time_ms=retrieval_time,
            )
        
        # 生成
        response = await self.generator.generate(
            question=question,
            retrieved_chunks=retrieved_chunks,
            document_name=document_name,
        )
        
        # 更新时间
        response.retrieval_time_ms = retrieval_time
        response.total_time_ms = (time.time() - start_time) * 1000
        
        return response
