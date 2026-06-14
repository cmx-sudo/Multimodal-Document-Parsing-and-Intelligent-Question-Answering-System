"""
查询相关数据模型
"""

from typing import Optional, List, Literal
from pydantic import BaseModel, Field


class Citation(BaseModel):
    """引用信息"""
    chunk_id: str = Field(..., description="引用的块ID")
    document_id: str = Field(..., description="文档ID")
    document_name: str = Field(..., description="文档名称")
    page_num: int = Field(..., description="页码")
    chunk_type: str = Field(..., description="块类型")
    content_preview: str = Field(..., description="内容预览（截断）")
    relevance_score: float = Field(..., description="相关性分数")
    
    # 可选：图表/表格引用
    figure_id: Optional[str] = Field(None, description="图表编号（如 Figure 1）")
    table_id: Optional[str] = Field(None, description="表格编号（如 Table 1）")


class RetrievedChunk(BaseModel):
    """检索到的块"""
    chunk_id: str
    document_id: str
    content: str
    chunk_type: str
    page_num: int
    score: float
    image_path: Optional[str] = None
    metadata: dict = Field(default_factory=dict)


class QueryRequest(BaseModel):
    """查询请求"""
    question: str = Field(..., description="用户问题", min_length=1, max_length=2000)
    document_ids: Optional[List[str]] = Field(None, description="限定查询的文档ID列表")
    top_k: int = Field(default=5, description="检索数量", ge=1, le=20)
    include_images: bool = Field(default=True, description="是否在回答中包含图像")
    language: Literal["zh", "en", "auto"] = Field(default="auto", description="回答语言")


class QueryResponse(BaseModel):
    """查询响应"""
    question: str = Field(..., description="原始问题")
    answer: str = Field(..., description="生成的回答")
    citations: List[Citation] = Field(default_factory=list, description="引用列表")
    retrieved_chunks: List[RetrievedChunk] = Field(default_factory=list, description="检索到的块")
    
    # 性能指标
    retrieval_time_ms: float = Field(default=0, description="检索耗时（毫秒）")
    generation_time_ms: float = Field(default=0, description="生成耗时（毫秒）")
    total_time_ms: float = Field(default=0, description="总耗时（毫秒）")
    
    # 调试信息
    model_used: str = Field(default="", description="使用的模型")
    tokens_used: int = Field(default=0, description="消耗的token数")


class DocumentUploadResponse(BaseModel):
    """文档上传响应"""
    document_id: str = Field(..., description="文档ID")
    document_name: str = Field(..., description="文档名称")
    total_pages: int = Field(..., description="总页数")
    chunk_count: int = Field(..., description="块数量")
    table_count: int = Field(..., description="表格数量")
    figure_count: int = Field(..., description="图表数量")
    processing_time_ms: float = Field(..., description="处理耗时（毫秒）")
    message: str = Field(default="文档处理成功", description="处理消息")
