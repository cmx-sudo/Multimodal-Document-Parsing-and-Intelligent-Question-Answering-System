"""
文档相关数据模型
"""

from enum import Enum
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field
from datetime import datetime
import uuid


class ChunkType(str, Enum):
    """文档块类型"""
    TEXT = "text"           # 普通文本段落
    TITLE = "title"         # 标题
    TABLE = "table"         # 表格
    FIGURE = "figure"       # 图表/图片
    FORMULA = "formula"     # 公式
    LIST = "list"           # 列表
    HEADER = "header"       # 页眉
    FOOTER = "footer"       # 页脚
    CAPTION = "caption"     # 图表标题


class BoundingBox(BaseModel):
    """边界框坐标"""
    x1: float = Field(..., description="左上角 x 坐标")
    y1: float = Field(..., description="左上角 y 坐标")
    x2: float = Field(..., description="右下角 x 坐标")
    y2: float = Field(..., description="右下角 y 坐标")
    
    @property
    def width(self) -> float:
        return self.x2 - self.x1
    
    @property
    def height(self) -> float:
        return self.y2 - self.y1
    
    @property
    def area(self) -> float:
        return self.width * self.height


class PageInfo(BaseModel):
    """页面信息"""
    page_num: int = Field(..., description="页码（从1开始）")
    width: float = Field(..., description="页面宽度")
    height: float = Field(..., description="页面高度")
    image_path: Optional[str] = Field(None, description="页面图像路径")


class DocumentChunk(BaseModel):
    """文档块"""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()), description="块唯一标识")
    document_id: str = Field(..., description="所属文档ID")
    
    # 内容信息
    content: str = Field(..., description="文本内容")
    chunk_type: ChunkType = Field(default=ChunkType.TEXT, description="块类型")
    
    # 位置信息
    page_num: int = Field(..., description="页码")
    bbox: Optional[BoundingBox] = Field(None, description="边界框")
    
    # 多模态信息
    image_path: Optional[str] = Field(None, description="图像路径（用于图表/公式）")
    table_data: Optional[Dict[str, Any]] = Field(None, description="表格结构化数据")
    
    # 元数据
    metadata: Dict[str, Any] = Field(default_factory=dict, description="额外元数据")
    
    # 向量（运行时填充）
    embedding: Optional[List[float]] = Field(None, description="向量嵌入", exclude=True)
    
    def to_retrieval_text(self) -> str:
        """生成用于检索的文本表示"""
        prefix = f"[{self.chunk_type.value.upper()}] [Page {self.page_num}]"
        return f"{prefix}\n{self.content}"
    
    def to_context_text(self) -> str:
        """生成用于上下文的文本表示"""
        type_label = {
            ChunkType.TEXT: "文本",
            ChunkType.TITLE: "标题",
            ChunkType.TABLE: "表格",
            ChunkType.FIGURE: "图表",
            ChunkType.FORMULA: "公式",
            ChunkType.LIST: "列表",
        }.get(self.chunk_type, "内容")
        
        return f"【{type_label} - 第{self.page_num}页】\n{self.content}"


class Document(BaseModel):
    """文档"""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()), description="文档唯一标识")
    name: str = Field(..., description="文档名称")
    file_path: str = Field(..., description="文件路径")
    file_type: str = Field(..., description="文件类型（pdf, png, jpg等）")
    
    # 页面信息
    total_pages: int = Field(default=0, description="总页数")
    pages: List[PageInfo] = Field(default_factory=list, description="页面列表")
    
    # 分块信息
    chunks: List[DocumentChunk] = Field(default_factory=list, description="文档块列表")
    
    # 统计信息
    chunk_count: int = Field(default=0, description="块数量")
    table_count: int = Field(default=0, description="表格数量")
    figure_count: int = Field(default=0, description="图表数量")
    
    # 时间戳
    created_at: datetime = Field(default_factory=datetime.now, description="创建时间")
    updated_at: datetime = Field(default_factory=datetime.now, description="更新时间")
    
    # 处理状态
    is_processed: bool = Field(default=False, description="是否已处理完成")
    processing_error: Optional[str] = Field(None, description="处理错误信息")
    
    def get_chunks_by_type(self, chunk_type: ChunkType) -> List[DocumentChunk]:
        """按类型获取块"""
        return [c for c in self.chunks if c.chunk_type == chunk_type]
    
    def get_chunks_by_page(self, page_num: int) -> List[DocumentChunk]:
        """按页码获取块"""
        return [c for c in self.chunks if c.page_num == page_num]
    
    def update_statistics(self):
        """更新统计信息"""
        self.chunk_count = len(self.chunks)
        self.table_count = len(self.get_chunks_by_type(ChunkType.TABLE))
        self.figure_count = len(self.get_chunks_by_type(ChunkType.FIGURE))
        self.updated_at = datetime.now()
