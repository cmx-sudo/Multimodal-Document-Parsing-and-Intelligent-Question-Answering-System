"""
智能分块器
根据版面分析结果进行语义分块，保留结构信息
"""

from typing import List, Optional, Tuple
import re

from app.core import logger, settings
from app.models import Document, DocumentChunk, ChunkType


class SmartChunker:
    """智能分块器"""
    
    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        respect_layout: bool = True,
        enable_auto_tagging: bool = False,
        tag_generator=None,
    ):
        """
        初始化智能分块器
        
        Args:
            chunk_size: 目标块大小（字符数）
            chunk_overlap: 块之间的重叠（字符数）
            respect_layout: 是否尊重版面边界（不跨区域分块）
            enable_auto_tagging: 是否启用语义标签自动生成（doc2query 思路）
            tag_generator: 已构造好的 TagGenerator 实例；若为 None 且启用，则用默认配置创建
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.respect_layout = respect_layout
        self.enable_auto_tagging = enable_auto_tagging
        self._tag_generator = tag_generator
    
    def chunk_document(self, document: Document) -> Document:
        """
        对文档进行智能分块
        
        Args:
            document: 原始文档
            
        Returns:
            分块后的文档
        """
        logger.info(f"开始分块文档: {document.name}, 原始块数: {len(document.chunks)}")
        
        new_chunks = []
        
        for chunk in document.chunks:
            if self._should_keep_intact(chunk):
                # 保持完整：表格、图表、公式、标题等
                new_chunks.append(chunk)
            else:
                # 文本块可能需要进一步分割
                split_chunks = self._split_text_chunk(chunk)
                new_chunks.extend(split_chunks)
        
        # 合并相邻的小块（PyMuPDF 文本块为行级，需打包成语义连贯的块）
        new_chunks = self._merge_small_chunks(new_chunks)
        
        document.chunks = new_chunks
        
        # 语义标签自动生成（Document Expansion）
        if self.enable_auto_tagging:
            tagger = self._get_tag_generator()
            if tagger is not None:
                try:
                    tagger.generate_tags_sync(document.chunks)
                except Exception as e:
                    logger.warning(f"标签生成失败（已跳过）: {e}")
        
        document.update_statistics()
        
        logger.info(f"分块完成: {len(new_chunks)} 个块")
        return document
    
    def _get_tag_generator(self):
        """延迟创建 TagGenerator，避免循环依赖与启动时强制 API 配置"""
        if self._tag_generator is not None:
            return self._tag_generator
        try:
            from app.services.tagger import TagGenerator
            self._tag_generator = TagGenerator(enabled=True)
            return self._tag_generator
        except Exception as e:
            logger.warning(f"无法创建 TagGenerator，自动标签已跳过: {e}")
            return None
    
    def _should_keep_intact(self, chunk: DocumentChunk) -> bool:
        """判断块是否应该保持完整"""
        # 这些类型的块保持完整
        intact_types = {
            ChunkType.TABLE,
            ChunkType.FIGURE,
            ChunkType.FORMULA,
            ChunkType.TITLE,
            ChunkType.CAPTION,
            ChunkType.HEADER,
            ChunkType.FOOTER,
        }
        
        if chunk.chunk_type in intact_types:
            return True
        
        # 短文本也保持完整
        if len(chunk.content) <= self.chunk_size:
            return True
        
        return False
    
    def _split_text_chunk(self, chunk: DocumentChunk) -> List[DocumentChunk]:
        """
        分割长文本块
        
        使用语义边界（段落、句子）进行分割
        """
        content = chunk.content
        
        if len(content) <= self.chunk_size:
            return [chunk]
        
        chunks = []
        
        # 首先按段落分割
        paragraphs = self._split_by_paragraphs(content)
        
        current_text = ""
        chunk_index = 0
        
        for para in paragraphs:
            # 如果当前段落本身就超长，需要按句子分割
            if len(para) > self.chunk_size:
                # 先处理当前累积的文本
                if current_text:
                    chunks.append(self._create_sub_chunk(
                        chunk, current_text.strip(), chunk_index
                    ))
                    chunk_index += 1
                    current_text = ""
                
                # 分割长段落
                sentences = self._split_by_sentences(para)
                for sent in sentences:
                    if len(current_text) + len(sent) > self.chunk_size:
                        if current_text:
                            chunks.append(self._create_sub_chunk(
                                chunk, current_text.strip(), chunk_index
                            ))
                            chunk_index += 1
                            # 保留重叠部分
                            current_text = self._get_overlap_text(current_text)
                        
                    current_text += sent + " "
            else:
                # 正常段落
                if len(current_text) + len(para) > self.chunk_size:
                    if current_text:
                        chunks.append(self._create_sub_chunk(
                            chunk, current_text.strip(), chunk_index
                        ))
                        chunk_index += 1
                        current_text = self._get_overlap_text(current_text)
                
                current_text += para + "\n\n"
        
        # 处理剩余文本
        if current_text.strip():
            chunks.append(self._create_sub_chunk(
                chunk, current_text.strip(), chunk_index
            ))
        
        return chunks if chunks else [chunk]
    
    def _split_by_paragraphs(self, text: str) -> List[str]:
        """按段落分割文本"""
        # 使用双换行或多个换行作为段落分隔符
        paragraphs = re.split(r'\n\s*\n', text)
        return [p.strip() for p in paragraphs if p.strip()]
    
    def _split_by_sentences(self, text: str) -> List[str]:
        """按句子分割文本"""
        # 中英文句子分隔符
        pattern = r'([。！？.!?]+[\s]*)'
        parts = re.split(pattern, text)
        
        sentences = []
        current = ""
        
        for part in parts:
            if re.match(pattern, part):
                current += part
                if current.strip():
                    sentences.append(current.strip())
                current = ""
            else:
                current += part
        
        if current.strip():
            sentences.append(current.strip())
        
        return sentences
    
    def _get_overlap_text(self, text: str) -> str:
        """获取重叠部分的文本"""
        if self.chunk_overlap <= 0:
            return ""
        
        # 尝试在句子边界处截取
        sentences = self._split_by_sentences(text)
        
        overlap_text = ""
        for sent in reversed(sentences):
            if len(overlap_text) + len(sent) <= self.chunk_overlap:
                overlap_text = sent + " " + overlap_text
            else:
                break
        
        return overlap_text.strip() + " " if overlap_text else ""
    
    def _create_sub_chunk(
        self, 
        original: DocumentChunk, 
        content: str, 
        index: int
    ) -> DocumentChunk:
        """创建子块"""
        return DocumentChunk(
            document_id=original.document_id,
            content=content,
            chunk_type=original.chunk_type,
            page_num=original.page_num,
            bbox=original.bbox,  # 继承原始边界框
            metadata={
                **original.metadata,
                "parent_chunk_id": original.id,
                "chunk_index": index,
            },
        )
    
    def _merge_small_chunks(
        self, 
        chunks: List[DocumentChunk],
        min_size: Optional[int] = None,
    ) -> List[DocumentChunk]:
        """合并相邻的文本块，按页打包至接近 chunk_size，提升检索连贯性"""
        if not chunks:
            return chunks
        
        target = min_size or self.chunk_size
        # 不参与合并的结构化块
        intact_types = (ChunkType.TABLE, ChunkType.FIGURE, ChunkType.FORMULA)
        
        merged = []
        current_chunk = None
        
        for chunk in chunks:
            if chunk.chunk_type in intact_types:
                if current_chunk:
                    merged.append(current_chunk)
                    current_chunk = None
                merged.append(chunk)
                continue
            
            if current_chunk is None:
                current_chunk = chunk
            elif (
                len(current_chunk.content) < target
                and current_chunk.page_num == chunk.page_num
            ):
                current_chunk.content += "\n" + chunk.content
            else:
                merged.append(current_chunk)
                current_chunk = chunk
        
        if current_chunk:
            merged.append(current_chunk)
        
        return merged
    
    def create_retrieval_chunks(
        self,
        document: Document,
        include_context: bool = True
    ) -> List[DocumentChunk]:
        """
        创建用于检索的块
        
        可以为每个块添加上下文信息（前后块的内容）
        
        Args:
            document: 文档
            include_context: 是否包含上下文
            
        Returns:
            检索用块列表
        """
        chunks = document.chunks
        
        if not include_context:
            return chunks
        
        retrieval_chunks = []
        
        for i, chunk in enumerate(chunks):
            # 获取上下文
            context_parts = []
            
            # 前一个块的摘要
            if i > 0 and chunks[i-1].page_num == chunk.page_num:
                prev_content = chunks[i-1].content[:100]
                context_parts.append(f"[上文] {prev_content}...")
            
            # 当前内容
            context_parts.append(chunk.content)
            
            # 后一个块的摘要
            if i < len(chunks) - 1 and chunks[i+1].page_num == chunk.page_num:
                next_content = chunks[i+1].content[:100]
                context_parts.append(f"[下文] ...{next_content}")
            
            # 创建新块
            new_chunk = DocumentChunk(
                id=chunk.id,
                document_id=chunk.document_id,
                content="\n".join(context_parts),
                chunk_type=chunk.chunk_type,
                page_num=chunk.page_num,
                bbox=chunk.bbox,
                image_path=chunk.image_path,
                table_data=chunk.table_data,
                metadata={
                    **chunk.metadata,
                    "original_content": chunk.content,
                    "has_context": True,
                },
            )
            retrieval_chunks.append(new_chunk)
        
        return retrieval_chunks
