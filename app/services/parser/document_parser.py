"""
文档解析器 - 主模块
整合 PDF 提取和版面分析，生成结构化的文档对象
"""

import time
from pathlib import Path
from typing import List, Optional, Union
from PIL import Image
import shutil

from app.core import logger, settings
from app.models import Document, DocumentChunk, ChunkType, PageInfo, BoundingBox
from .pdf_extractor import PDFExtractor
from .layout_analyzer import LayoutAnalyzer


class DocumentParser:
    """文档解析器"""
    
    def __init__(
        self,
        use_layout_analysis: bool = True,
        use_gpu: bool = False,
    ):
        """
        初始化文档解析器
        
        Args:
            use_layout_analysis: 是否使用版面分析
            use_gpu: 是否使用 GPU
        """
        self.use_layout_analysis = use_layout_analysis
        self.pdf_extractor = PDFExtractor()
        self.layout_analyzer = LayoutAnalyzer(
            use_gpu=use_gpu,
            use_paddleocr=use_layout_analysis
        )
    
    def parse(
        self,
        file_path: Union[str, Path],
        document_id: Optional[str] = None,
    ) -> Document:
        """
        解析文档
        
        Args:
            file_path: 文件路径
            document_id: 文档ID（可选，自动生成）
            
        Returns:
            解析后的文档对象
        """
        start_time = time.time()
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        # 创建文档对象
        doc = Document(
            name=file_path.name,
            file_path=str(file_path),
            file_type=file_path.suffix.lower().lstrip("."),
        )
        if document_id:
            doc.id = document_id
        
        logger.info(f"开始解析文档: {doc.name} (ID: {doc.id})")
        
        # 创建文档专属目录
        doc_dir = settings.IMAGES_DIR / doc.id
        doc_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            # 根据文件类型选择处理方式
            if doc.file_type == "pdf":
                self._parse_pdf(doc, file_path, doc_dir)
            elif doc.file_type in ("png", "jpg", "jpeg", "webp", "bmp"):
                self._parse_image(doc, file_path, doc_dir)
            else:
                raise ValueError(f"不支持的文件类型: {doc.file_type}")
            
            # 更新统计信息
            doc.update_statistics()
            doc.is_processed = True
            
            elapsed = (time.time() - start_time) * 1000
            logger.info(
                f"文档解析完成: {doc.name}, "
                f"共 {doc.total_pages} 页, {doc.chunk_count} 个块, "
                f"耗时 {elapsed:.0f}ms"
            )
            
        except Exception as e:
            doc.is_processed = False
            doc.processing_error = str(e)
            logger.error(f"文档解析失败: {e}")
            raise
        
        return doc
    
    def _parse_pdf(self, doc: Document, file_path: Path, doc_dir: Path):
        """解析 PDF 文档"""
        # 1. 提取页面图像
        pages = self.pdf_extractor.extract_pages(str(file_path), doc_dir)
        doc.pages = pages
        doc.total_pages = len(pages)
        
        # 2. 提取文本块（带位置）
        text_blocks = self.pdf_extractor.extract_text_blocks(str(file_path))
        has_text_layer = any(
            b.get("type") == "text" and b.get("text", "").strip()
            for b in text_blocks
        )
        # 仅当真正加载到 PaddleOCR/PP-Structure 引擎时才走版面分析
        layout_engine_ready = (
            self.layout_analyzer.use_paddleocr
            and self.layout_analyzer._structure_engine is not None
        )
        
        # 3. 创建文档块：
        #   - 有 PaddleOCR 引擎：走版面分析（识别表格/图表结构）
        #   - 无引擎但有文本层（数字版 PDF）：用 PyMuPDF 提取的真实文本
        #   - 无引擎且无文本层（扫描件）：退回版面分析占位
        if self.use_layout_analysis and layout_engine_ready:
            self._analyze_pages_with_layout(doc, pages, doc_dir)
        elif has_text_layer:
            self._create_chunks_from_text_blocks(doc, text_blocks)
        else:
            self._analyze_pages_with_layout(doc, pages, doc_dir)
        
        # 4. 提取嵌入图像
        embedded_images = self.pdf_extractor.extract_images(str(file_path), doc_dir / "embedded")
        self._process_embedded_images(doc, embedded_images)
    
    def _parse_image(self, doc: Document, file_path: Path, doc_dir: Path):
        """解析图像文档（单页）"""
        # 复制图像到文档目录
        dest_path = doc_dir / f"page_1{file_path.suffix}"
        shutil.copy(file_path, dest_path)
        
        # 获取图像尺寸
        with Image.open(file_path) as img:
            width, height = img.size
        
        # 创建页面信息
        page_info = PageInfo(
            page_num=1,
            width=width,
            height=height,
            image_path=str(dest_path),
        )
        doc.pages = [page_info]
        doc.total_pages = 1
        
        # 版面分析
        if self.use_layout_analysis:
            self._analyze_single_page(doc, page_info, doc_dir)
        else:
            # 简单 OCR
            text = self.layout_analyzer.ocr_image(str(dest_path))
            chunk = DocumentChunk(
                document_id=doc.id,
                content=text or "[图像内容]",
                chunk_type=ChunkType.TEXT,
                page_num=1,
                bbox=BoundingBox(x1=0, y1=0, x2=width, y2=height),
                image_path=str(dest_path),
            )
            doc.chunks.append(chunk)
    
    def _analyze_pages_with_layout(
        self, 
        doc: Document, 
        pages: List[PageInfo],
        doc_dir: Path
    ):
        """使用版面分析处理所有页面"""
        figure_counter = 0
        table_counter = 0
        
        for page_info in pages:
            if not page_info.image_path:
                continue
            
            # 分析页面版面
            regions = self.layout_analyzer.analyze_page(page_info.image_path)
            
            for region in regions:
                chunk_type = region["type"]
                content = region.get("content", "")
                bbox = region.get("bbox")
                
                # 为图表和表格分配编号
                metadata = {}
                if chunk_type == ChunkType.FIGURE:
                    figure_counter += 1
                    metadata["figure_id"] = f"Figure {figure_counter}"
                    
                    # 保存图表区域图像
                    if bbox and page_info.image_path:
                        fig_path = self._crop_and_save_region(
                            page_info.image_path,
                            bbox,
                            doc_dir / f"figure_{figure_counter}.png"
                        )
                        if fig_path:
                            metadata["cropped_image"] = fig_path
                
                elif chunk_type == ChunkType.TABLE:
                    table_counter += 1
                    metadata["table_id"] = f"Table {table_counter}"
                    
                    # 提取表格结构
                    if bbox and page_info.image_path:
                        table_data = self.layout_analyzer.extract_table_structure(
                            page_info.image_path, bbox
                        )
                        if table_data:
                            metadata["table_html"] = table_data.get("html", "")
                
                # 如果没有文本内容，尝试 OCR
                if not content and chunk_type not in (ChunkType.FIGURE,):
                    if bbox and page_info.image_path:
                        content = self._ocr_region(
                            page_info.image_path, bbox
                        )
                
                # 创建文档块
                chunk = DocumentChunk(
                    document_id=doc.id,
                    content=content,
                    chunk_type=chunk_type,
                    page_num=page_info.page_num,
                    bbox=bbox,
                    metadata=metadata,
                )
                
                # 设置图像路径
                if chunk_type == ChunkType.FIGURE and "cropped_image" in metadata:
                    chunk.image_path = metadata["cropped_image"]
                
                # 设置表格数据
                if chunk_type == ChunkType.TABLE and "table_html" in metadata:
                    chunk.table_data = {"html": metadata["table_html"]}
                
                doc.chunks.append(chunk)
        
        logger.info(f"版面分析完成: {len(doc.chunks)} 个区域, "
                   f"{figure_counter} 个图表, {table_counter} 个表格")
    
    def _analyze_single_page(self, doc: Document, page_info: PageInfo, doc_dir: Path):
        """分析单个页面"""
        if not page_info.image_path:
            return
        
        regions = self.layout_analyzer.analyze_page(page_info.image_path)
        
        figure_counter = 0
        table_counter = 0
        
        for region in regions:
            chunk_type = region["type"]
            content = region.get("content", "")
            bbox = region.get("bbox")
            
            metadata = {}
            if chunk_type == ChunkType.FIGURE:
                figure_counter += 1
                metadata["figure_id"] = f"Figure {figure_counter}"
            elif chunk_type == ChunkType.TABLE:
                table_counter += 1
                metadata["table_id"] = f"Table {table_counter}"
            
            chunk = DocumentChunk(
                document_id=doc.id,
                content=content,
                chunk_type=chunk_type,
                page_num=page_info.page_num,
                bbox=bbox,
                metadata=metadata,
            )
            doc.chunks.append(chunk)
    
    def _create_chunks_from_text_blocks(self, doc: Document, text_blocks: List[dict]):
        """从文本块创建文档块（不使用版面分析）"""
        for block in text_blocks:
            if block.get("type") == "image":
                continue
            
            chunk = DocumentChunk(
                document_id=doc.id,
                content=block["text"],
                chunk_type=ChunkType.TEXT,
                page_num=block["page_num"],
                bbox=block.get("bbox"),
            )
            doc.chunks.append(chunk)
    
    def _process_embedded_images(self, doc: Document, embedded_images: List[dict]):
        """处理嵌入的图像"""
        for img_info in embedded_images:
            # 检查是否已经通过版面分析识别
            page_chunks = doc.get_chunks_by_page(img_info["page_num"])
            figure_exists = any(c.chunk_type == ChunkType.FIGURE for c in page_chunks)
            
            if not figure_exists:
                # 添加图像块
                chunk = DocumentChunk(
                    document_id=doc.id,
                    content=f"[嵌入图像 {img_info['image_index']}]",
                    chunk_type=ChunkType.FIGURE,
                    page_num=img_info["page_num"],
                    image_path=img_info["image_path"],
                    metadata={
                        "figure_id": f"Figure {len(doc.get_chunks_by_type(ChunkType.FIGURE)) + 1}",
                        "width": img_info.get("width", 0),
                        "height": img_info.get("height", 0),
                    },
                )
                doc.chunks.append(chunk)
    
    def _crop_and_save_region(
        self,
        image_path: str,
        bbox: BoundingBox,
        output_path: Path
    ) -> Optional[str]:
        """裁剪并保存区域图像"""
        try:
            img = Image.open(image_path)
            cropped = img.crop((
                int(bbox.x1), int(bbox.y1),
                int(bbox.x2), int(bbox.y2)
            ))
            output_path.parent.mkdir(parents=True, exist_ok=True)
            cropped.save(output_path)
            return str(output_path)
        except Exception as e:
            logger.warning(f"裁剪区域失败: {e}")
            return None
    
    def _ocr_region(self, image_path: str, bbox: BoundingBox) -> str:
        """对指定区域进行 OCR"""
        try:
            img = Image.open(image_path)
            cropped = img.crop((
                int(bbox.x1), int(bbox.y1),
                int(bbox.x2), int(bbox.y2)
            ))
            
            # 保存临时文件进行 OCR
            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
                cropped.save(f.name)
                text = self.layout_analyzer.ocr_image(f.name)
                Path(f.name).unlink()
                return text
                
        except Exception as e:
            logger.warning(f"区域 OCR 失败: {e}")
            return ""
