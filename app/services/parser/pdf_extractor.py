"""
PDF 文档提取器
使用 PyMuPDF 提取文本、图像和页面信息
"""

import fitz  # PyMuPDF
from pathlib import Path
from typing import List, Tuple, Optional
from PIL import Image
import io

from app.core import logger, settings
from app.models import PageInfo, BoundingBox


class PDFExtractor:
    """PDF 文档提取器"""
    
    def __init__(self, dpi: int = 150):
        """
        初始化 PDF 提取器
        
        Args:
            dpi: 页面渲染 DPI，影响图像清晰度
        """
        self.dpi = dpi
        self.zoom = dpi / 72  # PDF 默认 72 DPI
    
    def extract_pages(self, pdf_path: str, output_dir: Path) -> List[PageInfo]:
        """
        提取 PDF 所有页面信息和图像
        
        Args:
            pdf_path: PDF 文件路径
            output_dir: 输出目录
            
        Returns:
            页面信息列表
        """
        pages = []
        output_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            doc = fitz.open(pdf_path)
            logger.info(f"打开 PDF 文档: {pdf_path}, 共 {len(doc)} 页")
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                
                # 渲染页面为图像
                mat = fitz.Matrix(self.zoom, self.zoom)
                pix = page.get_pixmap(matrix=mat)
                
                # 保存页面图像
                image_filename = f"page_{page_num + 1}.png"
                image_path = output_dir / image_filename
                pix.save(str(image_path))
                
                # 创建页面信息
                page_info = PageInfo(
                    page_num=page_num + 1,
                    width=page.rect.width,
                    height=page.rect.height,
                    image_path=str(image_path),
                )
                pages.append(page_info)
                
                logger.debug(f"提取页面 {page_num + 1}: {page.rect.width}x{page.rect.height}")
            
            doc.close()
            logger.info(f"PDF 页面提取完成, 共 {len(pages)} 页")
            
        except Exception as e:
            logger.error(f"PDF 提取失败: {e}")
            raise
        
        return pages
    
    def extract_text_blocks(self, pdf_path: str) -> List[dict]:
        """
        提取 PDF 文本块（带位置信息）
        
        Args:
            pdf_path: PDF 文件路径
            
        Returns:
            文本块列表，每个块包含 text, page_num, bbox
        """
        blocks = []
        
        try:
            doc = fitz.open(pdf_path)
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                
                # 获取文本块
                text_dict = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)
                
                for block in text_dict.get("blocks", []):
                    if block.get("type") == 0:  # 文本块
                        # 提取所有行的文本
                        lines_text = []
                        for line in block.get("lines", []):
                            spans_text = "".join(
                                span.get("text", "") for span in line.get("spans", [])
                            )
                            lines_text.append(spans_text)
                        
                        text = "\n".join(lines_text).strip()
                        if text:
                            bbox = block.get("bbox", (0, 0, 0, 0))
                            blocks.append({
                                "text": text,
                                "page_num": page_num + 1,
                                "bbox": BoundingBox(
                                    x1=bbox[0], y1=bbox[1],
                                    x2=bbox[2], y2=bbox[3]
                                ),
                                "type": "text"
                            })
                    
                    elif block.get("type") == 1:  # 图像块
                        bbox = block.get("bbox", (0, 0, 0, 0))
                        blocks.append({
                            "text": "[IMAGE]",
                            "page_num": page_num + 1,
                            "bbox": BoundingBox(
                                x1=bbox[0], y1=bbox[1],
                                x2=bbox[2], y2=bbox[3]
                            ),
                            "type": "image",
                            "image_data": block.get("image")
                        })
            
            doc.close()
            logger.info(f"提取文本块完成, 共 {len(blocks)} 个块")
            
        except Exception as e:
            logger.error(f"文本块提取失败: {e}")
            raise
        
        return blocks
    
    def extract_images(self, pdf_path: str, output_dir: Path) -> List[dict]:
        """
        提取 PDF 中的嵌入图像
        
        Args:
            pdf_path: PDF 文件路径
            output_dir: 输出目录
            
        Returns:
            图像信息列表
        """
        images = []
        output_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            doc = fitz.open(pdf_path)
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                image_list = page.get_images(full=True)
                
                for img_index, img_info in enumerate(image_list):
                    xref = img_info[0]
                    
                    try:
                        base_image = doc.extract_image(xref)
                        image_bytes = base_image["image"]
                        image_ext = base_image["ext"]
                        
                        # 保存图像
                        image_filename = f"page{page_num + 1}_img{img_index + 1}.{image_ext}"
                        image_path = output_dir / image_filename
                        
                        with open(image_path, "wb") as f:
                            f.write(image_bytes)
                        
                        images.append({
                            "page_num": page_num + 1,
                            "image_index": img_index + 1,
                            "image_path": str(image_path),
                            "width": base_image.get("width", 0),
                            "height": base_image.get("height", 0),
                        })
                        
                    except Exception as e:
                        logger.warning(f"提取图像失败 (page {page_num + 1}, img {img_index + 1}): {e}")
            
            doc.close()
            logger.info(f"提取嵌入图像完成, 共 {len(images)} 张")
            
        except Exception as e:
            logger.error(f"图像提取失败: {e}")
            raise
        
        return images
    
    def get_page_count(self, pdf_path: str) -> int:
        """获取 PDF 页数"""
        doc = fitz.open(pdf_path)
        count = len(doc)
        doc.close()
        return count
