"""
版面分析器
使用 PaddleOCR PP-Structure 或简化的启发式方法进行版面分析
"""

from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from PIL import Image
import numpy as np

from app.core import logger, settings
from app.models import ChunkType, BoundingBox


class LayoutAnalyzer:
    """版面分析器"""
    
    def __init__(self, use_gpu: bool = False, use_paddleocr: bool = True):
        """
        初始化版面分析器
        
        Args:
            use_gpu: 是否使用 GPU
            use_paddleocr: 是否使用 PaddleOCR（否则使用简化方法）
        """
        self.use_gpu = use_gpu
        self.use_paddleocr = use_paddleocr
        self._ocr_engine = None
        self._structure_engine = None
        
        # 延迟加载 PaddleOCR
        if use_paddleocr:
            self._init_paddle_engines()
    
    def _init_paddle_engines(self):
        """初始化 PaddleOCR 引擎"""
        try:
            from paddleocr import PaddleOCR, PPStructure
            
            # OCR 引擎
            self._ocr_engine = PaddleOCR(
                use_angle_cls=True,
                lang=settings.OCR_LANG,
                use_gpu=self.use_gpu,
                show_log=False,
            )
            
            # 版面分析引擎
            self._structure_engine = PPStructure(
                recovery=True,
                use_gpu=self.use_gpu,
                show_log=False,
                lang=settings.OCR_LANG,
            )
            
            logger.info("PaddleOCR 引擎初始化成功")
            
        except ImportError:
            logger.warning("PaddleOCR 未安装，使用简化版面分析")
            self.use_paddleocr = False
        except Exception as e:
            logger.warning(f"PaddleOCR 初始化失败: {e}，使用简化版面分析")
            self.use_paddleocr = False
    
    def analyze_page(self, image_path: str) -> List[Dict[str, Any]]:
        """
        分析单页版面
        
        Args:
            image_path: 页面图像路径
            
        Returns:
            区域列表，每个区域包含 type, bbox, content 等
        """
        if self.use_paddleocr and self._structure_engine:
            return self._analyze_with_paddle(image_path)
        else:
            return self._analyze_with_heuristics(image_path)
    
    def _analyze_with_paddle(self, image_path: str) -> List[Dict[str, Any]]:
        """使用 PaddleOCR PP-Structure 分析"""
        regions = []
        
        try:
            img = np.array(Image.open(image_path).convert("RGB"))
            result = self._structure_engine(img)
            
            for item in result:
                region_type = item.get("type", "text")
                bbox = item.get("bbox", [0, 0, 0, 0])
                
                # 映射类型
                chunk_type = self._map_paddle_type(region_type)
                
                region = {
                    "type": chunk_type,
                    "bbox": BoundingBox(
                        x1=bbox[0], y1=bbox[1],
                        x2=bbox[2], y2=bbox[3]
                    ),
                    "content": "",
                    "raw_result": item,
                }
                
                # 提取文本内容
                if "res" in item:
                    if isinstance(item["res"], list):
                        # OCR 结果
                        texts = [r.get("text", "") for r in item["res"] if isinstance(r, dict)]
                        region["content"] = "\n".join(texts)
                    elif isinstance(item["res"], dict):
                        # 表格结果
                        region["content"] = item["res"].get("html", "")
                        region["table_html"] = item["res"].get("html", "")
                
                regions.append(region)
            
            logger.debug(f"PP-Structure 分析完成: {len(regions)} 个区域")
            
        except Exception as e:
            logger.error(f"PP-Structure 分析失败: {e}")
            # 降级到简化方法
            regions = self._analyze_with_heuristics(image_path)
        
        return regions
    
    def _analyze_with_heuristics(self, image_path: str) -> List[Dict[str, Any]]:
        """使用简化的启发式方法分析"""
        regions = []
        
        try:
            img = Image.open(image_path)
            width, height = img.size
            
            # 如果有 OCR 引擎，先做 OCR
            if self._ocr_engine:
                ocr_result = self._ocr_engine.ocr(image_path, cls=True)
                
                if ocr_result and ocr_result[0]:
                    for line in ocr_result[0]:
                        box = line[0]
                        text = line[1][0]
                        confidence = line[1][1]
                        
                        # 计算边界框
                        x_coords = [p[0] for p in box]
                        y_coords = [p[1] for p in box]
                        
                        bbox = BoundingBox(
                            x1=min(x_coords),
                            y1=min(y_coords),
                            x2=max(x_coords),
                            y2=max(y_coords)
                        )
                        
                        # 简单启发式判断类型
                        chunk_type = self._infer_type_heuristic(
                            text, bbox, width, height
                        )
                        
                        regions.append({
                            "type": chunk_type,
                            "bbox": bbox,
                            "content": text,
                            "confidence": confidence,
                        })
            else:
                # 没有 OCR 引擎，返回整页作为一个区域
                regions.append({
                    "type": ChunkType.TEXT,
                    "bbox": BoundingBox(x1=0, y1=0, x2=width, y2=height),
                    "content": "[需要 OCR 处理]",
                })
            
            logger.debug(f"启发式分析完成: {len(regions)} 个区域")
            
        except Exception as e:
            logger.error(f"启发式分析失败: {e}")
        
        return regions
    
    def _map_paddle_type(self, paddle_type: str) -> ChunkType:
        """映射 PaddleOCR 类型到 ChunkType"""
        type_mapping = {
            "text": ChunkType.TEXT,
            "title": ChunkType.TITLE,
            "table": ChunkType.TABLE,
            "figure": ChunkType.FIGURE,
            "equation": ChunkType.FORMULA,
            "list": ChunkType.LIST,
            "header": ChunkType.HEADER,
            "footer": ChunkType.FOOTER,
            "reference": ChunkType.TEXT,
        }
        return type_mapping.get(paddle_type.lower(), ChunkType.TEXT)
    
    def _infer_type_heuristic(
        self, 
        text: str, 
        bbox: BoundingBox, 
        page_width: float,
        page_height: float
    ) -> ChunkType:
        """
        启发式推断区域类型
        
        基于文本内容、位置、大小等特征判断
        """
        text_lower = text.lower().strip()
        
        # 检测标题
        title_patterns = [
            text_lower.startswith(("第", "chapter", "section")),
            text_lower.startswith(tuple(f"{i}." for i in range(1, 20))),
            text_lower.startswith(tuple(f"{i}、" for i in range(1, 20))),
            len(text) < 50 and bbox.y1 < page_height * 0.15,  # 页面顶部的短文本
        ]
        if any(title_patterns):
            return ChunkType.TITLE
        
        # 检测页眉页脚
        if bbox.y1 < page_height * 0.08:
            return ChunkType.HEADER
        if bbox.y2 > page_height * 0.92:
            return ChunkType.FOOTER
        
        # 检测列表
        list_patterns = [
            text_lower.startswith(("•", "-", "·", "○", "●")),
            text_lower.startswith(tuple(f"({i})" for i in range(1, 20))),
        ]
        if any(list_patterns):
            return ChunkType.LIST
        
        # 检测图表标题
        if text_lower.startswith(("图", "figure", "fig.", "表", "table", "tab.")):
            return ChunkType.CAPTION
        
        # 默认为文本
        return ChunkType.TEXT
    
    def ocr_image(self, image_path: str) -> str:
        """
        对图像进行 OCR
        
        Args:
            image_path: 图像路径
            
        Returns:
            识别的文本
        """
        if not self._ocr_engine:
            return ""
        
        try:
            result = self._ocr_engine.ocr(image_path, cls=True)
            if result and result[0]:
                texts = [line[1][0] for line in result[0]]
                return "\n".join(texts)
        except Exception as e:
            logger.error(f"OCR 失败: {e}")
        
        return ""
    
    def extract_table_structure(self, image_path: str, bbox: BoundingBox) -> Optional[Dict]:
        """
        提取表格结构
        
        Args:
            image_path: 页面图像路径
            bbox: 表格边界框
            
        Returns:
            表格结构（HTML 或结构化数据）
        """
        try:
            img = Image.open(image_path)
            
            # 裁剪表格区域
            table_img = img.crop((
                int(bbox.x1), int(bbox.y1),
                int(bbox.x2), int(bbox.y2)
            ))
            
            # 如果有 PP-Structure，使用它识别表格
            if self._structure_engine:
                table_array = np.array(table_img.convert("RGB"))
                result = self._structure_engine(table_array)
                
                for item in result:
                    if item.get("type") == "table" and "res" in item:
                        return {
                            "html": item["res"].get("html", ""),
                            "cells": item["res"].get("cells", []),
                        }
            
            # 降级：使用 OCR 提取表格文本
            if self._ocr_engine:
                return {
                    "text": self.ocr_image(image_path),
                    "format": "plain_text"
                }
                
        except Exception as e:
            logger.error(f"表格提取失败: {e}")
        
        return None
