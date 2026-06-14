"""
Embedding 服务
使用 sentence-transformers 生成向量嵌入
"""

from typing import List, Optional, Union
import numpy as np

from app.core import logger, settings


class EmbeddingService:
    """Embedding 服务"""
    
    def __init__(
        self,
        model_name: str = None,
        device: str = None,
        normalize: bool = True,
    ):
        """
        初始化 Embedding 服务
        
        Args:
            model_name: 模型名称
            device: 运行设备 (cpu, cuda, mps)
            normalize: 是否归一化向量
        """
        self.model_name = model_name or settings.EMBEDDING_MODEL
        self.device = device or settings.EMBEDDING_DEVICE
        self.normalize = normalize
        self._model = None
        self._dimension = None
    
    @property
    def model(self):
        """延迟加载模型"""
        if self._model is None:
            self._load_model()
        return self._model
    
    @property
    def dimension(self) -> int:
        """获取向量维度"""
        if self._dimension is None:
            # 生成一个测试向量获取维度
            test_embedding = self.embed_text("test")
            self._dimension = len(test_embedding)
        return self._dimension
    
    def _load_model(self):
        """加载 embedding 模型"""
        try:
            from sentence_transformers import SentenceTransformer
            
            logger.info(f"加载 Embedding 模型: {self.model_name}")
            try:
                self._model = SentenceTransformer(self.model_name, device=self.device)
            except Exception as e:
                logger.warning(f"在线加载失败，改用本地缓存: {e}")
                import os
                os.environ["HF_HUB_OFFLINE"] = "1"
                os.environ["TRANSFORMERS_OFFLINE"] = "1"
                self._model = SentenceTransformer(self.model_name, device=self.device)
            logger.info(f"Embedding 模型加载完成, 设备: {self.device}")
            
        except ImportError:
            logger.error("sentence-transformers 未安装")
            raise
        except Exception as e:
            logger.error(f"Embedding 模型加载失败: {e}")
            raise
    
    def embed_text(self, text: str) -> List[float]:
        """
        对单个文本生成嵌入向量
        
        Args:
            text: 输入文本
            
        Returns:
            嵌入向量
        """
        embedding = self.model.encode(
            text,
            normalize_embeddings=self.normalize,
            show_progress_bar=False,
        )
        return embedding.tolist()
    
    def embed_texts(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """
        批量生成嵌入向量
        
        Args:
            texts: 文本列表
            batch_size: 批处理大小
            
        Returns:
            嵌入向量列表
        """
        if not texts:
            return []
        
        logger.debug(f"批量生成嵌入: {len(texts)} 个文本")
        
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=self.normalize,
            batch_size=batch_size,
            show_progress_bar=len(texts) > 100,
        )
        
        return embeddings.tolist()
    
    def embed_query(self, query: str) -> List[float]:
        """
        对查询文本生成嵌入向量
        
        某些模型对查询和文档使用不同的编码方式
        
        Args:
            query: 查询文本
            
        Returns:
            嵌入向量
        """
        # BGE 模型需要在查询前添加指令
        if "bge" in self.model_name.lower():
            query = f"Represent this sentence for searching relevant passages: {query}"
        
        return self.embed_text(query)
    
    def compute_similarity(
        self,
        query_embedding: List[float],
        doc_embeddings: List[List[float]],
    ) -> List[float]:
        """
        计算查询与文档的相似度
        
        Args:
            query_embedding: 查询向量
            doc_embeddings: 文档向量列表
            
        Returns:
            相似度分数列表
        """
        query_vec = np.array(query_embedding)
        doc_vecs = np.array(doc_embeddings)
        
        # 余弦相似度（向量已归一化）
        if self.normalize:
            similarities = np.dot(doc_vecs, query_vec)
        else:
            # 手动计算余弦相似度
            query_norm = np.linalg.norm(query_vec)
            doc_norms = np.linalg.norm(doc_vecs, axis=1)
            similarities = np.dot(doc_vecs, query_vec) / (doc_norms * query_norm + 1e-8)
        
        return similarities.tolist()
