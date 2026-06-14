"""
向量存储
使用 FAISS 进行高效向量检索
"""

from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import json
import numpy as np

from app.core import logger, settings
from app.models import DocumentChunk


class VectorStore:
    """向量存储"""
    
    def __init__(
        self,
        dimension: int = 1024,
        index_type: str = "flat",  # flat, ivf, hnsw
    ):
        """
        初始化向量存储
        
        Args:
            dimension: 向量维度
            index_type: 索引类型
        """
        self.dimension = dimension
        self.index_type = index_type
        self._index = None
        self._chunks: Dict[int, DocumentChunk] = {}  # id -> chunk
        self._id_counter = 0
    
    @property
    def index(self):
        """获取或创建索引"""
        if self._index is None:
            self._create_index()
        return self._index
    
    def _create_index(self):
        """创建 FAISS 索引"""
        try:
            import faiss
            
            if self.index_type == "flat":
                self._index = faiss.IndexFlatIP(self.dimension)  # 内积（余弦相似度）
            elif self.index_type == "ivf":
                quantizer = faiss.IndexFlatIP(self.dimension)
                self._index = faiss.IndexIVFFlat(quantizer, self.dimension, 100)
            elif self.index_type == "hnsw":
                self._index = faiss.IndexHNSWFlat(self.dimension, 32)
            else:
                self._index = faiss.IndexFlatIP(self.dimension)
            
            logger.info(f"创建 FAISS 索引: {self.index_type}, 维度: {self.dimension}")
            
        except ImportError:
            logger.error("faiss 未安装，使用简单的内存存储")
            self._index = SimpleVectorIndex(self.dimension)
    
    def add_chunks(
        self,
        chunks: List[DocumentChunk],
        embeddings: List[List[float]],
    ) -> List[int]:
        """
        添加文档块及其向量
        
        Args:
            chunks: 文档块列表
            embeddings: 对应的向量列表
            
        Returns:
            分配的 ID 列表
        """
        if len(chunks) != len(embeddings):
            raise ValueError("chunks 和 embeddings 数量不匹配")
        
        if not chunks:
            return []
        
        # 转换为 numpy 数组
        vectors = np.array(embeddings, dtype=np.float32)
        
        # 分配 ID
        ids = list(range(self._id_counter, self._id_counter + len(chunks)))
        self._id_counter += len(chunks)
        
        # 存储块信息
        for idx, chunk in zip(ids, chunks):
            self._chunks[idx] = chunk
        
        # 添加到索引
        self.index.add(vectors)
        
        logger.debug(f"添加 {len(chunks)} 个向量到索引")
        return ids
    
    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filter_fn: Optional[callable] = None,
    ) -> List[Tuple[DocumentChunk, float]]:
        """
        搜索最相似的块
        
        Args:
            query_embedding: 查询向量
            top_k: 返回数量
            filter_fn: 过滤函数
            
        Returns:
            (块, 分数) 列表
        """
        if not self._chunks:
            return []
        
        query_vec = np.array([query_embedding], dtype=np.float32)
        
        # 搜索更多结果以便过滤
        search_k = top_k * 3 if filter_fn else top_k
        search_k = min(search_k, len(self._chunks))
        
        scores, indices = self.index.search(query_vec, search_k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:  # FAISS 返回 -1 表示无效
                continue
            
            chunk = self._chunks.get(idx)
            if chunk is None:
                continue
            
            if filter_fn and not filter_fn(chunk):
                continue
            
            results.append((chunk, float(score)))
            
            if len(results) >= top_k:
                break
        
        return results
    
    def search_by_document(
        self,
        query_embedding: List[float],
        document_ids: List[str],
        top_k: int = 5,
    ) -> List[Tuple[DocumentChunk, float]]:
        """按文档 ID 过滤搜索"""
        doc_set = set(document_ids)
        return self.search(
            query_embedding,
            top_k,
            filter_fn=lambda c: c.document_id in doc_set
        )
    
    def get_all_chunks(self) -> List[DocumentChunk]:
        """获取所有块"""
        return list(self._chunks.values())
    
    def get_chunks_by_document(self, document_id: str) -> List[DocumentChunk]:
        """获取指定文档的所有块"""
        return [c for c in self._chunks.values() if c.document_id == document_id]
    
    def remove_document(self, document_id: str):
        """移除指定文档的所有块"""
        # 注意：FAISS 不支持删除，这里只从元数据中移除
        # 实际应用中需要重建索引
        to_remove = [
            idx for idx, chunk in self._chunks.items()
            if chunk.document_id == document_id
        ]
        for idx in to_remove:
            del self._chunks[idx]
        
        logger.info(f"从元数据中移除文档 {document_id} 的 {len(to_remove)} 个块")
    
    def save(self, path: Path):
        """保存索引和元数据"""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        # 保存 FAISS 索引
        try:
            import faiss
            faiss.write_index(self._index, str(path / "index.faiss"))
        except:
            pass
        
        # 保存元数据
        metadata = {
            "dimension": self.dimension,
            "index_type": self.index_type,
            "id_counter": self._id_counter,
            "chunks": {
                str(k): v.model_dump() for k, v in self._chunks.items()
            }
        }
        
        with open(path / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        
        logger.info(f"索引保存到: {path}")
    
    def load(self, path: Path):
        """加载索引和元数据"""
        path = Path(path)
        
        # 加载元数据
        metadata_path = path / "metadata.json"
        if not metadata_path.exists():
            raise FileNotFoundError(f"元数据文件不存在: {metadata_path}")
        
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        
        self.dimension = metadata["dimension"]
        self.index_type = metadata["index_type"]
        self._id_counter = metadata["id_counter"]
        self._chunks = {
            int(k): DocumentChunk(**v) for k, v in metadata["chunks"].items()
        }
        
        # 加载 FAISS 索引
        index_path = path / "index.faiss"
        if index_path.exists():
            try:
                import faiss
                self._index = faiss.read_index(str(index_path))
            except:
                self._create_index()
        
        logger.info(f"索引加载完成: {len(self._chunks)} 个块")
    
    @property
    def size(self) -> int:
        """获取存储的块数量"""
        return len(self._chunks)


class SimpleVectorIndex:
    """简单的内存向量索引（FAISS 不可用时的后备方案）"""
    
    def __init__(self, dimension: int):
        self.dimension = dimension
        self.vectors = []
    
    def add(self, vectors: np.ndarray):
        """添加向量"""
        self.vectors.extend(vectors.tolist())
    
    def search(self, query: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """搜索最相似的向量"""
        if not self.vectors:
            return np.array([[]]), np.array([[]])
        
        query_vec = query[0]
        vectors = np.array(self.vectors)
        
        # 计算余弦相似度
        similarities = np.dot(vectors, query_vec)
        
        # 获取 top-k
        k = min(k, len(similarities))
        indices = np.argsort(similarities)[::-1][:k]
        scores = similarities[indices]
        
        return np.array([scores]), np.array([indices])
