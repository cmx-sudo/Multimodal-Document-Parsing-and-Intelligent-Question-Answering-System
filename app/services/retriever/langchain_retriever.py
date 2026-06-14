"""
基于 LangChain 的检索器
使用 LangChain 的标准化接口实现混合检索
"""

from typing import List, Dict, Any, Optional
from pathlib import Path
import os
import time
import numpy as np

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document as LangChainDocument

from app.core import logger, settings
from app.models import Document, DocumentChunk, RetrievedChunk


class LangChainRetriever:
    """基于 LangChain 的混合检索器"""
    
    def __init__(
        self,
        embedding_model: str = None,
        device: str = None,
        use_bm25: bool = True,
        dense_weight: float = 0.7,
        sparse_weight: float = 0.3,
    ):
        """
        初始化 LangChain 检索器
        
        Args:
            embedding_model: Embedding 模型名称
            device: 运行设备
            use_bm25: 是否使用 BM25 混合检索
            dense_weight: 稠密检索权重
            sparse_weight: 稀疏检索权重
        """
        self.embedding_model = embedding_model or settings.EMBEDDING_MODEL
        self.device = device or settings.EMBEDDING_DEVICE
        self.use_bm25 = use_bm25
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        
        # 初始化 Embedding
        self._embeddings = None
        self._vectorstore: Optional[FAISS] = None
        self._bm25_retriever: Optional[BM25Retriever] = None
        
        # 存储原始块映射
        self._chunk_map: Dict[str, DocumentChunk] = {}
        self._documents: List[LangChainDocument] = []
    
    @property
    def embeddings(self):
        """延迟加载 Embedding 模型"""
        if self._embeddings is None:
            logger.info(f"加载 Embedding 模型: {self.embedding_model}")
            try:
                self._embeddings = HuggingFaceEmbeddings(
                    model_name=self.embedding_model,
                    model_kwargs={"device": self.device},
                    encode_kwargs={"normalize_embeddings": True},
                )
            except Exception as e:
                # 网络/镜像不可用时退回本地缓存
                logger.warning(f"在线加载失败，改用本地缓存: {e}")
                os.environ["HF_HUB_OFFLINE"] = "1"
                os.environ["TRANSFORMERS_OFFLINE"] = "1"
                self._embeddings = HuggingFaceEmbeddings(
                    model_name=self.embedding_model,
                    model_kwargs={"device": self.device},
                    encode_kwargs={"normalize_embeddings": True},
                )
            logger.info("Embedding 模型加载完成")
        return self._embeddings
    
    def index_document(self, document: Document) -> int:
        """
        索引文档
        
        Args:
            document: 文档对象
            
        Returns:
            索引的块数量
        """
        if not document.chunks:
            return 0
        
        logger.info(f"索引文档: {document.name}, {len(document.chunks)} 个块")

        # 构建 page_num -> page_image_path 索引（便于把整页图送 VLM）
        page_image_map: Dict[int, str] = {
            p.page_num: p.image_path
            for p in document.pages
            if p.image_path
        }

        lc_documents = []
        for chunk in document.chunks:
            self._chunk_map[chunk.id] = chunk

            # 把页面图像也放进 chunk.metadata（用于 +Image 实验组）
            page_img = page_image_map.get(chunk.page_num, "")
            if page_img and "page_image_path" not in chunk.metadata:
                chunk.metadata["page_image_path"] = page_img

            lc_doc = LangChainDocument(
                page_content=chunk.to_retrieval_text(),
                metadata={
                    "chunk_id": chunk.id,
                    "document_id": chunk.document_id,
                    "page_num": chunk.page_num,
                    "chunk_type": chunk.chunk_type.value,
                    "image_path": chunk.image_path or "",
                    "page_image_path": page_img,
                    **{k: v for k, v in chunk.metadata.items() if k not in {"chunk_id", "document_id", "page_num", "chunk_type", "image_path"}},
                }
            )
            lc_documents.append(lc_doc)
        
        self._documents.extend(lc_documents)
        
        # 更新/创建向量存储
        if self._vectorstore is None:
            self._vectorstore = FAISS.from_documents(
                lc_documents,
                self.embeddings,
            )
        else:
            self._vectorstore.add_documents(lc_documents)
        
        # 更新 BM25 检索器
        if self.use_bm25 and self._documents:
            self._bm25_retriever = BM25Retriever.from_documents(
                self._documents,
                k=10,
            )
        
        logger.info(f"文档索引完成, 当前总块数: {len(self._chunk_map)}")
        return len(document.chunks)
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        document_ids: Optional[List[str]] = None,
    ) -> List[RetrievedChunk]:
        """
        检索相关块
        
        Args:
            query: 查询文本
            top_k: 返回数量
            document_ids: 限定的文档 ID 列表
            
        Returns:
            检索结果列表
        """
        if not self._vectorstore:
            return []
        
        start_time = time.time()
        
        # 稠密检索
        dense_results = self._vectorstore.similarity_search_with_score(
            query, k=top_k * 2
        )
        
        # 稀疏检索 (BM25)
        sparse_results = []
        if self.use_bm25 and self._bm25_retriever:
            try:
                sparse_results = self._bm25_retriever.invoke(query)
            except Exception as e:
                logger.warning(f"BM25 检索失败: {e}")
        
        # 手动实现 RRF 融合
        results = self._rrf_fusion(dense_results, sparse_results, top_k * 2)
        
        # 过滤和转换结果
        retrieved_chunks = []
        seen_ids = set()
        
        for doc, score in results:
            chunk_id = doc.metadata.get("chunk_id")
            
            if chunk_id in seen_ids:
                continue
            seen_ids.add(chunk_id)
            
            # 文档 ID 过滤
            if document_ids:
                doc_id = doc.metadata.get("document_id")
                if doc_id not in document_ids:
                    continue
            
            # 获取原始块
            original_chunk = self._chunk_map.get(chunk_id)
            if not original_chunk:
                continue
            
            retrieved_chunks.append(RetrievedChunk(
                chunk_id=chunk_id,
                document_id=original_chunk.document_id,
                content=original_chunk.content,
                chunk_type=original_chunk.chunk_type.value,
                page_num=original_chunk.page_num,
                score=score,
                image_path=original_chunk.image_path,
                metadata=original_chunk.metadata,
            ))
            
            if len(retrieved_chunks) >= top_k:
                break
        
        elapsed = (time.time() - start_time) * 1000
        logger.info(f"检索完成: {len(retrieved_chunks)} 个结果, 耗时 {elapsed:.0f}ms")
        
        return retrieved_chunks
    
    def _rrf_fusion(
        self,
        dense_results: List[tuple],
        sparse_results: List[LangChainDocument],
        top_k: int,
        k: int = 60,
    ) -> List[tuple]:
        """
        RRF (Reciprocal Rank Fusion) 融合
        
        Args:
            dense_results: 稠密检索结果 [(doc, score), ...]
            sparse_results: 稀疏检索结果 [doc, ...]
            top_k: 返回数量
            k: RRF 常数
        """
        doc_scores: Dict[str, float] = {}
        doc_map: Dict[str, LangChainDocument] = {}
        
        # 处理稠密结果
        for rank, (doc, _) in enumerate(dense_results):
            chunk_id = doc.metadata.get("chunk_id", "")
            rrf_score = self.dense_weight * (1.0 / (k + rank + 1))
            doc_scores[chunk_id] = doc_scores.get(chunk_id, 0) + rrf_score
            doc_map[chunk_id] = doc
        
        # 处理稀疏结果
        for rank, doc in enumerate(sparse_results):
            chunk_id = doc.metadata.get("chunk_id", "")
            rrf_score = self.sparse_weight * (1.0 / (k + rank + 1))
            doc_scores[chunk_id] = doc_scores.get(chunk_id, 0) + rrf_score
            if chunk_id not in doc_map:
                doc_map[chunk_id] = doc
        
        # 排序
        sorted_chunks = sorted(
            doc_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )[:top_k]
        
        return [(doc_map[cid], score) for cid, score in sorted_chunks if cid in doc_map]
    
    def get_document_chunks(self, document_id: str) -> List[DocumentChunk]:
        """获取指定文档的所有块"""
        return [
            chunk for chunk in self._chunk_map.values()
            if chunk.document_id == document_id
        ]
    
    def remove_document(self, document_id: str):
        """移除文档（注意：FAISS 不支持删除，这里只清理元数据）"""
        to_remove = [
            cid for cid, chunk in self._chunk_map.items()
            if chunk.document_id == document_id
        ]
        for cid in to_remove:
            del self._chunk_map[cid]
        
        # 重建文档列表
        self._documents = [
            doc for doc in self._documents
            if doc.metadata.get("document_id") != document_id
        ]
        
        logger.info(f"从元数据中移除文档 {document_id}")
    
    def save(self, path: Path):
        """保存索引"""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        if self._vectorstore:
            self._vectorstore.save_local(str(path / "faiss_index"))
        
        # 保存元数据
        import json
        metadata = {
            "chunk_map": {
                k: v.model_dump() for k, v in self._chunk_map.items()
            }
        }
        with open(path / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        
        logger.info(f"索引保存到: {path}")
    
    def load(self, path: Path):
        """加载索引"""
        path = Path(path)
        
        # 加载 FAISS 索引
        index_path = path / "faiss_index"
        if index_path.exists():
            self._vectorstore = FAISS.load_local(
                str(index_path),
                self.embeddings,
                allow_dangerous_deserialization=True,
            )
        
        # 加载元数据
        metadata_path = path / "metadata.json"
        if metadata_path.exists():
            import json
            with open(metadata_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
            
            self._chunk_map = {
                k: DocumentChunk(**v) for k, v in metadata["chunk_map"].items()
            }
        
        logger.info(f"索引加载完成: {len(self._chunk_map)} 个块")
