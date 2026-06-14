"""
混合检索器
结合向量检索和 BM25 检索，支持重排序
"""

from typing import List, Dict, Any, Optional, Tuple
import time

from app.core import logger, settings
from app.models import Document, DocumentChunk, RetrievedChunk
from .embedding_service import EmbeddingService
from .vector_store import VectorStore


class HybridRetriever:
    """混合检索器"""
    
    def __init__(
        self,
        embedding_service: Optional[EmbeddingService] = None,
        vector_store: Optional[VectorStore] = None,
        use_bm25: bool = True,
        use_rerank: bool = True,
        dense_weight: float = 0.7,
        sparse_weight: float = 0.3,
    ):
        """
        初始化混合检索器
        
        Args:
            embedding_service: Embedding 服务
            vector_store: 向量存储
            use_bm25: 是否使用 BM25
            use_rerank: 是否使用重排序
            dense_weight: 稠密检索权重
            sparse_weight: 稀疏检索权重
        """
        self.embedding_service = embedding_service or EmbeddingService()
        self.vector_store = vector_store or VectorStore(
            dimension=self.embedding_service.dimension
        )
        self.use_bm25 = use_bm25
        self.use_rerank = use_rerank
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        
        # BM25 索引
        self._bm25_index = None
        self._bm25_chunks: List[DocumentChunk] = []
    
    def index_document(self, document: Document) -> int:
        """
        索引文档
        
        Args:
            document: 文档对象
            
        Returns:
            索引的块数量
        """
        chunks = document.chunks
        if not chunks:
            return 0
        
        logger.info(f"索引文档: {document.name}, {len(chunks)} 个块")
        
        # 生成向量嵌入
        texts = [chunk.to_retrieval_text() for chunk in chunks]
        embeddings = self.embedding_service.embed_texts(texts)
        
        # 添加到向量存储
        self.vector_store.add_chunks(chunks, embeddings)
        
        # 更新 BM25 索引
        if self.use_bm25:
            self._update_bm25_index(chunks)
        
        logger.info(f"文档索引完成, 当前总块数: {self.vector_store.size}")
        return len(chunks)
    
    def _update_bm25_index(self, chunks: List[DocumentChunk]):
        """更新 BM25 索引"""
        try:
            from rank_bm25 import BM25Okapi
            import jieba
            
            self._bm25_chunks.extend(chunks)
            
            # 分词
            tokenized_corpus = []
            for chunk in self._bm25_chunks:
                text = chunk.content
                # 中文分词
                tokens = list(jieba.cut(text))
                tokenized_corpus.append(tokens)
            
            self._bm25_index = BM25Okapi(tokenized_corpus)
            logger.debug(f"BM25 索引更新: {len(self._bm25_chunks)} 个文档")
            
        except ImportError:
            logger.warning("rank_bm25 或 jieba 未安装，禁用 BM25")
            self.use_bm25 = False
    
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
        start_time = time.time()

        dense_results = self._dense_retrieve(query, top_k * 2, document_ids)

        if self.use_bm25 and self._bm25_index:
            sparse_results = self._sparse_retrieve(query, top_k * 2, document_ids)
        else:
            sparse_results = []

        fused_results = self._fuse_results(dense_results, sparse_results, top_k * 2)

        if self.use_rerank and len(fused_results) > top_k:
            fused_results = self._rerank(query, fused_results, top_k)
        else:
            fused_results = fused_results[:top_k]

        elapsed = (time.time() - start_time) * 1000
        logger.info(f"检索完成: {len(fused_results)} 个结果, 耗时 {elapsed:.0f}ms")

        return [
            RetrievedChunk(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                content=chunk.content,
                chunk_type=chunk.chunk_type.value,
                page_num=chunk.page_num,
                score=score,
                image_path=chunk.image_path,
                metadata=chunk.metadata,
            )
            for chunk, score in fused_results
        ]
    
    def _dense_retrieve(
        self,
        query: str,
        top_k: int,
        document_ids: Optional[List[str]] = None,
    ) -> List[Tuple[DocumentChunk, float]]:
        """稠密检索"""
        query_embedding = self.embedding_service.embed_query(query)
        
        if document_ids:
            results = self.vector_store.search_by_document(
                query_embedding, document_ids, top_k
            )
        else:
            results = self.vector_store.search(query_embedding, top_k)
        
        return results
    
    def _sparse_retrieve(
        self,
        query: str,
        top_k: int,
        document_ids: Optional[List[str]] = None,
    ) -> List[Tuple[DocumentChunk, float]]:
        """稀疏检索 (BM25)"""
        try:
            import jieba
            
            tokens = list(jieba.cut(query))
            scores = self._bm25_index.get_scores(tokens)
            
            # 获取 top-k
            results = []
            doc_set = set(document_ids) if document_ids else None
            
            sorted_indices = sorted(
                range(len(scores)),
                key=lambda i: scores[i],
                reverse=True
            )
            
            for idx in sorted_indices:
                chunk = self._bm25_chunks[idx]
                
                if doc_set and chunk.document_id not in doc_set:
                    continue
                
                results.append((chunk, float(scores[idx])))
                
                if len(results) >= top_k:
                    break
            
            return results
            
        except Exception as e:
            logger.warning(f"BM25 检索失败: {e}")
            return []
    
    def _fuse_results(
        self,
        dense_results: List[Tuple[DocumentChunk, float]],
        sparse_results: List[Tuple[DocumentChunk, float]],
        top_k: int,
    ) -> List[Tuple[DocumentChunk, float]]:
        """
        融合稠密和稀疏检索结果
        
        使用 RRF (Reciprocal Rank Fusion) 算法
        """
        if not sparse_results:
            return dense_results

        k = 60
        chunk_scores: Dict[str, float] = {}
        chunk_map: Dict[str, DocumentChunk] = {}

        for rank, (chunk, _) in enumerate(dense_results):
            rrf_score = self.dense_weight * (1.0 / (k + rank + 1))
            chunk_scores[chunk.id] = chunk_scores.get(chunk.id, 0) + rrf_score
            chunk_map[chunk.id] = chunk

        for rank, (chunk, _) in enumerate(sparse_results):
            rrf_score = self.sparse_weight * (1.0 / (k + rank + 1))
            chunk_scores[chunk.id] = chunk_scores.get(chunk.id, 0) + rrf_score
            chunk_map[chunk.id] = chunk

        sorted_chunks = sorted(
            chunk_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )[:top_k]
        
        return [(chunk_map[cid], score) for cid, score in sorted_chunks]
    
    def _rerank(
        self,
        query: str,
        results: List[Tuple[DocumentChunk, float]],
        top_k: int,
    ) -> List[Tuple[DocumentChunk, float]]:
        """
        使用 Cross-encoder 重排序
        
        简化版：使用查询-文档相似度重新计算分数
        """
        try:
            # 计算查询和每个文档的精细相似度
            query_embedding = self.embedding_service.embed_query(query)
            
            reranked = []
            for chunk, original_score in results:
                # 获取文档的精细表示
                doc_text = f"标题: {chunk.chunk_type.value}\n内容: {chunk.content[:500]}"
                doc_embedding = self.embedding_service.embed_text(doc_text)
                
                # 计算相似度
                similarity = self.embedding_service.compute_similarity(
                    query_embedding, [doc_embedding]
                )[0]
                
                # 综合原始分数和重排序分数
                final_score = 0.3 * original_score + 0.7 * similarity
                reranked.append((chunk, final_score))
            
            # 重新排序
            reranked.sort(key=lambda x: x[1], reverse=True)
            return reranked[:top_k]
            
        except Exception as e:
            logger.warning(f"重排序失败: {e}")
            return results[:top_k]
    
    def get_document_chunks(self, document_id: str) -> List[DocumentChunk]:
        """获取指定文档的所有块"""
        return self.vector_store.get_chunks_by_document(document_id)
    
    def remove_document(self, document_id: str):
        """移除文档索引"""
        self.vector_store.remove_document(document_id)
        
        # 更新 BM25 索引
        if self.use_bm25:
            self._bm25_chunks = [
                c for c in self._bm25_chunks
                if c.document_id != document_id
            ]
            if self._bm25_chunks:
                self._update_bm25_index([])  # 重建索引
    
    def save(self, path):
        """保存索引"""
        self.vector_store.save(path)
    
    def load(self, path):
        """加载索引"""
        self.vector_store.load(path)
        
        # 重建 BM25 索引
        if self.use_bm25:
            chunks = self.vector_store.get_all_chunks()
            if chunks:
                self._bm25_chunks = []
                self._update_bm25_index(chunks)
