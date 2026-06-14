"""
API 路由定义
"""

import time
import shutil
from pathlib import Path
from typing import List, Optional
from fastapi import APIRouter, UploadFile, File, HTTPException, Form, Depends
from fastapi.responses import FileResponse

from app.core import logger, settings
from app.models import (
    Document, QueryRequest, QueryResponse, 
    DocumentUploadResponse, DocumentChunk
)
from app.services.parser import DocumentParser
from app.services.chunker import SmartChunker
from app.services.retriever import HybridRetriever
from app.services.generator import AnswerGenerator

router = APIRouter()

# 全局服务实例（简化版，生产环境应使用依赖注入）
_document_parser: Optional[DocumentParser] = None
_smart_chunker: Optional[SmartChunker] = None
_retriever: Optional[HybridRetriever] = None
_generator: Optional[AnswerGenerator] = None
_documents: dict[str, Document] = {}


def get_parser() -> DocumentParser:
    global _document_parser
    if _document_parser is None:
        _document_parser = DocumentParser(
            use_layout_analysis=True,
            use_gpu=settings.USE_GPU,
        )
    return _document_parser


def get_chunker() -> SmartChunker:
    global _smart_chunker
    if _smart_chunker is None:
        _smart_chunker = SmartChunker(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            enable_auto_tagging=settings.ENABLE_AUTO_TAGGING,
        )
    return _smart_chunker


def get_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever(
            use_bm25=True,
            use_rerank=settings.RERANK_ENABLED,
        )
    return _retriever


def get_generator() -> AnswerGenerator:
    global _generator
    if _generator is None:
        _generator = AnswerGenerator(include_images=True)
    return _generator


@router.post("/documents/upload", response_model=DocumentUploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    use_layout_analysis: bool = Form(default=True),
):
    """
    上传并处理文档
    
    支持 PDF 和图像文件（PNG、JPG）
    """
    start_time = time.time()
    
    # 验证文件类型
    allowed_types = {"pdf", "png", "jpg", "jpeg", "webp"}
    file_ext = file.filename.split(".")[-1].lower()
    
    if file_ext not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件类型: {file_ext}。支持的类型: {allowed_types}"
        )
    
    # 保存上传的文件
    upload_dir = settings.DOCUMENTS_DIR
    upload_dir.mkdir(parents=True, exist_ok=True)
    
    file_path = upload_dir / file.filename
    
    try:
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)
        
        logger.info(f"文件上传成功: {file.filename}")
        
        # 解析文档
        parser = get_parser()
        document = parser.parse(file_path)
        
        # 智能分块
        chunker = get_chunker()
        document = chunker.chunk_document(document)
        
        # 索引文档
        retriever = get_retriever()
        retriever.index_document(document)
        
        # 保存文档元数据
        _documents[document.id] = document
        
        elapsed = (time.time() - start_time) * 1000
        
        return DocumentUploadResponse(
            document_id=document.id,
            document_name=document.name,
            total_pages=document.total_pages,
            chunk_count=document.chunk_count,
            table_count=document.table_count,
            figure_count=document.figure_count,
            processing_time_ms=elapsed,
            message=f"文档处理成功，共 {document.total_pages} 页，"
                   f"{document.chunk_count} 个内容块"
        )
        
    except Exception as e:
        logger.error(f"文档处理失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """
    查询文档并生成回答
    """
    start_time = time.time()
    
    if not _documents:
        raise HTTPException(
            status_code=400,
            detail="没有已上传的文档，请先上传文档"
        )
    
    try:
        # 检索
        retriever = get_retriever()
        retrieval_start = time.time()
        
        retrieved_chunks = retriever.retrieve(
            query=request.question,
            top_k=request.top_k,
            document_ids=request.document_ids,
        )
        
        retrieval_time = (time.time() - retrieval_start) * 1000
        
        if not retrieved_chunks:
            return QueryResponse(
                question=request.question,
                answer="抱歉，没有找到与问题相关的内容。请尝试换一种方式提问。",
                citations=[],
                retrieved_chunks=[],
                retrieval_time_ms=retrieval_time,
            )
        
        # 获取文档名称
        doc_id = retrieved_chunks[0].document_id
        doc_name = _documents.get(doc_id, Document(
            name="未知文档", file_path="", file_type=""
        )).name
        
        # 生成回答
        generator = get_generator()
        response = await generator.generate(
            question=request.question,
            retrieved_chunks=retrieved_chunks,
            document_name=doc_name,
        )
        
        # 更新时间
        response.retrieval_time_ms = retrieval_time
        response.total_time_ms = (time.time() - start_time) * 1000
        
        return response
        
    except Exception as e:
        logger.error(f"查询失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/documents")
async def list_documents():
    """获取已上传的文档列表"""
    return [
        {
            "id": doc.id,
            "name": doc.name,
            "total_pages": doc.total_pages,
            "chunk_count": doc.chunk_count,
            "table_count": doc.table_count,
            "figure_count": doc.figure_count,
            "created_at": doc.created_at.isoformat(),
        }
        for doc in _documents.values()
    ]


@router.get("/documents/{document_id}")
async def get_document(document_id: str):
    """获取文档详情"""
    if document_id not in _documents:
        raise HTTPException(status_code=404, detail="文档不存在")
    
    doc = _documents[document_id]
    return {
        "id": doc.id,
        "name": doc.name,
        "file_path": doc.file_path,
        "file_type": doc.file_type,
        "total_pages": doc.total_pages,
        "chunk_count": doc.chunk_count,
        "table_count": doc.table_count,
        "figure_count": doc.figure_count,
        "pages": [p.model_dump() for p in doc.pages],
        "chunks": [c.model_dump(exclude={"embedding"}) for c in doc.chunks[:20]],
    }


@router.delete("/documents/{document_id}")
async def delete_document(document_id: str):
    """删除文档"""
    if document_id not in _documents:
        raise HTTPException(status_code=404, detail="文档不存在")
    
    doc = _documents.pop(document_id)
    
    # 从检索器中移除
    retriever = get_retriever()
    retriever.remove_document(document_id)
    
    # 删除相关文件
    doc_dir = settings.IMAGES_DIR / document_id
    if doc_dir.exists():
        shutil.rmtree(doc_dir)
    
    return {"message": f"文档 {doc.name} 已删除"}


@router.get("/documents/{document_id}/pages/{page_num}/image")
async def get_page_image(document_id: str, page_num: int):
    """获取文档页面图像"""
    if document_id not in _documents:
        raise HTTPException(status_code=404, detail="文档不存在")
    
    doc = _documents[document_id]
    
    if page_num < 1 or page_num > len(doc.pages):
        raise HTTPException(status_code=404, detail="页面不存在")
    
    page = doc.pages[page_num - 1]
    
    if not page.image_path or not Path(page.image_path).exists():
        raise HTTPException(status_code=404, detail="页面图像不存在")
    
    return FileResponse(page.image_path)


@router.get("/health")
async def health_check():
    """健康检查"""
    return {
        "status": "healthy",
        "documents_count": len(_documents),
        "indexed_chunks": get_retriever().vector_store.size if _retriever else 0,
    }
