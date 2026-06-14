"""
FastAPI 应用入口
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from app.core import logger, settings
from app.api import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    logger.info("文档问答系统启动中...")
    logger.info(f"VLM Provider: {settings.VLM_PROVIDER}")
    logger.info(f"VLM Model: {settings.VLM_MODEL}")
    logger.info(f"Embedding Model: {settings.EMBEDDING_MODEL}")
    
    yield
    
    logger.info("文档问答系统关闭")


app = FastAPI(
    title="多模态文档问答系统",
    description="基于多模态大模型的文档智能助手，支持 PDF/图像上传、智能问答、引用定位",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS 配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册路由
app.include_router(router, prefix="/api/v1", tags=["文档问答"])


@app.get("/")
async def root():
    """根路径"""
    return {
        "name": "多模态文档问答系统",
        "version": "0.1.0",
        "docs": "/docs",
        "health": "/api/v1/health",
    }


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "app.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=True,
    )
