"""
系统配置模块
"""

from pathlib import Path
from typing import Literal
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """系统配置"""
    
    # 项目路径
    PROJECT_ROOT: Path = Path(__file__).parent.parent.parent
    DATA_DIR: Path = Field(default_factory=lambda: Path(__file__).parent.parent.parent / "data")
    DOCUMENTS_DIR: Path = Field(default_factory=lambda: Path(__file__).parent.parent.parent / "data" / "documents")
    INDEXES_DIR: Path = Field(default_factory=lambda: Path(__file__).parent.parent.parent / "data" / "indexes")
    IMAGES_DIR: Path = Field(default_factory=lambda: Path(__file__).parent.parent.parent / "data" / "images")
    
    # API 配置
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    
    # VLM 模型配置
    VLM_PROVIDER: Literal["dashscope", "openai", "deepseek"] = "dashscope"
    VLM_MODEL: str = "qwen-vl-max"  # qwen-vl-max, gpt-4o, deepseek-vl2
    VLM_API_KEY: str = ""
    VLM_BASE_URL: str = ""
    
    # Embedding 模型配置
    EMBEDDING_MODEL: str = "BAAI/bge-m3"
    EMBEDDING_DEVICE: str = "cpu"  # cpu, cuda, mps
    EMBEDDING_DIMENSION: int = 1024
    
    # 分块配置
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 50
    
    # 语义标签自动生成（Document Expansion / doc2query 思路）
    ENABLE_AUTO_TAGGING: bool = False  # 总开关，默认关闭以避免无意 API 调用
    TAG_MODEL: str = "qwen-turbo"      # 推荐用便宜的纯文本模型
    TAG_MAX_PER_CHUNK: int = 5
    TAG_SKIP_SHORT: int = 30           # 短于此字符数的 chunk 不打标签
    TAG_CONCURRENCY: int = 5
    
    # 检索配置
    RETRIEVAL_TOP_K: int = 5
    RERANK_ENABLED: bool = True
    RERANK_TOP_K: int = 3
    
    # OCR 配置
    OCR_LANG: str = "ch"  # ch, en, ch_en
    USE_GPU: bool = False
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


settings = Settings()

# 确保目录存在
settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
settings.DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
settings.INDEXES_DIR.mkdir(parents=True, exist_ok=True)
settings.IMAGES_DIR.mkdir(parents=True, exist_ok=True)
