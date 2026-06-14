#!/usr/bin/env python3
"""
启动 LangChain 版本的 Gradio 界面
"""

import sys
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from frontend.app_langchain import main

if __name__ == "__main__":
    print("=" * 50)
    print("多模态文档问答系统 - LangChain 版本")
    print("=" * 50)
    print("技术栈: LangChain + FAISS + BM25 + VLM")
    print("访问: http://localhost:7860")
    print("=" * 50)
    main()
