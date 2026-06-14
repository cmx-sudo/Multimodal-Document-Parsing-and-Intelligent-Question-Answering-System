#!/usr/bin/env python3
"""
启动 Gradio 前端界面
"""

import sys
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from frontend.app import main

if __name__ == "__main__":
    main()
