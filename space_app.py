"""Hugging Face Spaces 入口。

HF Spaces 运行 README 中 app_file 指定的脚本（此处为 space_app.py）。
入口名刻意避开 app/ 包名，防止 import 歧义。host/port 由 HF 注入，不启用 share。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import gradio as gr
from frontend.app_langchain import create_interface

interface = create_interface()

if __name__ == "__main__":
    interface.launch(
        server_name="0.0.0.0",
        server_port=7860,
        show_error=True,
        theme=gr.themes.Soft(),
        css=".container { max-width: 1200px; margin: auto; } .header { text-align: center; margin-bottom: 20px; }",
    )
