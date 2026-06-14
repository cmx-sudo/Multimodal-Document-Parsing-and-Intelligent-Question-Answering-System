"""
Gradio 前端界面 - LangChain 版本
使用 LangChain 实现的多模态文档问答系统
"""

import gradio as gr
import asyncio
import sys
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.core import logger, settings
from app.models import Document
from app.services.parser import DocumentParser
from app.services.chunker import SmartChunker
from app.services.retriever import LangChainRetriever
from app.services.generator import LangChainGenerator


class LangChainDocumentQAApp:
    """基于 LangChain 的文档问答应用"""
    
    def __init__(self):
        self.parser = None
        self.chunker = None
        self.retriever = None
        self.generator = None
        self.documents: dict[str, Document] = {}
        self.current_doc_id = None
        self._initialized = False
    
    def _lazy_init(self):
        """延迟初始化"""
        if self._initialized:
            return
        
        logger.info("初始化 LangChain 文档问答系统...")
        
        self.parser = DocumentParser(use_layout_analysis=True, use_gpu=False)
        self.chunker = SmartChunker(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            enable_auto_tagging=settings.ENABLE_AUTO_TAGGING,
        )
        
        # 使用 LangChain 版本
        self.retriever = LangChainRetriever(
            use_bm25=True,
            dense_weight=0.7,
            sparse_weight=0.3,
        )
        self.generator = LangChainGenerator(include_images=True)
        
        self._initialized = True
        logger.info("LangChain 系统初始化完成")
    
    def upload_document(self, file):
        """上传并处理文档"""
        if file is None:
            return "请选择要上传的文件", None, gr.update(choices=[]), gr.update(choices=[])
        
        self._lazy_init()
        
        try:
            file_path = Path(file.name)
            logger.info(f"处理文档: {file_path.name}")
            
            # 解析文档
            document = self.parser.parse(file_path)
            
            # 智能分块
            document = self.chunker.chunk_document(document)
            
            # LangChain 索引
            self.retriever.index_document(document)
            
            # 保存文档
            self.documents[document.id] = document
            self.current_doc_id = document.id
            
            # 生成文档信息
            info = f"""### 文档处理成功

**名称**: {document.name}  
**页数**: {document.total_pages} 页  
**块数**: {document.chunk_count} 块  
**表格**: {document.table_count} 个  
**图表**: {document.figure_count} 个  

文档索引已完成。
"""
            
            # 获取第一页预览
            preview_image = None
            if document.pages and document.pages[0].image_path:
                preview_image = document.pages[0].image_path
            
            # 更新文档选择列表
            doc_choices = [(doc.name, doc_id) for doc_id, doc in self.documents.items()]
            dropdown_update = gr.update(choices=doc_choices, value=document.id)
            
            return info, preview_image, dropdown_update, dropdown_update
            
        except Exception as e:
            logger.error(f"文档处理失败: {e}")
            import traceback
            traceback.print_exc()
            return f"### 处理失败\n\n错误信息: {str(e)}", None, gr.update(), gr.update()
    
    def query(self, question, doc_id, top_k):
        """查询文档"""
        if not question or not question.strip():
            return "请输入问题", "", []
        
        if not self.documents:
            return "请先上传文档", "", []
        
        self._lazy_init()
        
        try:
            # 确定查询的文档
            document_ids = [doc_id] if doc_id else None
            
            # LangChain 检索
            retrieved_chunks = self.retriever.retrieve(
                query=question,
                top_k=int(top_k),
                document_ids=document_ids,
            )
            
            if not retrieved_chunks:
                return "没有找到相关内容，请尝试换一种方式提问。", "", []
            
            # 获取文档名称
            doc = self.documents.get(
                retrieved_chunks[0].document_id,
                Document(name="未知文档", file_path="", file_type="")
            )
            
            # LangChain 生成
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            
            response = loop.run_until_complete(
                self.generator.generate(
                    question=question,
                    retrieved_chunks=retrieved_chunks,
                    document_name=doc.name,
                )
            )
            
            loop.close()
            
            # 格式化引用信息
            citations_text = self._format_citations(response.citations)
            
            # 格式化检索结果
            retrieval_info = self._format_retrieval_info(retrieved_chunks)
            
            # 性能信息
            perf_info = f"\n\n---\n检索: {response.retrieval_time_ms:.0f}ms | 生成: {response.generation_time_ms:.0f}ms | 模型: {response.model_used}"
            
            # 收集相关图片
            images = []
            for chunk in retrieved_chunks:
                if chunk.image_path and Path(chunk.image_path).exists():
                    images.append(chunk.image_path)
            
            return response.answer, citations_text + "\n\n" + retrieval_info + perf_info, images[:4]
            
        except Exception as e:
            logger.error(f"查询失败: {e}")
            import traceback
            traceback.print_exc()
            return f"查询失败: {str(e)}", "", []
    
    def _format_citations(self, citations):
        """格式化引用信息"""
        if not citations:
            return ""
        
        lines = ["### 引用来源\n"]
        for i, cite in enumerate(citations, 1):
            line = f"{i}. **{cite.document_name}** - 第 {cite.page_num} 页"
            if cite.figure_id:
                line += f" ({cite.figure_id})"
            if cite.table_id:
                line += f" ({cite.table_id})"
            line += f"\n   > {cite.content_preview[:100]}..."
            lines.append(line)
        
        return "\n".join(lines)
    
    def _format_retrieval_info(self, chunks):
        """格式化检索信息"""
        if not chunks:
            return ""
        
        lines = ["### 检索片段\n"]
        for i, chunk in enumerate(chunks, 1):
            type_label = {
                "text": "文本",
                "title": "标题",
                "table": "表格",
                "figure": "图表",
                "formula": "公式",
            }.get(chunk.chunk_type, "内容")
            
            lines.append(
                f"{i}. {type_label} | 第 {chunk.page_num} 页 "
                f"| 相关度: {chunk.score:.3f}"
            )
        
        return "\n".join(lines)
    
    def get_page_image(self, doc_id, page_num):
        """获取文档页面图像"""
        if not doc_id or doc_id not in self.documents:
            return None
        
        doc = self.documents[doc_id]
        page_idx = int(page_num) - 1
        
        if 0 <= page_idx < len(doc.pages):
            page = doc.pages[page_idx]
            if page.image_path and Path(page.image_path).exists():
                return page.image_path
        
        return None


def create_interface():
    """创建 Gradio 界面"""
    app = LangChainDocumentQAApp()
    
    with gr.Blocks(title="多模态文档问答系统 (LangChain)") as interface:
        
        gr.Markdown(
            """
            # 多模态文档问答系统
            
            上传 PDF 文档或图片，系统将自动解析内容并支持智能问答。
            
            **组件**: LangChain + FAISS + BM25 + Qwen-VL/DeepSeek-VL
            """,
            elem_classes=["header"]
        )
        
        with gr.Tabs():
            # Tab 1: 文档上传
            with gr.Tab("文档上传"):
                with gr.Row():
                    with gr.Column(scale=1):
                        file_input = gr.File(
                            label="上传文档 (PDF/PNG/JPG)",
                            file_types=[".pdf", ".png", ".jpg", ".jpeg"],
                            type="filepath",
                        )
                        upload_btn = gr.Button("处理文档", variant="primary", size="lg")
                    
                    with gr.Column(scale=1):
                        upload_status = gr.Markdown(
                            "等待上传文档...",
                            label="处理状态"
                        )
                
                with gr.Row():
                    preview_image = gr.Image(
                        label="文档预览（第一页）",
                        type="filepath",
                        height=400,
                    )
            
            # Tab 2: 智能问答
            with gr.Tab("智能问答"):
                with gr.Row():
                    with gr.Column(scale=2):
                        doc_selector = gr.Dropdown(
                            label="选择文档",
                            choices=[],
                            interactive=True,
                        )
                        question_input = gr.Textbox(
                            label="输入问题",
                            placeholder="例如：图3展示了什么趋势？第2节的主要结论是什么？这个表格的数据有什么规律？",
                            lines=3,
                        )
                        with gr.Row():
                            top_k_slider = gr.Slider(
                                minimum=1,
                                maximum=10,
                                value=5,
                                step=1,
                                label="检索数量 (Top-K)",
                            )
                            query_btn = gr.Button("提问", variant="primary", size="lg")
                    
                    with gr.Column(scale=1):
                        gr.Markdown("### 示例问题")
                        example_questions = gr.Examples(
                            examples=[
                                ["这篇文档的主要内容是什么？"],
                                ["请总结文档的核心观点"],
                                ["表格中的数据有什么规律？"],
                                ["图表展示了什么趋势？"],
                                ["文档的结论是什么？"],
                                ["第一节讲了什么？"],
                            ],
                            inputs=question_input,
                        )
                
                with gr.Row():
                    with gr.Column(scale=2):
                        answer_output = gr.Markdown(
                            label="回答",
                            value="等待提问...",
                        )
                    
                    with gr.Column(scale=1):
                        citations_output = gr.Markdown(
                            label="引用与检索信息",
                            value="",
                        )
                
                with gr.Row():
                    related_images = gr.Gallery(
                        label="相关图表",
                        columns=4,
                        height=200,
                    )
            
            # Tab 3: 文档浏览
            with gr.Tab("文档浏览"):
                with gr.Row():
                    browse_doc_selector = gr.Dropdown(
                        label="选择文档",
                        choices=[],
                        interactive=True,
                    )
                    page_slider = gr.Slider(
                        minimum=1,
                        maximum=100,
                        value=1,
                        step=1,
                        label="页码",
                    )
                
                page_image = gr.Image(
                    label="页面内容",
                    type="filepath",
                    height=600,
                )
            
            # Tab 4: 系统信息
            with gr.Tab("系统信息"):
                gr.Markdown(f"""
                ### 系统配置
                
                | 配置项 | 值 |
                |--------|-----|
                | VLM 提供商 | {settings.VLM_PROVIDER} |
                | VLM 模型 | {settings.VLM_MODEL} |
                | Embedding 模型 | {settings.EMBEDDING_MODEL} |
                | 分块大小 | {settings.CHUNK_SIZE} |
                | 检索 Top-K | {settings.RETRIEVAL_TOP_K} |
                
                ### 技术栈
                
                - **LangChain**: RAG 框架
                - **FAISS**: 向量检索
                - **BM25**: 稀疏检索
                - **EnsembleRetriever**: 混合检索
                - **PyMuPDF**: PDF 解析
                - **PaddleOCR**: OCR & 版面分析
                """)
        
        # 事件绑定
        upload_btn.click(
            fn=app.upload_document,
            inputs=[file_input],
            outputs=[upload_status, preview_image, doc_selector, browse_doc_selector],
        )
        
        query_btn.click(
            fn=app.query,
            inputs=[question_input, doc_selector, top_k_slider],
            outputs=[answer_output, citations_output, related_images],
        )
        
        question_input.submit(
            fn=app.query,
            inputs=[question_input, doc_selector, top_k_slider],
            outputs=[answer_output, citations_output, related_images],
        )
        
        page_slider.change(
            fn=app.get_page_image,
            inputs=[browse_doc_selector, page_slider],
            outputs=[page_image],
        )
        
        browse_doc_selector.change(
            fn=app.get_page_image,
            inputs=[browse_doc_selector, page_slider],
            outputs=[page_image],
        )
    
    return interface


def main():
    """启动应用"""
    import os
    interface = create_interface()
    
    # 默认仅本地访问，不启用 Gradio 自带分享（避免下载 frpc 内网穿透）
    # 如需临时公网链接可设 GRADIO_SHARE=1
    share = os.environ.get("GRADIO_SHARE", "0") == "1"
    
    interface.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=share,
        show_error=True,
        theme=gr.themes.Soft(),
        css=".container { max-width: 1200px; margin: auto; } .header { text-align: center; margin-bottom: 20px; }",
    )


if __name__ == "__main__":
    main()
