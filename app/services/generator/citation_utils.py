"""引用解析与构造的共享工具，供各生成器复用。"""

import re
from typing import List

from app.models import Citation, RetrievedChunk


_CITATION_PATTERNS = [
    (r"\[Page\s*(\d+)\]", "page"),
    (r"\[第\s*(\d+)\s*页\]", "page"),
    (r"\[Figure\s*(\d+)\]", "figure"),
    (r"\[图\s*(\d+)\]", "figure"),
    (r"\[Table\s*(\d+)\]", "table"),
    (r"\[表\s*(\d+)\]", "table"),
]


def make_citation(
    chunk: RetrievedChunk,
    document_name: str,
    figure_id: str = None,
    table_id: str = None,
) -> Citation:
    preview = chunk.content[:150]
    if len(chunk.content) > 150:
        preview += "..."
    return Citation(
        chunk_id=chunk.chunk_id,
        document_id=chunk.document_id,
        document_name=document_name,
        page_num=chunk.page_num,
        chunk_type=chunk.chunk_type,
        content_preview=preview,
        relevance_score=chunk.score,
        figure_id=figure_id,
        table_id=table_id,
    )


def extract_citations(
    answer: str,
    chunks: List[RetrievedChunk],
    document_name: str,
    fallback_top_n: int = 3,
) -> List[Citation]:
    citations: List[Citation] = []
    seen = set()

    for pattern, ref_type in _CITATION_PATTERNS:
        for match in re.findall(pattern, answer, re.IGNORECASE):
            ref_num = int(match)
            for chunk in chunks:
                if chunk.chunk_id in seen:
                    continue
                meta = chunk.metadata or {}
                if ref_type == "page" and chunk.page_num == ref_num:
                    citations.append(make_citation(chunk, document_name))
                    seen.add(chunk.chunk_id)
                    break
                if ref_type == "figure":
                    fig_id = meta.get("figure_id", "")
                    if f"Figure {ref_num}" in fig_id or f"图 {ref_num}" in fig_id:
                        citations.append(make_citation(chunk, document_name, figure_id=fig_id))
                        seen.add(chunk.chunk_id)
                        break
                if ref_type == "table":
                    tab_id = meta.get("table_id", "")
                    if f"Table {ref_num}" in tab_id or f"表 {ref_num}" in tab_id:
                        citations.append(make_citation(chunk, document_name, table_id=tab_id))
                        seen.add(chunk.chunk_id)
                        break

    if not citations:
        for chunk in chunks[:fallback_top_n]:
            if chunk.chunk_id not in seen:
                citations.append(make_citation(chunk, document_name))
                seen.add(chunk.chunk_id)

    return citations
