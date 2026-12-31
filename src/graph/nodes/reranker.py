"""Reranker 节点：将混合检索召回的候选集缩小为最相关的 top-K。

读取 `retrieved_chunks`（约 50 条 dense + BM25 候选），用 cross-encoder
对照清洗后的查询逐条打分，并将 top-K 写入 `reranked_chunks`。
后续 grader 和 generator 使用重排结果，而不是原始召回池。
"""

import logging

from src.config.settings import settings
from src.models.state import RAGState
from src.services.reranker_service import rerank

logger = logging.getLogger(__name__)


def reranker_node(state: RAGState) -> dict:
    """使用 cross-encoder 对召回候选重排，并选出 top-K。"""
    query = state.get("retrieval_query") or state.get("sanitized_query", "")
    candidates = state.get("retrieved_chunks", [])

    if not candidates:
        return {"reranked_chunks": []}

    top_k = settings.RERANKER_TOP_K
    reranked = rerank(query, candidates, top_k=top_k)
    logger.info(
        f"Reranked {len(candidates)} -> {len(reranked)} chunks "
        f"(top score: {reranked[0]['rerank_score']:.3f} | bottom: {reranked[-1]['rerank_score']:.3f})"
    )
    from src.services.event_log import emit
    emit("reranker", n_input=len(candidates), n_kept=len(reranked),
         top_score=reranked[0]["rerank_score"] if reranked else None,
         bottom_score=reranked[-1]["rerank_score"] if reranked else None,
         top_k=top_k)
    return {"reranked_chunks": reranked}
