import logging

from src.config.rbac_config import get_permissions
from src.config.settings import settings
from src.models.state import RAGState
from src.services.embeddings import embed_text
from src.services.multi_hyde import generate_hypotheticals
from src.services.vector_store import build_retrieval_filter, get_qdrant_client, hybrid_search

logger = logging.getLogger(__name__)


# RRF 常数，标准值为 60。取值越高，不同检索路径的排名差异越平缓；
# 取值越低，越突出排名靠前的结果。60 是文献中的默认值（Cormack 等，2009），
# 也与 Qdrant 内部使用的值一致。
_RRF_K = 60


def _chunk_id(chunk: dict) -> tuple:
    """生成稳定的 chunk 标识，用于合并多个 HyDE 检索路径的重复结果。"""
    meta = chunk.get("metadata", {})
    return (
        meta.get("source_file", "?"),
        meta.get("chunk_index", meta.get("id", id(chunk))),
    )


def _rrf_fuse(paths: list[list[dict]], top_k: int) -> list[dict]:
    """使用 Reciprocal Rank Fusion（RRF）合并多条检索路径的结果。

    每条路径的结果已按相关性排序。chunk 的 RRF 分数为它在各路径中
    `sum(1 / (k + rank_i))` 的总和。返回分数最高的 top_k 个 chunk；
    同一 chunk_id 采用得分最高实例中的 payload 和 metadata。
    """
    by_id: dict[tuple, dict] = {}
    scores: dict[tuple, float] = {}
    for path in paths:
        for rank, chunk in enumerate(path):
            cid = _chunk_id(chunk)
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (_RRF_K + rank + 1)
            existing = by_id.get(cid)
            if existing is None or chunk.get("score", 0.0) > existing.get("score", 0.0):
                by_id[cid] = chunk
    ranked_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)
    return [by_id[cid] for cid in ranked_ids[:top_k]]


def retrieval_node(state: RAGState) -> dict:
    """执行 dense + BM25 sparse 混合检索，并通过 RRF 融合结果。

    默认先召回较大的候选池（top_k=50），再由 reranker 缩小为 grader 和
    generator 使用的结果集。

    启用 `ENABLE_MULTI_HYDE` 时，还会生成多个模拟 10-K 文本的假设段落，
    分别检索后与原始查询结果一起做 RRF 融合；生成失败时回退到单查询检索。
    """
    query = state.get("retrieval_query") or state.get("sanitized_query", "")
    allowed_doc_types = state.get("allowed_doc_types", ["10k"])
    user_role = state.get("user_role", "analyst")
    target_company = state.get("target_company")
    target_fiscal_year = state.get("target_fiscal_year")

    permissions = get_permissions(user_role)
    allowed_confidentiality = permissions["allowed_confidentiality"]

    try:
        retrieval_filter = build_retrieval_filter(
            allowed_doc_types=allowed_doc_types,
            allowed_confidentiality=allowed_confidentiality,
            target_company=target_company,
            target_fiscal_year=target_fiscal_year,
        )
        client = get_qdrant_client()

        chunks = _multi_path_search(
            client=client,
            query=query,
            target_company=target_company,
            target_fiscal_year=target_fiscal_year,
            rbac_filter=retrieval_filter,
            top_k=settings.RETRIEVAL_TOP_K,
        )
        initial_count = len(chunks)
        retrieval_fallback_used = False

        # 逐步放宽过滤条件：如果严格的实体+年份过滤得到的候选过少，先移除年份条件，再移除公司条件。
        if len(chunks) < settings.GRADING_MIN_RELEVANT_CHUNKS:
            if target_company and target_fiscal_year:
                relaxed_filter = build_retrieval_filter(
                    allowed_doc_types=allowed_doc_types,
                    allowed_confidentiality=allowed_confidentiality,
                    target_company=target_company,
                    target_fiscal_year=None,
                )
                relaxed = _multi_path_search(
                    client=client,
                    query=query,
                    target_company=target_company,
                    target_fiscal_year=None,
                    rbac_filter=relaxed_filter,
                    top_k=settings.RETRIEVAL_TOP_K,
                )
                if len(relaxed) > len(chunks):
                    chunks = relaxed
                    retrieval_fallback_used = True
            if len(chunks) < settings.GRADING_MIN_RELEVANT_CHUNKS and target_company:
                relaxed_filter = build_retrieval_filter(
                    allowed_doc_types=allowed_doc_types,
                    allowed_confidentiality=allowed_confidentiality,
                    target_company=None,
                    target_fiscal_year=None,
                )
                relaxed = _multi_path_search(
                    client=client,
                    query=query,
                    target_company=None,
                    target_fiscal_year=None,
                    rbac_filter=relaxed_filter,
                    top_k=settings.RETRIEVAL_TOP_K,
                )
                if len(relaxed) > len(chunks):
                    chunks = relaxed
                    retrieval_fallback_used = True

        filter_info = f"company={target_company},year={target_fiscal_year}" if target_company else "no-company-filter"
        fallback_info = f" [FALLBACK from {initial_count}]" if retrieval_fallback_used else ""
        hyde_info = " [multi-HyDE]" if settings.ENABLE_MULTI_HYDE else ""
        logger.info(f"Retrieved {len(chunks)} hybrid candidates ({filter_info}){fallback_info}{hyde_info} for: {query[:60]}...")
        from src.services.event_log import emit
        emit("retrieval", target_company=target_company, target_fiscal_year=target_fiscal_year,
             n_candidates=len(chunks), initial_count=initial_count,
             fallback_used=retrieval_fallback_used, multi_hyde=bool(settings.ENABLE_MULTI_HYDE),
             query_preview=query[:120])
        return {
            "retrieved_chunks": chunks,
            "retrieval_fallback_used": retrieval_fallback_used,
        }

    except Exception as e:
        logger.error(f"Retrieval failed: {e}", exc_info=True)
        return {"retrieved_chunks": [], "retrieval_fallback_used": False}


def _multi_path_search(
    *,
    client,
    query: str,
    target_company: str | None,
    target_fiscal_year: int | None,
    rbac_filter,
    top_k: int,
) -> list[dict]:
    """对原始查询和（启用时的）多个 Multi-HyDE 假设文本执行 hybrid_search，再用 RRF 融合。

    Multi-HyDE 未启用或没有生成假设文本时，退回单路径检索。
    """
    base_results = hybrid_search(
        client=client,
        query_text=query,
        query_dense_vector=embed_text(query),
        rbac_filter=rbac_filter,
        top_k=top_k,
    )

    if not settings.ENABLE_MULTI_HYDE:
        return base_results

    hypotheticals = generate_hypotheticals(
        query=query,
        target_company=target_company,
        target_fiscal_year=target_fiscal_year,
        n=settings.MULTI_HYDE_N,
    )
    if not hypotheticals:
        return base_results

    paths = [base_results]
    for h in hypotheticals:
        try:
            hyde_results = hybrid_search(
                client=client,
                query_text=h,
                query_dense_vector=embed_text(h),
                rbac_filter=rbac_filter,
                top_k=top_k,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"Multi-HyDE path search failed ({type(exc).__name__}): {exc}")
            continue
        paths.append(hyde_results)

    logger.info(f"Multi-HyDE: fused {len(paths)} retrieval paths ({len(hypotheticals)} hypotheticals)")
    return _rrf_fuse(paths, top_k=top_k)
