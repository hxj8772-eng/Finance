import logging
from concurrent.futures import ThreadPoolExecutor

from langchain_core.messages import HumanMessage

from src.config.prompts import GRADER_PROMPT
from src.config.settings import settings
from src.models.schemas import GradeResult
from src.models.state import RAGState
from src.services.candidate_validator import validate_candidates
from src.services.llm_factory import LLMFactory
from src.services.llm_retry import retry_llm_call
from src.services.ltr_gate_service import build_features, dump_feature_log, score_candidates

logger = logging.getLogger(__name__)

# 每个 chunk 的 LLM 相关性评估采用并行执行。每次 grader 调用是独立的 OpenAI 请求，
# 因此使用 8 路 ThreadPoolExecutor 并发处理（或并发处理通过前两层筛选的全部 chunk）。
# 对当前评测负载而言，OpenAI Tier 1 的并发额度足够：一次评测一个问题，同时最多 8 个 grader 请求。
# Sprint 7.17 后续改动：并行度可通过环境变量调整；当 grader 使用 Llama-3.3-70B 时，
# Fireworks 免费套餐评测可降低突发请求速率，以适配其 RPM 限制。
import os as _os
_GRADER_PARALLELISM = int(_os.environ.get("GRADER_PARALLELISM", "8"))


def _entity_match(chunk: dict, target_company: str | None) -> bool:
    """根据 chunk metadata 确定性地检查公司实体是否匹配。

    target_company 为空时放行全部 chunk（通用或比较类问题）；公司匹配时放行；
    否则不调用 LLM，直接过滤。Qdrant 检索已按公司过滤，这里是纵深防御，
    用于拦截极少数混入的跨公司 chunk。
    """
    if target_company is None:
        return True
    chunk_company = (chunk.get("metadata") or {}).get("company")
    return chunk_company == target_company


def grader_node(state: RAGState) -> dict:
    """评估重排后的 chunk 是否相关，并只保留相关内容。

    先按 metadata 确定性过滤公司不匹配的 chunk（不消耗 LLM 调用），再由 LLM
    判断剩余内容的主题相关性。优先读取 `reranked_chunks`，减少对低相关候选的
    LLM 调用；若重排结果为空，则防御性地回退到 `retrieved_chunks`。
    """
    query = state.get("sanitized_query", "")
    chunks = state.get("reranked_chunks") or state.get("retrieved_chunks", [])
    target_company = state.get("target_company")
    target_fiscal_year = state.get("target_fiscal_year")

    if not chunks:
        return {
            "relevant_chunks": [],
            "grading_results": [],
            "grader_fallback_used": False,
        }

    candidate_diagnostics: list[dict] = []
    if settings.ENABLE_DETERMINISTIC_VALIDATOR:
        chunks, validator_diag = validate_candidates(
            query=query,
            candidates=chunks,
            target_company=target_company,
            target_fiscal_year=target_fiscal_year,
            min_keep=settings.VALIDATOR_MIN_KEEP,
        )
        candidate_diagnostics.extend(validator_diag)

    ltr_scores = None
    if settings.ENABLE_LTR_GATE:
        feats = build_features(query=query, candidates=chunks, target_company=target_company, target_fiscal_year=target_fiscal_year)
        ltr_scores = score_candidates(feats, settings.LTR_GATE_MODEL_PATH)
        dump_feature_log("data/diagnostics/ltr_features.jsonl", query, feats, ltr_scores)
        if ltr_scores:
            candidate_diagnostics.extend(
                {"candidate_id": i, "ltr_score": s} for i, s in enumerate(ltr_scores)
            )

    llm = LLMFactory.get_grader_llm()
    structured_llm = llm.with_structured_output(GradeResult)

    # Sprint 8e：按（query、chunk）缓存 grader 判定。每个问题大约需要 8 次 LLM 调用；
    # 同一 query 重试检索时，同一 chunk 可能被重复评估，因此缓存命中率高、风险低。
    # temperature=0 时判定具有确定性，缓存不会影响正确性。
    from src.services.result_cache import _KEY_PREFIX, _client, _hash_key

    grader_cache_prefix = _KEY_PREFIX["grader"]
    grader_model = settings.GRADER_MODEL

    # 预处理阶段（串行，不调用 LLM）：执行第 1、2 层筛选和缓存查询，
    # 将 chunk 分为可直接判定（实体不匹配 / LTR 保留 / LTR 丢弃 / 命中缓存）和需要 LLM 评估两类。
    # 将每个 chunk 的判定结果按索引记录，方便并行 LLM 阶段结束后按原顺序重新组合。
    pending_indices: list[int] = []
    decisions: dict[int, dict] = {}  # chunk_id -> {relevant, reason}
    rejected_by_entity = 0
    cache_hits = 0

    for i, chunk in enumerate(chunks):
        # 第一层：基于元数据的低成本实体检查。
        if not _entity_match(chunk, target_company):
            rejected_by_entity += 1
            chunk_co = (chunk.get("metadata") or {}).get("company", "?")
            decisions[i] = {
                "relevant": False,
                "reason": f"Entity mismatch: chunk is from '{chunk_co}', query targets '{target_company}'",
            }
            continue

        # 第二层：LTR 高置信度保留或丢弃（可选）。
        if ltr_scores is not None and i < len(ltr_scores):
            s = ltr_scores[i]
            if s <= settings.LTR_GATE_LOW_CONFIDENCE:
                decisions[i] = {"relevant": False, "reason": f"LTR gate low-confidence drop ({s:.3f})"}
                continue
            if s >= settings.LTR_GATE_HIGH_CONFIDENCE:
                decisions[i] = {"relevant": True, "reason": f"LTR gate high-confidence keep ({s:.3f})"}
                continue

        # 第二层半：查询结果缓存。若完全相同的（model、query、chunk）组合已评估过，则跳过 LLM 调用。
        chunk_text = chunk.get("content", "")
        cache_key = grader_cache_prefix + _hash_key(grader_model, query, chunk_text)
        cached = _client.get(cache_key)
        if isinstance(cached, dict) and "relevant" in cached:
            decisions[i] = {
                "relevant": bool(cached["relevant"]),
                "reason": cached.get("reason", "cache hit"),
            }
            cache_hits += 1
            continue

        # 第三层候选：需要调用 LLM 评估。
        pending_indices.append(i)

    # 第三层（并行）：由 LLM 评估剩余 chunk 与问题主题的相关性。
    # 每次调用都使用 retry_llm_call，以免 OpenAI 的暂时性故障（连接重置、速率限制突发、短暂的 5xx）
    # 被误判为“不相关”；过去这类错误会让每轮 FinanceBench 评测约有 1 题被错误拒答，并将错误结果写入缓存。
    def _grade_one(idx: int) -> tuple[int, dict]:
        chunk = chunks[idx]
        chunk_text = chunk["content"]
        prompt = GRADER_PROMPT.format(query=query, chunk=chunk_text)

        def _invoke() -> GradeResult:
            return structured_llm.invoke([HumanMessage(content=prompt)])

        try:
            result: GradeResult = retry_llm_call(_invoke, label=f"grader chunk {idx}")
            decision = {"relevant": result.relevant, "reason": result.reason}
            # Sprint 8e：缓存判定结果，使下一轮对完全相同（query、chunk）组合的检索重试跳过 LLM 调用。
            cache_key = grader_cache_prefix + _hash_key(grader_model, query, chunk_text)
            _client.set(cache_key, decision)
            return idx, decision
        except Exception as e:
            logger.warning(f"Grading failed for chunk {idx} after retries, marking as irrelevant: {e}")
            # 不缓存错误：暂时性故障不应污染之后重试时使用的判定结果。
            return idx, {"relevant": False, "reason": f"Grading error: {type(e).__name__}: {str(e)[:200]}"}

    if pending_indices:
        # 并行度取“需要 LLM 评估的 chunk 数”和“配置的并行上限”两者中的较小值，
        # 避免创建多余的 worker。
        max_workers = min(_GRADER_PARALLELISM, len(pending_indices))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for idx, decision in pool.map(_grade_one, pending_indices):
                decisions[idx] = decision

    # 按原始 chunk 顺序重新组合，保留下游所需的 reranker 排序。
    grading_results = []
    relevant_chunks = []
    for i, chunk in enumerate(chunks):
        d = decisions.get(i, {"relevant": False, "reason": "missing decision (defensive)"})
        grading_results.append({"chunk_id": i, "relevant": d["relevant"], "reason": d["reason"]})
        if d["relevant"]:
            relevant_chunks.append(chunk)

    # Sprint 7.7 Day 7：grader 层的空上下文 fallback。
    # 如果 grader 拒绝所有 chunk（LLM 判定过严或 LTR 过度自信），下游会收到空列表并拒答。
    # 曾尝试改为直接放行 reranker 的 Top-K chunk。
    #
    # 实验结论——Day 7 在 FinanceBench 开发集上的测试（后续会提交代码）：
    #   - 基线中 14 个空上下文问题，无一被挽救。
    #   - 1 道原本通过的问题退化（额外噪声影响了答案综合）。
    #   - 结论：被拒绝的 chunk 确实不相关，强行放行无济于事；这与 Sprint 7a 的 hybrid + rerank 结论一致。
    #
    # 代码保留在 ENABLE_GRADER_EMPTY_CONTEXT_FALLBACK 功能开关后面（默认 False），
    # 供未来对下游生成器更宽容的部署选择启用，同时避免当前配置下 FinanceBench 表现退化。
    grader_fallback_used = False
    if (
        settings.ENABLE_GRADER_EMPTY_CONTEXT_FALLBACK
        and not relevant_chunks
        and chunks
    ):
        # 跳过实体匹配阶段已拒绝的 chunk：这些跨公司片段可能涉及 RBAC 权限边界，不能让它们进入后续流程。
        salvageable = [
            (i, chunk) for i, chunk in enumerate(chunks)
            if _entity_match(chunk, target_company)
        ]
        if salvageable:
            fallback_n = min(settings.GRADING_MIN_RELEVANT_CHUNKS, len(salvageable))
            relevant_chunks = [chunk for _, chunk in salvageable[:fallback_n]]
            for i, _ in salvageable[:fallback_n]:
                # 更新 grading_results，使诊断信息能识别这是 fallback 结果。
                grading_results[i] = {
                    "chunk_id": i,
                    "relevant": True,
                    "reason": "GRADER FALLBACK: all chunks failed grading; passing through top reranked (best-effort)",
                }
            grader_fallback_used = True
            logger.warning(
                f"Grader fallback: 0/{len(chunks)} relevant after grading; passing through "
                f"top {fallback_n} reranked entity-matched chunks (best-effort)"
            )

    entity_msg = f", {rejected_by_entity} rejected by entity mismatch" if rejected_by_entity else ""
    cache_msg = f", {cache_hits} cache hits" if cache_hits else ""
    fallback_msg = " [GRADER FALLBACK]" if grader_fallback_used else ""
    logger.info(
        f"Grading: {len(relevant_chunks)}/{len(chunks)} chunks relevant "
        f"(min={settings.GRADING_MIN_RELEVANT_CHUNKS}{entity_msg}{cache_msg}, "
        f"{len(pending_indices)} sent to LLM in parallel){fallback_msg}"
    )
    from src.services.event_log import emit
    emit("grader", n_input=len(chunks), n_relevant=len(relevant_chunks),
         n_rejected_entity=rejected_by_entity, n_cache_hit=cache_hits,
         n_sent_to_llm=len(pending_indices), fallback_used=grader_fallback_used,
         grader_model=grader_model, parallelism=_GRADER_PARALLELISM)

    return {
        "relevant_chunks": relevant_chunks,
        "grading_results": grading_results,
        "candidate_diagnostics": candidate_diagnostics,
        "grader_fallback_used": grader_fallback_used,
    }
