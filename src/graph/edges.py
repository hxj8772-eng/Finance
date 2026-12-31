"""RAG Agent 图中的条件边路由函数。"""

from src.config.settings import settings
from src.models.state import RAGState


def route_after_guardrails(state: RAGState) -> str:
    """根据安全检查状态决定后续路由。"""
    status = state.get("guardrail_status", "clean")
    if status == "clean":
        return "clean"
    return "blocked"


def route_after_router(state: RAGState) -> str:
    """根据问题意图和复杂度选择后续路径（Sprint 7.6）。

    当 intent="retrieval" 时，继续根据 `query_complexity` 分流：
    - simple_lookup：走现有快速链路（retrieval → reranker → grader → ...）
    - research_required：进入 research agent 子图

    Agent 子图内部复用同一个 retrieval 节点，因此会继承 RBAC 和实体过滤；
    子问题的 chunks 已由 Agent 整理，完成后跳过常规的检索后 grader。
    意图值未知或格式错误时，采用防御性处理并转入 clarification。
    """
    intent = state.get("query_intent", "retrieval")
    if intent == "out_of_scope":
        return "out_of_scope"
    if intent == "clarification":
        return "clarification"
    if intent == "retrieval":
        complexity = state.get("query_complexity") or "simple_lookup"
        if complexity == "research_required":
            return "research_required"
        return "retrieval"
    # 意图未知时采用防御性 fallback。
    return "clarification"


def route_after_grading(state: RAGState) -> str:
    """根据相关性评估结果，选择继续生成、重试检索或返回无结果。"""
    relevant_chunks = state.get("relevant_chunks", [])
    retry_count = state.get("retrieval_retry_count", 0)

    if len(relevant_chunks) >= settings.GRADING_MIN_RELEVANT_CHUNKS:
        return "sufficient"
    elif retry_count < settings.MAX_RETRIEVAL_RETRIES:
        return "retry"
    return "no_info"


def route_after_retrieval_evaluator(state: RAGState) -> str:
    """根据可选的选择性检索评估结果决定是否重试。"""
    decision = state.get("retrieval_evaluator_decision", "accept")
    if decision == "retry":
        retry_count = state.get("retrieval_retry_count", 0)
        if retry_count < settings.MAX_RETRIEVAL_RETRIES:
            return "retry"
    return "accept"


def route_after_hallucination(state: RAGState) -> str:
    """根据幻觉检查结果决定通过、重新生成或附加免责声明。"""
    status = state.get("hallucination_status", "grounded")
    score = state.get("hallucination_score", 1.0)
    retry_count = state.get("generation_retry_count", 0)

    if status == "grounded" and score >= settings.HALLUCINATION_THRESHOLD:
        return "grounded"
    elif retry_count < settings.MAX_GENERATION_RETRIES:
        return "retry"
    # 重试次数耗尽后继续向下游传递，并附加免责声明。
    return "disclaimer"


def route_after_hitl(state: RAGState) -> str:
    """根据 HITL 人工审批状态决定后续路径。"""
    requires_approval = state.get("requires_human_approval", False)
    decision = state.get("human_decision")

    if not requires_approval:
        return "no_approval_needed"
    elif decision == "approved":
        return "approved"
    elif decision == "rejected":
        return "rejected"
    return "no_approval_needed"
