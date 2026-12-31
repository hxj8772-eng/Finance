import logging

from langchain_core.messages import AIMessage, HumanMessage

from src.config.prompts import QUERY_CONTEXTUALIZER_PROMPT
from src.models.state import RAGState
from src.services.guardrails_service import (
    check_injection_llm,
    check_injection_llm_guard,
    check_injection_regex,
    detect_pii,
)
from src.services.llm_factory import LLMFactory

logger = logging.getLogger(__name__)


def _format_history(messages: list, max_turns: int = 3) -> str:
    """整理最近 N 轮历史对话（不含当前消息），供上下文补全使用。"""
    prior = messages[:-1]
    if not prior:
        return ""
    # 只保留最近 max_turns*2 条消息（每轮包含 human 和 ai 各一条）。
    recent = prior[-(max_turns * 2):]
    lines = []
    for msg in recent:
        if isinstance(msg, HumanMessage):
            lines.append(f"User: {msg.content}")
        elif isinstance(msg, AIMessage):
            # 截断过长的 AI 回复，以控制上下文窗口大小。
            content = msg.content[:400] + ("..." if len(msg.content) > 400 else "")
            lines.append(f"Assistant: {content}")
    return "\n".join(lines)


def _contextualize_query(query: str, messages: list) -> str:
    """结合历史对话，将追问改写成可独立理解的问题。

    没有历史对话或改写失败时，返回原始问题。
    """
    if len(messages) <= 1:
        return query

    history = _format_history(messages)
    if not history:
        return query

    try:
        llm = LLMFactory.get_router_llm()
        prompt = QUERY_CONTEXTUALIZER_PROMPT.format(history=history, query=query)
        result = llm.invoke([HumanMessage(content=prompt)])
        rewritten = result.content.strip().strip('"').strip("'")
        if rewritten and rewritten.lower() != query.lower():
            logger.info(f"Contextualized query: '{query}' -> '{rewritten}'")
            return rewritten
        return query
    except Exception as e:
        logger.warning(f"Query contextualization failed, using original: {e}")
        return query


def guardrails_node(state: RAGState) -> dict:
    """执行 PII 检测、三层 prompt injection 防护和追问上下文补全。

    防护层按成本和延迟从低到高执行：
    1. Regex 规则（约 0ms）：拦截明显模式。
    2. LLM Guard 模型（约 100ms）：识别更复杂的攻击。
    3. LLM 分类器（约 1–2s）：仅处理难以判断的边界情况。

    安全检查通过后，结合历史对话补全追问（例如“那 Microsoft 呢？”），
    让后续检索和生成拿到可独立理解的问题。
    """
    messages = state.get("messages", [])
    if not messages:
        return {"guardrail_status": "clean", "sanitized_query": "", "detected_pii_entities": []}

    query = messages[-1].content

    # --- PII 检测（始终首先执行）---
    sanitized_query, pii_entities = detect_pii(query)
    if pii_entities:
        logger.warning(f"PII detected and redacted: {[e['type'] for e in pii_entities]}")

    blocked = {"guardrail_status": "injection_detected", "sanitized_query": sanitized_query, "detected_pii_entities": pii_entities}

    # --- 第一层：Regex（成本最低）---
    if check_injection_regex(query):
        logger.warning(f"Injection blocked by Layer 1 (regex): {query[:100]}")
        return blocked

    # --- 第二层：LLM Guard（本地模型）---
    is_injection, risk_score = check_injection_llm_guard(query)
    if is_injection:
        logger.warning(f"Injection blocked by Layer 2 (LLM Guard, score={risk_score:.2f}): {query[:100]}")
        return blocked

    # --- 第三层：LLM 分类器（仅处理临界情况）---
    # 只有当 LLM Guard 返回中等风险分数（0.5–0.9）时才触发第三层。
    if risk_score >= 0.5:
        is_injection, confidence = check_injection_llm(query)
        if is_injection and confidence >= 0.7:
            logger.warning(f"Injection blocked by Layer 3 (LLM, conf={confidence:.2f}): {query[:100]}")
            return blocked

    # --- 查询上下文化（解析多轮对话中的指代）---
    # The strict approval-followup path already has a deterministic answer;
    # do not send approval history to the query-rewriting LLM.
    contextualized = sanitized_query if state.get("approval_followup_response") else _contextualize_query(sanitized_query, messages)

    return {
        "guardrail_status": "clean",
        "sanitized_query": contextualized,
        "detected_pii_entities": pii_entities,
    }
