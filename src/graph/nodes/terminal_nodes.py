"""非检索路径的终止节点：拦截、超出范围、无结果和澄清。"""

import logging

from langchain_core.messages import AIMessage

from src.config.prompts import BLOCKED_RESPONSE, CLARIFICATION_RESPONSE, NO_INFO_RESPONSE, OUT_OF_SCOPE_RESPONSE
from src.config.rbac_config import get_permissions
from src.models.state import RAGState
from src.services.embeddings import embed_text
from src.services.vector_store import get_qdrant_client, hybrid_search

logger = logging.getLogger(__name__)


def blocked_response_node(state: RAGState) -> dict:
    return {"final_response": BLOCKED_RESPONSE, "response_metadata": {"reason": state.get("guardrail_status", "blocked")},
            "messages": [AIMessage(content=BLOCKED_RESPONSE)]}


def approval_followup_node(state: RAGState) -> dict:
    """Return the owner-checked audit answer and persist it as a normal turn."""
    answer = state.get("approval_followup_response") or "Approval history is unavailable."
    return {"final_response": answer, "response_metadata": {"reason": "approval_followup"},
            "messages": [AIMessage(content=answer)]}


def out_of_scope_node(state: RAGState) -> dict:
    return {"final_response": OUT_OF_SCOPE_RESPONSE, "response_metadata": {"reason": "out_of_scope"}}


def clarification_node(state: RAGState) -> dict:
    return {"final_response": CLARIFICATION_RESPONSE, "response_metadata": {"reason": "clarification"}}


def _rbac_blocked_doc_types(state: RAGState) -> set[str]:
    """不应用 RBAC 过滤，探测语料中是否存在匹配问题的受限文档类型。

    返回用户角色无权读取的 doc_type 集合；若集合为空，则说明无结果并非由 RBAC
    限制造成，而是语料中没有对应数据。
    """
    query = state.get("retrieval_query") or state.get("sanitized_query", "")
    user_role = state.get("user_role", "")
    if not query or not user_role:
        return set()

    perms = get_permissions(user_role)
    allowed_doc_types = perms.get("allowed_doc_types", [])
    if "*" in allowed_doc_types:
        return set()

    try:
        client = get_qdrant_client()
        unfiltered = hybrid_search(
            client=client,
            query_text=query,
            query_dense_vector=embed_text(query),
            rbac_filter=None,
            top_k=5,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"RBAC probe failed ({type(exc).__name__}): {exc}")
        return set()

    blocked: set[str] = set()
    for chunk in unfiltered:
        meta = chunk.get("metadata", {}) or {}
        dt = meta.get("doc_type")
        if dt and dt not in allowed_doc_types:
            blocked.add(dt)
    return blocked


def no_info_node(state: RAGState) -> dict:
    """相关 chunks 为空时的终止节点。

    若空结果由 RBAC 过滤造成，则提示缺少权限的文档类型；否则返回通用的
    “未找到相关信息”提示。

    权衡：告知受限的 doc_type 会泄露该类文档存在。作品集演示中，这能提供有用的
    “切换到 /role finance”提示；真实企业环境若需防范恶意用户，应让权限拒绝与
    普通的无结果提示无法区分，避免文档类别被枚举。
    """
    blocked = _rbac_blocked_doc_types(state)
    if blocked:
        user_role = state.get("user_role", "")
        perms = get_permissions(user_role)
        allowed = perms.get("allowed_doc_types", [])
        allowed_str = ", ".join(allowed) if "*" not in allowed else "all document types"
        blocked_str = ", ".join(sorted(blocked))
        msg = (
            f"**Access restricted.** This question matches documents of type **{blocked_str}**, "
            f"which your role (**{user_role}**) cannot read. "
            f"You currently have access to: **{allowed_str}**.\n\n"
            f"Switch to a role with access via `/role <name>`. "
            f"Try `finance` for invoices and expense policies, or `clevel` for confidential reports."
        )
        return {"final_response": msg, "response_metadata": {"reason": "rbac_restricted", "blocked_doc_types": sorted(blocked)}}

    return {"final_response": NO_INFO_RESPONSE, "response_metadata": {"reason": "no_relevant_info"}}
