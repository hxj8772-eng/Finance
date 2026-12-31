"""幻觉检查节点：核实生成的回答是否有检索来源支撑。

默认通过 LLMFactory 使用 Claude Sonnet 4.6，并以 OpenAI 作为 fallback。
若回答金额达到用户角色对应的 HITL 阈值，则升级到 Claude Opus 4.7 检查，
将额外成本限制在需要人工审批的回答上。支持时为 system prompt 标记
Anthropic ephemeral prompt caching。
"""

import logging

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage

from src.config.prompts import (
    HALLUCINATION_CHECK_SYSTEM_PROMPT,
    HALLUCINATION_CHECK_USER_TEMPLATE,
)
from src.config.rbac_config import get_permissions
from src.graph.nodes.hitl_gate import _extract_max_amount
from src.models.schemas import HallucinationCheck
from src.models.state import RAGState
from src.services.llm_factory import LLMFactory

logger = logging.getLogger(__name__)


def _is_high_stakes(answer: str, user_role: str) -> bool:
    """回答中出现达到或超过用户角色 HITL 阈值的金额时返回 True。

    复用 hitl_gate 的金额提取逻辑以保持一致。该角色未启用 HITL 时返回 False，
    使用标准 Sonnet 检查流程。
    """
    threshold = get_permissions(user_role).get("requires_hitl_above")
    if threshold is None:
        return False
    return _extract_max_amount(answer) > threshold


def _build_system_message(llm) -> SystemMessage:
    """构造 SystemMessage；适用时附加 Anthropic cache_control。

    当前 HALLUCINATION_CHECK_SYSTEM_PROMPT 约 217 token，低于 Anthropic 最小约
    1024 token 的可缓存块大小，因此独立执行时通常不会实际创建缓存。
    """
    if isinstance(llm, ChatAnthropic):
        return SystemMessage(content=[
            {
                "type": "text",
                "text": HALLUCINATION_CHECK_SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }
        ])
    return SystemMessage(content=HALLUCINATION_CHECK_SYSTEM_PROMPT)


def hallucination_checker_node(state: RAGState) -> dict:
    """检查生成的回答是否有检索到的来源作为依据。"""
    answer = state.get("generated_answer", "")
    chunks = state.get("relevant_chunks", [])
    user_role = state.get("user_role", "analyst")

    if not answer or not chunks:
        return {"hallucination_status": "grounded", "hallucination_score": 1.0}

    sources = "\n\n---\n\n".join(
        f"[{chunk.get('metadata', {}).get('source_file', 'Unknown')}]\n"
        f"{chunk.get('raw_content') or chunk.get('content', '')}"
        for chunk in chunks
    )

    user_prompt = HALLUCINATION_CHECK_USER_TEMPLATE.format(sources=sources, answer=answer)
    retry_count = state.get("generation_retry_count", 0)

    # 若答案需要 HITL 审批，则路由到 Opus 4.7；否则使用 Sonnet 4.6。
    high_stakes = _is_high_stakes(answer, user_role)
    llm = (
        LLMFactory.get_high_stakes_hallucination_llm()
        if high_stakes
        else LLMFactory.get_hallucination_llm()
    )
    if high_stakes:
        logger.info("Hallucination check: high-stakes path (Opus 4.7)")

    try:
        structured_llm = llm.with_structured_output(HallucinationCheck)
        result: HallucinationCheck = structured_llm.invoke([
            _build_system_message(llm),
            HumanMessage(content=user_prompt),
        ])

        logger.info(f"Hallucination check: grounded={result.grounded}, score={result.score:.2f}")
        from src.services.event_log import emit
        emit("hallucination", grounded=result.grounded, score=result.score,
             retry_count=retry_count, will_retry=not result.grounded)

        is_grounded = result.grounded
        return {
            "hallucination_status": "grounded" if is_grounded else "hallucinated",
            "hallucination_score": result.score,
            "generation_retry_count": retry_count if is_grounded else retry_count + 1,
        }
    except Exception as e:
        logger.error(f"Hallucination check failed, assuming grounded: {e}")
        return {
            "hallucination_status": "grounded",
            "hallucination_score": 0.5,
            "generation_retry_count": retry_count,
        }
