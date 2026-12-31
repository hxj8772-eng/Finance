"""Generator 节点：根据相关 chunks 生成最终回复。

默认使用 LLMFactory 配置的 Claude Sonnet 4.6，并以 OpenAI 作为 fallback。
对支持的 Anthropic 请求标记 ephemeral prompt caching，以复用系统提示词；
若模型返回缓存命中/未命中信息，则记录统计数据供运行追踪分析。
"""

import logging

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage

from src.config.prompts import (
    GENERATOR_SYSTEM_PROMPT,
    GENERATOR_USER_TEMPLATE,
)
from src.models.state import RAGState
from src.services.llm_factory import LLMFactory

logger = logging.getLogger(__name__)


def _format_prior_qa(messages: list, max_turns: int = 2) -> str:
    """将最近几轮 human/ai 对话整理为纯文本，帮助 generator 理解“和刚才比较”
    或“改成 2022 年”等指代；不包含当前待回答的 HumanMessage。
    """
    if not messages:
        return ""
    pairs: list[tuple[str, str]] = []
    last_human: str | None = None
    for msg in messages[:-1]:  # skip the current-turn HumanMessage
        cls_name = type(msg).__name__
        content = (getattr(msg, "content", "") or "").strip()
        if cls_name == "HumanMessage":
            last_human = content
        elif cls_name == "AIMessage" and last_human is not None:
            pairs.append((last_human, content[:600]))
            last_human = None
    if not pairs:
        return ""
    recent = pairs[-max_turns:]
    lines = []
    for q, a in recent:
        lines.append(f"User asked earlier: {q}")
        lines.append(f"You answered: {a}")
        lines.append("")
    return "\n".join(lines).strip()


def _format_context(chunks: list[dict]) -> str:
    """将相关 chunks 整理为带来源标注的上下文文本。"""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk.get("metadata", {})
        source = meta.get("source_file", "Unknown")
        page = meta.get("page_number", "?")
        section = meta.get("section_header", "")
        header = f"[Source {i}: {source}, Page {page}]"
        if section:
            header += f" Section: {section}"
        # 如果有 raw_content，则使用去掉上下文前缀后的原文；否则使用 content。
        chunk_text = chunk.get("raw_content") or chunk.get("content", "")
        parts.append(f"{header}\n{chunk_text}")
    return "\n\n---\n\n".join(parts)


def _build_system_message(llm) -> SystemMessage:
    """构造 SystemMessage；模型支持时附加 Anthropic cache_control。

    ChatAnthropic 使用 `cache_control=ephemeral` 标记可复用的系统提示词；
    OpenAI 等模型仍使用普通字符串，不启用该缓存。Anthropic 对 Sonnet/Opus
    的可缓存块要求约 1024 token，而当前 GENERATOR_SYSTEM_PROMPT 约 215 token，
    单独运行时通常达不到门槛，因此不会实际创建缓存；当一次请求内多次复用
    更长的 Agent prompt 时，该标记才可能生效。
    """
    if isinstance(llm, ChatAnthropic):
        return SystemMessage(content=[
            {
                "type": "text",
                "text": GENERATOR_SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }
        ])
    return SystemMessage(content=GENERATOR_SYSTEM_PROMPT)


def _log_cache_stats(response) -> None:
    """Anthropic 返回缓存用量信息时，记录简洁的命中/未命中日志。"""
    meta = getattr(response, "response_metadata", {}) or {}
    usage = meta.get("usage", {})
    if not usage:
        return
    cache_read = usage.get("cache_read_input_tokens", 0) or 0
    cache_create = usage.get("cache_creation_input_tokens", 0) or 0
    input_tokens = usage.get("input_tokens", 0) or 0
    if cache_read or cache_create:
        total_input = cache_read + cache_create + input_tokens
        hit_pct = (cache_read / total_input * 100) if total_input else 0
        logger.info(
            f"Generator cache: read={cache_read}, created={cache_create}, "
            f"uncached={input_tokens} (hit {hit_pct:.0f}%)"
        )


async def generator_node(state: RAGState) -> dict:
    """根据相关 chunks 生成答案，默认使用 Claude Sonnet 4.6，并尝试启用 prompt caching。

    若 research agent 已生成 agent_synthesis，会将结构化发现放在原始 chunks 前，
    让生成器同时参考归纳结果和可供 hallucination checker 核验的原始证据。
    使用异步 astream，使 `/v1/chat/stream` 能通过 LangGraph 的 astream_events
    推送 token；流式结果会逐块累加。
    """
    query = state.get("sanitized_query", "")
    chunks = state.get("relevant_chunks", [])
    agent_synthesis = state.get("agent_synthesis")

    # 空片段场景由 no_info_node（terminal_nodes.py）处理；它会识别由 RBAC 导致的空结果，
    # 并返回说明性拒答。只有 relevant_chunks >= GRADING_MIN_RELEVANT_CHUNKS 时才会到达生成器。

    raw_context = _format_context(chunks)
    if agent_synthesis:
        context = (
            f"## Research-agent synthesis (structured findings):\n\n"
            f"{agent_synthesis}\n\n"
            f"---\n\n"
            f"## Raw retrieved chunks (for verification):\n\n"
            f"{raw_context}"
        )
    else:
        context = raw_context

    # Phase 3.8 对话记忆：如果当前 thread 有历史轮次，就在上下文前加入最近的人机问答，
    # 帮助生成器理解当前问题中的指代（如 "compare to that"、"in 2022 instead"）。
    # 首轮对话没有历史内容可补充，因此跳过。
    prior_qa = _format_prior_qa(state.get("messages") or [], max_turns=2)
    if prior_qa:
        context = (
            f"## Recent conversation (for context):\n\n{prior_qa}\n\n"
            f"---\n\n{context}"
        )
    user_prompt = GENERATOR_USER_TEMPLATE.format(context=context, query=query)

    try:
        llm = LLMFactory.get_generator_llm()
        messages = [
            _build_system_message(llm),
            HumanMessage(content=user_prompt),
        ]
        result = None
        async for chunk in llm.astream(messages):
            result = chunk if result is None else result + chunk
        if result is None:
            logger.warning("Generator astream produced no chunks")
            return {"generated_answer": "I couldn't generate a response. Please try again."}
        _log_cache_stats(result)
        logger.info(f"Generated answer: {len(result.content)} chars")
        from src.services.event_log import emit
        from src.config.settings import settings as _settings
        emit("generator", answer_chars=len(result.content),
             n_context_chunks=len(chunks) if chunks else 0,
             model=_settings.GENERATOR_MODEL)
        return {
            "generated_answer": result.content,
        }
    except Exception as e:
        logger.error(f"Generation failed: {e}")
        return {"generated_answer": "I encountered an error generating a response. Please try again."}
