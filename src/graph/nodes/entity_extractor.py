"""实体抽取节点：检索前识别目标公司和财年。

FinanceBench 的多家公司 10-K 使用相似术语，dense + BM25 检索可能召回错误公司的
chunks。因此先抽取实体，并将公司条件作为 Qdrant payload filter 与 RBAC 一起传入，
避免跨公司结果混入。

采用两阶段策略控制延迟和成本：先用字典/正则进行确定性匹配；只有遇到歧义
（如代词追问或提及多家公司）时，才调用 Groq LLM fallback。
节点向 state 写入 target_company（小写 slug 或 None）和
target_fiscal_year（整数或 None）。
"""

import logging
import re

from langchain_core.messages import AIMessage, HumanMessage

from src.config.prompts import ENTITY_EXTRACTOR_PROMPT
from src.models.schemas import EntityExtraction
from src.models.state import RAGState
from src.services.company_registry import all_company_slugs, build_company_alias_map, canonical_company_slug
from src.services.llm_factory import LLMFactory

logger = logging.getLogger(__name__)

# 运行时加载的别名映射，兼容基础语料和 FinanceBench。
COMPANY_ALIASES = build_company_alias_map()

# 年份格式。FULL 表示 4 位年份 20XX（使用 lookaround，使 "FY2022" 也能匹配；
# \b 在字母和数字之间不会形成边界）。SHORT 表示带 FY 前缀的两位年份（"FY22" / "FY 22"）。
YEAR_PATTERN_FULL = re.compile(r"(?<!\d)(20\d{2})(?!\d)")
YEAR_PATTERN_SHORT = re.compile(r"\bFY\s?(\d{2})\b", re.IGNORECASE)


def _dictionary_match(query: str) -> tuple[str | None, bool]:
    """返回 (slug_or_None, is_ambiguous)。

    - (slug, False)：只匹配到一家公司。
    - (None, False)：未提及公司，通常不需要公司过滤。
    - (None, True)：提及多家公司或包含指代线索，交由 LLM fallback 判断。
    """
    q = query.lower()
    matches: set[str] = set()
    for slug, aliases in build_company_alias_map().items():
        for alias in aliases:
            # 按单词边界匹配，避免把 "appleseed" 错当成 "apple"。
            if re.search(rf"\b{re.escape(alias)}\b", q):
                matches.add(slug)
                break

    if len(matches) == 1:
        return matches.pop(), False
    if len(matches) > 1:
        # 比较类问题（如 "compare Apple and MSFT"）。LLM 仍可能返回 None，
        # 这里交由它确认，而不是直接自行判定。
        return None, True

    # 没有明确匹配结果。代词或指代（"their"、"that company"、"what about…"）
    # 表明问题可能依赖对话上下文，因此 fallback 到 LLM。
    pronoun_hints = ("their ", "that company", "what about", "how about", "its ")
    if any(hint in q for hint in pronoun_hints):
        return None, True

    return None, False


def _extract_year(query: str) -> int | None:
    """从问题中提取目标财年。

    如果问题涉及多个年份（如 FY2021 和 FY2022），取最新年份作为来源 10-K 的财年；
    该年报正文通常也包含用于比较的其他年份数据。
    """
    full = [int(y) for y in YEAR_PATTERN_FULL.findall(query)]
    short = [2000 + int(y) for y in YEAR_PATTERN_SHORT.findall(query)]
    years = full + short
    return max(years) if years else None


def _format_history(messages: list) -> str:
    """精简历史对话，供 LLM fallback prompt 使用。"""
    prior = messages[:-1] if messages else []
    if not prior:
        return "(no prior conversation)"
    lines = []
    for msg in prior[-4:]:  # last 2 turns (human+ai pair x 2)
        if isinstance(msg, HumanMessage):
            lines.append(f"User: {msg.content[:150]}")
        elif isinstance(msg, AIMessage):
            lines.append(f"Assistant: {msg.content[:250]}")
    return "\n".join(lines) if lines else "(no prior conversation)"


def _llm_fallback(query: str, messages: list) -> EntityExtraction:
    """调用 Groq（路由级 LLM），用结构化输出处理有歧义的情况。"""
    try:
        llm = LLMFactory.get_router_llm()
        structured = llm.with_structured_output(EntityExtraction)
        prompt = ENTITY_EXTRACTOR_PROMPT.format(
            history=_format_history(messages),
            query=query,
        )
        result: EntityExtraction = structured.invoke([HumanMessage(content=prompt)])
        if result.company:
            result.company = canonical_company_slug(result.company)
        return result
    except Exception as e:
        logger.warning(f"Entity LLM fallback failed, returning empty extraction: {e}")
        return EntityExtraction(company=None, fiscal_year=None)


def entity_extractor_node(state: RAGState) -> dict:
    """结合当前问题和历史对话识别 target_company 与 target_fiscal_year。

    此节点位于 guardrails 和 router 之间；使用已脱敏且完成上下文补全的问题，
    因此代词通常已经解析。
    """
    query = state.get("sanitized_query") or ""
    messages = state.get("messages", [])

    if not query:
        return {"target_company": None, "target_fiscal_year": None}

    # 第一层：词典匹配（不产生 LLM 调用成本）。
    slug, ambiguous = _dictionary_match(query)
    year = _extract_year(query)

    # 第二层：仅当词典结果有歧义（多家公司、代词等）时才 fallback 到 LLM。
    # 如果明确匹配到单家公司，则完全跳过 LLM。
    if ambiguous:
        parsed = _llm_fallback(query, messages)
        slug = parsed.company
        # 若正则已提取到年份，优先采用这个确定性结果；否则采用 LLM 的
        year = year if year is not None else parsed.fiscal_year
        logger.info(f"Entity LLM fallback: company={slug}, year={year}")
    elif slug:
        logger.info(f"Entity dictionary match: company={slug}, year={year}")
    else:
        # 没有公司名称，也没有代词，属于通用问题。跳过公司过滤（检索将搜索所有公司，
        # 这正是预期行为）。
        logger.info(f"No target entity extracted for query: {query[:60]}...")

    if slug and slug not in all_company_slugs():
        # 只要 slug 已规范化，就允许未知格式（兼容未来语料）；但要拦截结构化解析失败时
        # 意外返回的大段文本。
        normalized = canonical_company_slug(slug)
        slug = normalized

    from src.services.event_log import emit
    emit("entity_extractor", target_company=slug, target_fiscal_year=year, ambiguous=ambiguous)

    return {
        "target_company": slug,
        "target_fiscal_year": year,
    }
