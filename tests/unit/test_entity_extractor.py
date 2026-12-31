"""Unit tests for src/graph/nodes/entity_extractor.py.

Covers the deterministic dictionary-match tier and year extraction. The LLM
fallback tier is not tested here (integration-level — requires a live LLM).
"""

from src.graph.nodes.entity_extractor import (
    _dictionary_match,
    _extract_year,
    entity_extractor_node,
)


# ---------------------------------------------------------------------------
# 字典匹配——单实体查询（快速路径，不调用 LLM）
# ---------------------------------------------------------------------------

def test_dict_match_apple_by_name():
    slug, ambiguous = _dictionary_match("What was Apple's revenue in 2023?")
    assert slug == "apple"
    assert ambiguous is False


def test_dict_match_microsoft_by_ticker():
    slug, ambiguous = _dictionary_match("How much did MSFT spend on R&D?")
    assert slug == "microsoft"
    assert ambiguous is False


def test_dict_match_tesla_by_ticker():
    slug, ambiguous = _dictionary_match("TSLA operating margin?")
    assert slug == "tesla"
    assert ambiguous is False


def test_dict_match_case_insensitive():
    assert _dictionary_match("APPLE revenue")[0] == "apple"
    assert _dictionary_match("aapl income")[0] == "apple"


def test_dict_match_word_boundary_prevents_substring_match():
    """'apple' in 'appleseed' should NOT match — word boundary enforced."""
    slug, _ = _dictionary_match("appleseed corporation quarterly results")
    assert slug is None


# ---------------------------------------------------------------------------
# 字典匹配——存在歧义的情况（触发 LLM fallback）
# ---------------------------------------------------------------------------

def test_dict_match_multiple_companies_is_ambiguous():
    slug, ambiguous = _dictionary_match("Compare Apple and Microsoft revenue")
    assert slug is None
    assert ambiguous is True


def test_dict_match_three_companies_is_ambiguous():
    slug, ambiguous = _dictionary_match("Which of Apple, MSFT, or TSLA grew fastest?")
    assert slug is None
    assert ambiguous is True


def test_dict_match_pronoun_triggers_fallback():
    slug, ambiguous = _dictionary_match("What about their R&D spend?")
    assert slug is None
    assert ambiguous is True


def test_dict_match_what_about_with_explicit_company_is_not_ambiguous():
    """When the query explicitly names ONE company, we resolve it even if
    'what about' is present — the explicit entity wins over the follow-up hint.

    (Upstream guardrails contextualization already rewrote any pronoun to the
    explicit name before this node runs, so pronoun-only follow-ups don't
    reach us.)
    """
    slug, ambiguous = _dictionary_match("What about Microsoft?")
    assert slug == "microsoft"
    assert ambiguous is False


# ---------------------------------------------------------------------------
# 字典匹配——未提及公司（有效的通用查询，不添加过滤条件）
# ---------------------------------------------------------------------------

def test_dict_match_generic_query_returns_none_non_ambiguous():
    """A query with no companies and no pronoun hints → no filter needed."""
    slug, ambiguous = _dictionary_match("What is the maximum daily travel expense?")
    assert slug is None
    assert ambiguous is False


# ---------------------------------------------------------------------------
# 年份提取
# ---------------------------------------------------------------------------

def test_extract_year_finds_2023():
    assert _extract_year("Apple revenue in fiscal year 2023") == 2023


def test_extract_year_finds_2024():
    assert _extract_year("Microsoft's 2024 earnings") == 2024


def test_extract_year_returns_none_when_absent():
    assert _extract_year("What was Apple's revenue?") is None


def test_extract_year_ignores_out_of_range_years():
    """Years outside 2020-2099 should not match (no 19XX or 1XXX)."""
    assert _extract_year("Founded in 1976, Apple...") is None


def test_extract_year_picks_latest():
# 多年份查询以最新年份为目标，即来源 10-K 的财年；该文档内部会讨论所有对比年份
#（参见 _extract_year 的 docstring）。
    assert _extract_year("Compare 2022 to 2023 revenue") == 2023


# ---------------------------------------------------------------------------
# 节点集成测试（确定性路径，不调用 LLM）
# ---------------------------------------------------------------------------

def test_node_extracts_apple_and_year_without_llm():
    state = {
        "sanitized_query": "What was Apple's total revenue in 2023?",
        "messages": [],
    }
    result = entity_extractor_node(state)
    assert result == {"target_company": "apple", "target_fiscal_year": 2023}


def test_node_returns_none_for_generic_query():
    state = {
        "sanitized_query": "What is the travel expense policy?",
        "messages": [],
    }
    result = entity_extractor_node(state)
    assert result == {"target_company": None, "target_fiscal_year": None}


def test_node_empty_query_short_circuits():
    state = {"sanitized_query": "", "messages": []}
    result = entity_extractor_node(state)
    assert result == {"target_company": None, "target_fiscal_year": None}


def test_node_missing_sanitized_query_key_defaults_to_none():
    result = entity_extractor_node({})
    assert result == {"target_company": None, "target_fiscal_year": None}
