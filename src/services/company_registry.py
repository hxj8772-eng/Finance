"""Canonical company registry and alias utilities.

Supports both the original 3-company corpus and FinanceBench-scale corpora.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

DEFAULT_ALIASES: dict[str, set[str]] = {
    "apple": {"apple", "apple inc", "aapl"},
    "microsoft": {"microsoft", "microsoft corp", "microsoft corporation", "msft"},
    "tesla": {"tesla", "tesla inc", "tesla motors", "tsla"},
    "amazon": {"amazon", "amazon.com", "amzn"},
    "google": {"google", "alphabet", "goog", "googl"},
    "meta": {"meta", "meta platforms", "facebook", "fb"},
}

# FinanceBench 语料中的公司常以股票代码或常见缩写出现在 query 中（"AMEX"、"JPM"、"JnJ"）。
# 基础 FB 元数据加载器没有记录这些别名，只包含公司全名。缺少别名时，entity extractor 的词典层会
# 对该 query 返回 None，且因为没有“ambiguous”信号，不会触发 LLM fallback，导致检索到其他公司的片段。
# Sprint 7.6 Day 1 复盘将 AMEX/JPM 案例中的这种情况归类为模式 1（跨实体污染）。
FINANCEBENCH_TICKER_ALIASES: dict[str, set[str]] = {
    "3m": {"mmm"},
    "activision_blizzard": {"atvi"},
    "amazon": {"amzn"},
    "american_express": {"amex"},
    "american_water_works": {"awk"},
    "boeing": {"ba"},
    "best_buy": {"bby"},
    "block": {"sq"},  # Square renamed to Block
    "coca_cola": {"ko"},
    "costco": {"cost"},
    "cvs_health": {"cvs"},
    "fedex": {"fdx"},
    "intel": {"intc"},
    "johnson_johnson": {"jnj", "j&j", "j and j"},
    "jpmorgan": {"jpm", "jpmorgan chase"},
    "kraft_heinz": {"khc"},
    "lockheed_martin": {"lmt"},
    "mcdonalds": {"mcd"},
    "mgm_resorts": {"mgm"},
    "netflix": {"nflx"},
    "nike": {"nke"},
    "oracle": {"orcl"},
    "paypal": {"pypl"},
    "pepsico": {"pep"},
    "pfizer": {"pfe"},
    "salesforce": {"crm"},
    "ulta_beauty": {"ulta"},
    "verizon": {"vz"},
    "walmart": {"wmt"},
}


def _normalize(value: str) -> str:
    text = (value or "").strip().lower()
    text = re.sub(r"[^\w\s&.-]", " ", text)
    text = text.replace(".", " ")
    return re.sub(r"\s+", " ", text).strip()


def canonical_company_slug(company_name: str | None) -> str | None:
    """Canonicalize company names to lowercase slug."""
    if not company_name:
        return None
    normalized = _normalize(company_name)
    if not normalized:
        return None

    # 优先精确匹配别名。
    for slug, aliases in build_company_alias_map().items():
        if normalized in aliases:
            return slug

    # 保守 fallback：仅处理较短且明确类似公司名称的字符串。
    if len(normalized) <= 64 and " " in normalized:
        slug = re.sub(r"[^a-z0-9]+", "_", normalized).strip("_")
        return slug or None
    return None


@lru_cache(maxsize=1)
def build_company_alias_map() -> dict[str, set[str]]:
    """Load alias map from defaults + FinanceBench tickers + FB metadata if available."""
    aliases = {slug: set(vals) for slug, vals in DEFAULT_ALIASES.items()}

    # 合并 FinanceBench 的股票代码和常见缩写映射。
    for slug, ticker_set in FINANCEBENCH_TICKER_ALIASES.items():
        aliases.setdefault(slug, set()).update(ticker_set)

    fb_path = Path("data/raw/financebench/financebench_document_information.jsonl")
    if fb_path.exists():
        for line in fb_path.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            company = rec.get("company")
            if not company:
                continue
            slug = re.sub(r"[^a-z0-9]+", "_", _normalize(company)).strip("_")
            if not slug:
                continue
            aliases.setdefault(slug, set()).add(_normalize(company))
            # 加入常见短别名（doc_name 中类似股票代码的 token）。
            doc_name = _normalize(str(rec.get("doc_name", "")))
            parts = [p for p in re.split(r"[_\s-]+", doc_name) if p]
            if parts:
                aliases[slug].add(parts[0])

    return aliases


def all_company_slugs() -> list[str]:
    return sorted(build_company_alias_map().keys())

