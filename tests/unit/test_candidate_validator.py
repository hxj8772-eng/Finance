from src.services.candidate_validator import validate_candidates


def test_validator_filters_entity_year_and_relaxes_min_keep():
    candidates = [
        {"content": "A", "metadata": {"company": "apple", "fiscal_year": 2023}},
        {"content": "B", "metadata": {"company": "microsoft", "fiscal_year": 2023}},
        {"content": "C", "metadata": {"company": "apple", "fiscal_year": 2022}},
    ]
    kept, diag = validate_candidates(
        query="apple 2023 revenue",
        candidates=candidates,
        target_company="apple",
        target_fiscal_year=2023,
        min_keep=2,
    )
# 严格过滤后仅保留 1 条匹配，随后通过 min_keep 放宽条件保留前 2 条。
    assert len(kept) == 2
    assert any(d.get("relaxed") for d in diag)

