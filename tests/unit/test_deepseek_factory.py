"""DeepSeek 单模型模式与项目原有模型选择的回归测试。"""

import pytest

from src.services import llm_factory


@pytest.mark.parametrize(
    "method_name",
    [
        "get_router_llm",
        "get_grader_llm",
        "get_generator_llm",
        "get_hallucination_llm",
        "get_high_stakes_hallucination_llm",
        "get_research_decompose_llm",
        "get_research_sufficiency_llm",
        "get_research_synthesize_llm",
    ],
)
def test_deepseek_mode_routes_each_main_graph_task(monkeypatch, method_name):
    settings = llm_factory.settings
    monkeypatch.setattr(settings, "FORCE_DEEPSEEK_ONLY", True)
    monkeypatch.setattr(settings, "USE_LLAMA_GRADER", True)
    monkeypatch.setattr(settings, "DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setattr(settings, "DEEPSEEK_MODEL", "deepseek-flash")
    monkeypatch.setattr(settings, "DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    monkeypatch.setattr(llm_factory, "get_cost_handler", lambda: None)
    monkeypatch.setattr(llm_factory, "_DeepSeekChatOpenAI", lambda **kwargs: kwargs)

    result = getattr(llm_factory.LLMFactory, method_name)()

    assert result["model"] == "deepseek-flash"
    assert result["base_url"] == "https://api.deepseek.com"
    assert result["extra_body"] == {"thinking": {"type": "disabled"}}
    assert "seed" not in result


def test_deepseek_missing_key_is_explicit(monkeypatch):
    monkeypatch.setattr(llm_factory.settings, "FORCE_DEEPSEEK_ONLY", True)
    monkeypatch.setattr(llm_factory.settings, "DEEPSEEK_API_KEY", "")
    with pytest.raises(ValueError, match="DEEPSEEK_API_KEY"):
        llm_factory.LLMFactory.get_router_llm()


def test_deepseek_mode_covers_optional_task_dispatch(monkeypatch):
    monkeypatch.setattr(llm_factory.settings, "FORCE_DEEPSEEK_ONLY", True)
    monkeypatch.setattr(llm_factory.settings, "DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setattr(llm_factory, "get_cost_handler", lambda: None)
    monkeypatch.setattr(llm_factory, "_DeepSeekChatOpenAI", lambda **kwargs: kwargs)
    result = llm_factory._llm_for_task("gpt-4o-mini")
    assert result["model"] == llm_factory.settings.DEEPSEEK_MODEL


def test_deepseek_structured_output_uses_function_calling(monkeypatch):
    captured = {}

    def fake_structured_output(self, schema=None, **kwargs):
        captured.update(schema=schema, **kwargs)
        return "structured"

    monkeypatch.setattr(llm_factory.ChatOpenAI, "with_structured_output", fake_structured_output)
    model = object.__new__(llm_factory._DeepSeekChatOpenAI)
    assert model.with_structured_output(schema={"title": "Example"}) == "structured"
    assert captured["method"] == "function_calling"


def test_existing_openai_mode_is_preserved(monkeypatch):
    settings = llm_factory.settings
    monkeypatch.setattr(settings, "FORCE_DEEPSEEK_ONLY", False)
    monkeypatch.setattr(settings, "FORCE_OPENAI_ONLY", True)
    monkeypatch.setattr(settings, "USE_LLAMA_GRADER", False)
    monkeypatch.setattr(settings, "LITELLM_URL", "")
    monkeypatch.setattr(settings, "OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setattr(llm_factory, "get_cost_handler", lambda: None)
    monkeypatch.setattr(llm_factory, "ChatOpenAI", lambda **kwargs: kwargs)

    result = llm_factory.LLMFactory.get_router_llm()

    assert result["model"] == settings.OPENAI_FALLBACK_MODEL
    assert result["seed"] == 42
