"""LLM 工厂：按任务选择模型提供方，并配置 fallback 链路。

Per-task provider strategy (Sprint 7.9 Day 3 — heterogeneous model tiering):

| Task                    | Primary                  | Fallback       | Tier rationale |
|-------------------------|--------------------------|----------------|----------------|
| Router                  | Groq Llama 3.3 70B       | OpenAI 4o-mini | Latency-critical classification |
| Grader                  | Groq Llama 3.3 70B       | OpenAI 4o-mini | High-volume binary classification (8 calls/query) |
| Entity extractor LLM    | Groq Llama 3.3 70B       | OpenAI 4o-mini | Ambiguous-query fallback only |
| Query contextualizer    | (uses router LLM)        | —              | Same budget / latency profile |
| **Generator**           | **Claude Sonnet 4.6**    | OpenAI 4o-mini | User-facing quality; prompt-caching-friendly |
| **Hallucination checker**       | **Claude Haiku 4.5**     | OpenAI 4o-mini | Sprint 7.9 downgrade — verification fits Haiku's range; -$1.35/eval |
| **High-stakes hallucination (HITL)** | **Claude Sonnet 4.6** | Sonnet 4.6 | Sprint 7.9 — dropped Opus 4.7 per Vectara: Sonnet has *lower* hallucination than Opus on verification |
| **Research-agent: decompose**   | **gpt-4o-mini**          | OpenAI 4o-mini | Sprint 7.9 downgrade — 3-field structured classifier; -$0.55/eval |
| **Research-agent: sufficiency** | **gpt-4o-mini**          | OpenAI 4o-mini | Sprint 7.9 downgrade — 4-field judge; -$0.55/eval |
| **Research-agent: synthesize**  | **Claude Sonnet 4.6**    | OpenAI 4o-mini | Sprint 7.9 KEPT — Haiku 4.5 caused -1pp regression below dev-set noise floor |

Sprint 7.9 Day 2.5 finding (worth carrying forward): the n=30 dev-set has a
noise floor of roughly ±3 net pass-count delta even on identical settings. Day 3
shipped the 3 downgrades that matched the noise floor (drop-in safe) and dropped
the 1 that fell -1 below it. Net per-eval cost projection: $9.89 → ~$7.14 (~28%
reduction). Going forward, dev-set deltas in [-3, +1] should be treated as
within noise; only ≤ -4 with new regression patterns or ≥ +2 are decisive.

The `FORCE_OPENAI_ONLY=true` env override bypasses Groq and Anthropic, routing
every call through OpenAI. Used during eval runs to control Anthropic spend and
avoid Groq free-tier rate limits.
"""

import logging
import os

from langchain_anthropic import ChatAnthropic
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

from src.config.settings import settings
from src.services.cost_tracker import get_cost_handler
from src.services.request_context import current_user_id

logger = logging.getLogger(__name__)


def _attribution_kwargs() -> dict:
    """构造传递给 LiteLLM/Langfuse 的用户归属参数。

    有登录用户且启用 LiteLLM 代理时，将 user_id 作为请求的 user 字段传递；
    脚本、后台任务或直连模型时返回空字典，避免不支持该参数的 API 报错。
    """
    uid = current_user_id.get()
    if not uid or not settings.LITELLM_URL:
        return {}
    return {"model_kwargs": {"user": uid}}


# Sprint 8e 修复 A：为兼容 OpenAI API 的模型固定 seed，以提高输出确定性。
# 根据 OpenAI cookbook（`reproducible_outputs_with_the_seed_parameter`），
# gpt-4o-mini 在 temperature=0 时“基本确定”，但并非逐位稳定；
# 同时固定 `temperature=0`、`seed`，并匹配 `system_fingerprint`，可在底层服务栈未变化时
# 让多次调用的输出可复现。实测（Sprint 8e Test 2）发现 grader 的 VERDICT 连续 10 次都稳定，
# 但判定理由的 PROSE 有 3 种不同写法。固定 seed 也能稳定文本，从而减少 Agent graph 路径的噪声：
# decompose 文本变化可能影响边界情况，进而改变检索结果。
#
# Anthropic 模型的 Messages API 不接受 `seed` 参数，因此该设置只适用于路由到 OpenAI 的调用，
# 以及通过 LiteLLM OpenAI 兼容 endpoint 代理的 Groq 调用。
_OPENAI_SEED = 42


class _DeepSeekChatOpenAI(ChatOpenAI):
    """为 DeepSeek Chat Completions 使用支持的函数调用式结构化输出。"""

    def with_structured_output(self, schema=None, **kwargs):
        kwargs.setdefault("method", "function_calling")
        return super().with_structured_output(schema, **kwargs)


def _openai(model: str, temperature: float = 0.0, max_tokens: int | None = None) -> ChatOpenAI:
    """创建 OpenAI 聊天模型。

    设置 LITELLM_URL 时通过 LiteLLM 的 /v1 代理访问；否则直连 OpenAI。代理模式下
    api_key 使用占位值，真正的凭证由代理容器提供。
    """
    if settings.FORCE_DEEPSEEK_ONLY:
        if not settings.DEEPSEEK_API_KEY:
            raise ValueError("FORCE_DEEPSEEK_ONLY requires DEEPSEEK_API_KEY")
        deepseek_kwargs = {
            "model": settings.DEEPSEEK_MODEL,
            "temperature": temperature,
            "base_url": settings.DEEPSEEK_BASE_URL,
            "api_key": settings.DEEPSEEK_API_KEY,
            # 默认思考模式不支持强制指定 function tool；结构化输出需要关闭它。
            "extra_body": {"thinking": {"type": "disabled"}},
            "callbacks": [get_cost_handler()],
        }
        if max_tokens:
            deepseek_kwargs["max_tokens"] = max_tokens
        return _DeepSeekChatOpenAI(**deepseek_kwargs)

    kwargs = {
        "model": model,
        "temperature": temperature,
        "seed": _OPENAI_SEED,
        "callbacks": [get_cost_handler()],
    }
    if settings.LITELLM_URL:
        kwargs["base_url"] = f"{settings.LITELLM_URL.rstrip('/')}/v1"
        kwargs["api_key"] = "sk-litellm-proxy"
    else:
        kwargs["api_key"] = settings.OPENAI_API_KEY
    if max_tokens:
        kwargs["max_tokens"] = max_tokens
    kwargs.update(_attribution_kwargs())
    return ChatOpenAI(**kwargs)


# 已弃用 `temperature` 参数的模型：传入该参数会触发 400 Bad Request。
# Sprint 7.9 Day 1 通过更换 API key 的 smoke test 确认。
# 为保证后续兼容性，若 Anthropic 对更多模型弃用 `temperature`，可扩展此集合；
# factory 会自动省略该参数。
_ANTHROPIC_NO_TEMPERATURE_MODELS: set[str] = {"claude-opus-4-7"}


def _anthropic(model: str, temperature: float = 0.0, max_tokens: int = 1024) -> ChatAnthropic:
    """创建 Anthropic 聊天模型。

    Prompt caching 由 generator、hallucination 等调用方在消息级别配置。若模型已不支持
    temperature，则省略该参数。设置 LITELLM_URL 时走 LiteLLM Anthropic pass-through，
    保留原生 cache_control 格式；真实 API key 由代理容器提供。
    """
    kwargs = {
        "model_name": model,
        "max_tokens": max_tokens,
        "callbacks": [get_cost_handler()],
    }
    if settings.LITELLM_URL:
        kwargs["base_url"] = f"{settings.LITELLM_URL.rstrip('/')}/anthropic"
        kwargs["api_key"] = "sk-litellm-proxy"
    else:
        kwargs["api_key"] = settings.ANTHROPIC_API_KEY
    if model not in _ANTHROPIC_NO_TEMPERATURE_MODELS:
        kwargs["temperature"] = temperature
    kwargs.update(_attribution_kwargs())
    return ChatAnthropic(**kwargs)


def _llm_for_task(model_name: str, temperature: float = 0.0, max_tokens: int = 2048):
    """根据模型名前缀分发到对应 provider。

    用于 research agent 各步骤独立配置 claude-* 或 gpt-* 模型，不必修改调用代码。
    """
    if settings.FORCE_DEEPSEEK_ONLY:
        return _openai(model_name, temperature=temperature, max_tokens=max_tokens)
    if model_name.startswith("claude-"):
        return _anthropic(model_name, temperature=temperature, max_tokens=max_tokens)
    if model_name.startswith("gpt-"):
        return _openai(model_name, temperature=temperature, max_tokens=max_tokens)
    raise ValueError(
        f"Unknown model provider for {model_name!r}. "
        f"Expected prefix 'claude-' or 'gpt-'."
    )


def _groq(model: str, temperature: float = 0.0) -> ChatGroq | ChatOpenAI:
    """创建 Groq 聊天模型。

    设置 LITELLM_URL 时通过 LiteLLM 的 OpenAI 兼容接口调用，并返回 ChatOpenAI；
    直连时返回 ChatGroq。两种对象都提供相同的 invoke 接口。
    """
    if settings.LITELLM_URL:
        return ChatOpenAI(
            model=model,
            temperature=temperature,
            seed=_OPENAI_SEED,
            base_url=f"{settings.LITELLM_URL.rstrip('/')}/v1",
            api_key="sk-litellm-proxy",
            callbacks=[get_cost_handler()],
            **_attribution_kwargs(),
        )
    return ChatGroq(
        model=model,
        temperature=temperature,
        api_key=settings.GROQ_API_KEY,
        callbacks=[get_cost_handler()],
    )


_warned_keys: set[str] = set()


def _warn_once(key: str, msg: str) -> None:
    """每个进程中同一条警告只记录一次，避免每个请求重复刷日志。"""
    if key not in _warned_keys:
        _warned_keys.add(key)
        logger.warning(msg)


class LLMFactory:
    """创建 LLM 实例，并按任务配置模型提供方和 fallback。

    设置 FORCE_OPENAI_ONLY=true 时，所有任务统一使用 OpenAI 模型，主要用于评测。
    """

    @staticmethod
    def get_router_llm():
        """获取路由分类使用的轻量模型：优先 Groq，必要时回退到 OpenAI。

        FORCE_OPENAI_ONLY=true 或 USE_GROQ_FAST_PATH=false 时跳过 Groq。长时间评测时，
        可关闭 Groq 快速路径，把高频 router/grader 调用转到 OpenAI，同时保留生成和
        幻觉检查所用的 Claude，避免触及 Groq 免费额度。
        """
        if settings.FORCE_DEEPSEEK_ONLY or settings.FORCE_OPENAI_ONLY or not settings.USE_GROQ_FAST_PATH:
            return _openai(settings.OPENAI_FALLBACK_MODEL, 0.0)
        if settings.GROQ_API_KEY:
            return _groq(settings.ROUTER_MODEL, 0.0)
        _warn_once("router_no_groq", "Groq API key not set for router, falling back to OpenAI")
        return _openai(settings.OPENAI_FALLBACK_MODEL, 0.0)

    @staticmethod
    def get_grader_llm():
        """获取 grader 使用的二分类模型；通常每个候选 chunk 调用一次，优先考虑吞吐量。"""
        if settings.USE_LLAMA_GRADER and not settings.FORCE_DEEPSEEK_ONLY:
            # Sprint 7.17 后续改动 #3：通过兼容 OpenAI API 的 endpoint 调用 Llama-3.3-70B-Instruct。
            # 由 LLAMA_GRADER_PROVIDER 设置选择服务商；默认使用 OpenRouter
            #（付费，约 $0.04/百万 token，不受免费套餐突发速率限制影响）。
            provider = settings.LLAMA_GRADER_PROVIDER.lower()
            if provider == "openrouter":
                key = settings.OPENROUTER_API_KEY or os.environ.get("OPENROUTER_API_KEY")
                if not key:
                    raise RuntimeError(
                        "USE_LLAMA_GRADER=true + LLAMA_GRADER_PROVIDER=openrouter "
                        "requires OPENROUTER_API_KEY in env"
                    )
                _warn_once(
                    "grader_openrouter_llama",
                    f"Grader: OpenRouter {settings.LLAMA_GRADER_MODEL_OPENROUTER} "
                    f"(Sprint 7.17 follow-up #3 — full-eval test of +16pp gold-recall lift)",
                )
                return ChatOpenAI(
                    model=settings.LLAMA_GRADER_MODEL_OPENROUTER,
                    temperature=0.0,
                    # Smoke v8 发现，OpenRouter 默认自动路由会将部分请求发送给某些服务商（如 Venice），
                    # 它们可能生成过长的流式输出（超过 max_tokens），或者返回 langchain 无法按
                    # GradeResult schema 解析的内容。`require_parameters: true` 会将路由限制在
                    # 确实支持结构化输出 schema 的服务商中；`order` 列表优先选择 Fireworks
                    #（独立 benchmark 已验证可靠），其次是 Together 和 DeepInfra。
                    max_tokens=1024,
                    base_url="https://openrouter.ai/api/v1",
                    api_key=key,
                    max_retries=3,
                    extra_body={
                        "provider": {
                            "order": ["fireworks", "together", "deepinfra"],
                            "allow_fallbacks": False,
                        }
                    },
                    callbacks=[get_cost_handler()],
                    **_attribution_kwargs(),
                )
            if provider == "fireworks":
                key = settings.FIREWORKS_API_KEY or os.environ.get("FIREWORKS_API_KEY")
                if not key:
                    raise RuntimeError(
                        "USE_LLAMA_GRADER=true + LLAMA_GRADER_PROVIDER=fireworks "
                        "requires FIREWORKS_API_KEY in env"
                    )
                _warn_once(
                    "grader_fireworks_llama",
                    f"Grader: Fireworks {settings.LLAMA_GRADER_MODEL_FIREWORKS} "
                    f"(Sprint 7.17 follow-up #3 — full-eval test of +16pp gold-recall lift)",
                )
                return ChatOpenAI(
                    model=settings.LLAMA_GRADER_MODEL_FIREWORKS,
                    temperature=0.0,
                    max_tokens=512,
                    base_url="https://api.fireworks.ai/inference/v1",
                    api_key=key,
                    max_retries=3,
                    callbacks=[get_cost_handler()],
                    **_attribution_kwargs(),
                )
            raise ValueError(
                f"Unknown LLAMA_GRADER_PROVIDER={settings.LLAMA_GRADER_PROVIDER!r} "
                f"(expected 'openrouter' or 'fireworks')"
            )
        if settings.FORCE_DEEPSEEK_ONLY or settings.FORCE_OPENAI_ONLY or not settings.USE_GROQ_FAST_PATH:
            return _openai(settings.OPENAI_FALLBACK_MODEL, 0.0)
        if settings.GROQ_API_KEY:
            return _groq(settings.GRADER_MODEL, 0.0)
        _warn_once("grader_no_groq", "Groq API key not set for grader, falling back to OpenAI")
        return _openai(settings.OPENAI_FALLBACK_MODEL, 0.0)

    @staticmethod
    def get_generator_llm():
        """获取面向用户的回答生成模型：优先 Claude Sonnet 4.6，缺失时回退 OpenAI。

        生成器关注上下文遵循与答案质量；支持时通过 prompt caching 减少重复输入成本。
        Claude 的 max_tokens 设置为 2048，以容纳 research agent 生成的较长结构化内容。
        """
        if settings.FORCE_DEEPSEEK_ONLY or settings.FORCE_OPENAI_ONLY:
            return _openai(settings.OPENAI_FALLBACK_MODEL, 0.1)
        if settings.ANTHROPIC_API_KEY:
            return _anthropic(settings.GENERATOR_MODEL, temperature=0.1, max_tokens=2048)
        logger.warning("Anthropic API key not set for generator, falling back to OpenAI")
        return _openai(settings.OPENAI_FALLBACK_MODEL, 0.1)

    @staticmethod
    def get_hallucination_llm():
        """获取常规答案依据核验模型，优先 Claude Sonnet 4.6。

        Claude 最多生成 2048 token，以容纳复杂答案和较长证据；OpenAI fallback 使用
        较短输出上限。若模型凭证缺失，则按配置回退。
        """
        if settings.FORCE_DEEPSEEK_ONLY or settings.FORCE_OPENAI_ONLY:
            return _openai(settings.OPENAI_FALLBACK_MODEL, 0.0, max_tokens=512)
        if settings.ANTHROPIC_API_KEY:
            return _anthropic(settings.HALLUCINATION_MODEL, temperature=0.0, max_tokens=2048)
        _warn_once(
            "hallucination_no_anthropic",
            "Anthropic API key not set for hallucination checker, falling back to OpenAI",
        )
        return _openai(settings.OPENAI_FALLBACK_MODEL, 0.0, max_tokens=512)

    @staticmethod
    def get_high_stakes_hallucination_llm():
        """获取高风险回答的幻觉检查模型；金额达到用户角色 HITL 阈值时使用。

        模型由 HIGH_STAKES_HALLUCINATION_MODEL 配置；Anthropic key 缺失时回退到
        常规幻觉检查模型。
        """
        if settings.FORCE_DEEPSEEK_ONLY or settings.FORCE_OPENAI_ONLY:
            return _openai(settings.OPENAI_FALLBACK_MODEL, 0.0, max_tokens=512)
        if settings.ANTHROPIC_API_KEY:
            return _anthropic(settings.HIGH_STAKES_HALLUCINATION_MODEL, temperature=0.0, max_tokens=2048)
        _warn_once(
            "high_stakes_no_anthropic",
            "Anthropic API key not set for high-stakes check, falling back to OpenAI",
        )
        return LLMFactory.get_hallucination_llm()

    @staticmethod
    def get_research_decompose_llm():
        """获取 Research Agent 的问题拆解模型，输出限定条件、必需数值和子问题。
        """
        if settings.FORCE_DEEPSEEK_ONLY or settings.FORCE_OPENAI_ONLY:
            return _openai(settings.OPENAI_FALLBACK_MODEL, 0.0, max_tokens=2048)
        if not settings.ANTHROPIC_API_KEY and settings.RESEARCH_AGENT_DECOMPOSE_MODEL.startswith("claude-"):
            _warn_once("decompose_no_anthropic", "Anthropic key missing, falling back to OpenAI for decompose")
            return _openai(settings.OPENAI_FALLBACK_MODEL, 0.0, max_tokens=2048)
        return _llm_for_task(settings.RESEARCH_AGENT_DECOMPOSE_MODEL, temperature=0.0, max_tokens=2048)

    @staticmethod
    def get_research_sufficiency_llm():
        """获取 Research Agent 的证据充分性判断模型，输出是否充分及缺失信息。
        """
        if settings.FORCE_DEEPSEEK_ONLY or settings.FORCE_OPENAI_ONLY:
            return _openai(settings.OPENAI_FALLBACK_MODEL, 0.0, max_tokens=2048)
        if not settings.ANTHROPIC_API_KEY and settings.RESEARCH_AGENT_SUFFICIENCY_MODEL.startswith("claude-"):
            _warn_once("sufficiency_no_anthropic", "Anthropic key missing, falling back to OpenAI for sufficiency")
            return _openai(settings.OPENAI_FALLBACK_MODEL, 0.0, max_tokens=2048)
        return _llm_for_task(settings.RESEARCH_AGENT_SUFFICIENCY_MODEL, temperature=0.0, max_tokens=2048)

    @staticmethod
    def get_research_synthesize_llm():
        """获取 Research Agent 的证据合成模型，为主 generator 生成结构化上下文。
        """
        if settings.FORCE_DEEPSEEK_ONLY or settings.FORCE_OPENAI_ONLY:
            return _openai(settings.OPENAI_FALLBACK_MODEL, 0.1, max_tokens=2048)
        if not settings.ANTHROPIC_API_KEY and settings.RESEARCH_AGENT_SYNTHESIZE_MODEL.startswith("claude-"):
            _warn_once("synthesize_no_anthropic", "Anthropic key missing, falling back to OpenAI for synthesize")
            return _openai(settings.OPENAI_FALLBACK_MODEL, 0.1, max_tokens=2048)
        return _llm_for_task(settings.RESEARCH_AGENT_SYNTHESIZE_MODEL, temperature=0.1, max_tokens=2048)
