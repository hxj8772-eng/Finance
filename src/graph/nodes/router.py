import logging

from langchain_core.messages import HumanMessage

from src.config.prompts import ROUTER_PROMPT
from src.models.schemas import RouterDecision
from src.models.state import RAGState
from src.services.llm_factory import LLMFactory

logger = logging.getLogger(__name__)


def router_node(state: RAGState) -> dict:
    """通过一次 LLM 调用判断问题意图和复杂度。

    Sprint 7.6 起，除 `query_intent` 外还会输出 `query_complexity`，
    用于决定后续走快速检索链路，还是进入 research agent 子图。
    """
    query = state.get("sanitized_query", "")
    if not query:
        return {"query_intent": "clarification", "query_complexity": None}

    try:
        llm = LLMFactory.get_router_llm()
        structured_llm = llm.with_structured_output(RouterDecision)
        result: RouterDecision = structured_llm.invoke([HumanMessage(content=ROUTER_PROMPT.format(query=query))])
        logger.info(
            f"Router decision: intent={result.intent}, complexity={result.complexity}, reason={result.reason}"
        )
        from src.services.event_log import emit
        emit("router", intent=result.intent, complexity=result.complexity, reason=result.reason)
        return {
            "query_intent": result.intent,
            "query_complexity": result.complexity,
        }
    except Exception as e:
        logger.error(f"Router failed, defaulting to retrieval/simple_lookup: {e}")
        return {"query_intent": "retrieval", "query_complexity": "simple_lookup"}
