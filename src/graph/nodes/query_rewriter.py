import logging

from langchain_core.messages import HumanMessage

from src.config.prompts import QUERY_REWRITER_PROMPT
from src.models.state import RAGState
from src.services.llm_factory import LLMFactory
from src.services.llm_retry import retry_llm_call

logger = logging.getLogger(__name__)


def query_rewriter_node(state: RAGState) -> dict:
    """根据相关性评估反馈改写查询，以改善检索效果。

    改写调用由 `retry_llm_call` 包装，仅对临时错误重试，避免 OpenAI 短暂故障导致
    直接使用原查询、白白消耗一次检索重试。永久性错误仍回退到原查询。
    """
    query = state.get("sanitized_query", "")
    grading_results = state.get("grading_results", [])
    retry_count = state.get("retrieval_retry_count", 0)

    # 根据不相关片段构造反馈信息。
    feedback_lines = [r["reason"] for r in grading_results if not r.get("relevant")]
    feedback = "\n".join(feedback_lines[:3]) if feedback_lines else "Chunks were not relevant to the question."

    try:
        llm = LLMFactory.get_router_llm()
        prompt = QUERY_REWRITER_PROMPT.format(query=query, feedback=feedback)

        def _invoke():
            return llm.invoke([HumanMessage(content=prompt)])

        result = retry_llm_call(_invoke, label="query rewriter")
        rewritten = result.content.strip()
        logger.info(f"Query rewritten (attempt {retry_count + 1}): '{query[:50]}' -> '{rewritten[:50]}'")
        return {
            "retrieval_query": rewritten,
            "retrieval_retry_count": retry_count + 1,
        }
    except Exception as e:
        logger.error(f"Query rewriting failed after retries: {e}")
        return {
            "retrieval_query": query,
            "retrieval_retry_count": retry_count + 1,
        }
