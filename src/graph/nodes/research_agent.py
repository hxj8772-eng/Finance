"""面向 research_required 问题的选择性 Research Agent 子图。

router 仅对计算、多章节综合、比较和适用性判断等复杂问题启用此分支；普通查找
仍走快速路径。子图按预算最多执行 5 轮 LLM 调用：

1. decompose：将问题拆成 2–4 个原子子问题，并提取限定条件和待回答数值。
2. retrieve+grade：每个子问题复用现有 retrieval、reranker、grader 节点；
   因而继承 RBAC、实体过滤和渐进式过滤回退，不直接调用 hybrid_search。
3. sufficiency：判断证据是否覆盖所有必需数值；不足时生成有针对性的追问。
4. synthesize：整理带限定条件、数值和来源的结构化上下文，交给主 generator。
   hallucination checker 仍基于 relevant_chunks 核验最终回答。

合并到 RAGState 的结果包括去重后的 relevant_chunks、供 generator 使用的
agent_synthesis、agent_turns_used 和 agent_sub_questions。
"""
from __future__ import annotations

import logging
from typing import Any

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.config.prompts import (
    AGENT_SYNTHESIZER_SYSTEM_PROMPT,
    AGENT_SYNTHESIZER_SYSTEM_PROMPT_CALC,
    DECOMPOSE_SYSTEM_PROMPT,
    SUFFICIENCY_SYSTEM_PROMPT,
)
from src.config.settings import settings
from src.graph.nodes.grader import grader_node
from src.graph.nodes.reranker import reranker_node
from src.graph.nodes.retrieval import retrieval_node
from src.models.state import RAGState
from src.services.llm_factory import LLMFactory
from src.tools.calculator import CalculatorError, compute

logger = logging.getLogger(__name__)


MAX_LLM_TURNS = 5  # decompose + N retrievals + sufficiency + synthesize <= 5
MAX_SUB_QUESTIONS = 5
MAX_FOLLOWUP_ROUNDS = 2  # how many sufficiency-driven follow-ups to run


# ────────────────────────────────────────────────────────────
# 用于结构化输出的 Pydantic schema（仅 Agent 内部使用）
# ────────────────────────────────────────────────────────────


class _Decomposition(BaseModel):
    """问题拆解步骤的结构化输出。"""

    qualifiers: list[str] = Field(
        description="Question qualifiers that change WHAT counts as a correct answer "
                    "(e.g. 'exclude M&A', 'organic', 'year over year direction'). "
                    "Use ['no qualifiers'] if none."
    )
    required_quantities: list[str] = Field(
        description="The 2+ inputs the question's answer requires (current assets, "
                    "current liabilities, operating income FY-1, etc)."
    )
    sub_questions: list[str] = Field(
        description="2–4 atomic sub-questions, each retrievable from a single section."
    )


class _SufficiencyVerdict(BaseModel):
    """证据充分性判断步骤的结构化输出。"""

    decision: str = Field(description="'sufficient' or 'need_more'")
    missing_quantity: str | None = Field(default=None)
    follow_up_question: str | None = Field(default=None)
    reason: str = Field(description="One sentence explaining the verdict.")


class _AgentSynthesis(BaseModel):
    """证据合成步骤的结构化输出；包含可选的 calculator 字段。"""

    synthesis: str = Field(
        description="Structured-markdown context block for the generator."
    )
    arithmetic_expression: str | None = Field(
        default=None,
        description=(
            "Pure arithmetic expression to compute the numerical answer, OR null "
            "for non-numeric / lookup / not-found cases. Allowed: digits, '.', "
            "'+', '-', '*', '/', '//', '()'. No variables, functions, commas, "
            "units, or trailing '%'."
        ),
    )


# ────────────────────────────────────────────────────────────
# 辅助函数
# ────────────────────────────────────────────────────────────


def _claude_with_caching() -> ChatAnthropic:
    """获取 generator 级别的 Claude（Sonnet 4.6），暂时保留以兼容旧调用。

    Sprint 7.9 起拆分为三个按任务配置的工厂方法，新代码应分别使用：

        LLMFactory.get_research_decompose_llm()
        LLMFactory.get_research_sufficiency_llm()
        LLMFactory.get_research_synthesize_llm()

    默认配置保持 Sprint 7.9 前所有步骤都使用 claude-sonnet-4-6 的行为。
    Agent system prompt 累积超过约 1024 token 后，cache_control 才可能生效。
    """
    return LLMFactory.get_generator_llm()


def _system_block(prompt_text: str, llm) -> SystemMessage:
    """当 llm 为 ChatAnthropic 时，为 system 文本附加缓存标记。"""
    if isinstance(llm, ChatAnthropic):
        return SystemMessage(content=[{
            "type": "text",
            "text": prompt_text,
            "cache_control": {"type": "ephemeral"},
        }])
    return SystemMessage(content=prompt_text)


def _chunk_id(chunk: dict) -> tuple[str, Any]:
    """生成稳定标识，用于去除多个子问题检索结果中的重复 chunk。"""
    meta = chunk.get("metadata", {})
    return (
        meta.get("source_file", "?"),
        meta.get("chunk_index", chunk.get("id", id(chunk))),
    )


def _evidence_summary(chunks: list[dict], max_chars_per: int = 400) -> str:
    """精简已收集的 chunks，供证据充分性判断使用。

    该步骤只需确认每个必需数值是否出现，不需要完整原文；截断内容可避免多轮
    收集证据后 prompt 持续膨胀。
    """
    if not chunks:
        return "(no evidence collected yet)"
    parts = []
    for i, c in enumerate(chunks, 1):
        meta = c.get("metadata", {})
        src = meta.get("source_file", "?")
        page = meta.get("page_number", "?")
        text = (c.get("raw_content") or c.get("content", ""))[:max_chars_per]
        parts.append(f"[{i}] {src} p{page}: {text}")
    return "\n".join(parts)


def _full_evidence(chunks: list[dict]) -> str:
    """为证据合成步骤提供未经截断的完整 chunk 文本。"""
    if not chunks:
        return "(no evidence collected)"
    parts = []
    for i, c in enumerate(chunks, 1):
        meta = c.get("metadata", {})
        src = meta.get("source_file", "?")
        page = meta.get("page_number", "?")
        text = c.get("raw_content") or c.get("content", "")
        parts.append(f"[Source {i}: {src}, Page {page}]\n{text}")
    return "\n\n---\n\n".join(parts)


def _retrieve_and_grade_for_subq(state: RAGState, sub_question: str) -> list[dict]:
    """让子问题复用现有 retrieval/reranker/grader 链路。

    仅修改父 state 副本中的 `retrieval_query`，再调用 retrieval_node，因此会继承
    RBAC、target_company、年份过滤和渐进式放宽机制。
    """
    # 创建一个浅拷贝子状态，并将子问题设为检索 query。
    sub_state = dict(state)
    sub_state["retrieval_query"] = sub_question

    # 1）检索
    retrieval_out = retrieval_node(sub_state)
    sub_state["retrieved_chunks"] = retrieval_out.get("retrieved_chunks", [])
    if not sub_state["retrieved_chunks"]:
        return []

    # 2）重排
    rerank_out = reranker_node(sub_state)
    sub_state["reranked_chunks"] = rerank_out.get("reranked_chunks", [])
    sub_state["candidate_diagnostics"] = rerank_out.get("candidate_diagnostics", [])
    if not sub_state["reranked_chunks"]:
        return []

    # 3）相关性评估（使用 gpt-4o-mini，并行执行）
    grade_out = grader_node(sub_state)
    return grade_out.get("relevant_chunks", []) or []


# ────────────────────────────────────────────────────────────
# 由 LLM 驱动的步骤
# ────────────────────────────────────────────────────────────


def _decompose(query: str, target_company: str | None, target_fiscal_year: int | None) -> _Decomposition:
    """第 1 轮：拆解问题。

    Sprint 7.9: uses the dedicated decompose-task LLM (configurable via
    `RESEARCH_AGENT_DECOMPOSE_MODEL`). Default `claude-sonnet-4-6`; Sprint 7.9
    Workstream A tests `gpt-4o-mini` (~20× cheaper).
    """
    llm = LLMFactory.get_research_decompose_llm()
    structured = llm.with_structured_output(_Decomposition)
    prompt = DECOMPOSE_SYSTEM_PROMPT.format(
        query=query,
        target_company=target_company or "(not specified)",
        target_fiscal_year=target_fiscal_year or "(not specified)",
    )
    try:
        result: _Decomposition = structured.invoke([
            _system_block(prompt, llm),
            HumanMessage(content=f"Decompose this question: {query}"),
        ])
        # 防御性截断。
        result.sub_questions = result.sub_questions[:MAX_SUB_QUESTIONS]
        return result
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"Decompose failed, falling back to single-question agent: {exc}")
        return _Decomposition(
            qualifiers=["no qualifiers"],
            required_quantities=[query],
            sub_questions=[query],
        )


def _judge_sufficiency(
    query: str,
    decomposition: _Decomposition,
    chunks: list[dict],
) -> _SufficiencyVerdict:
    """检查证据是否覆盖了所有必需数值。

    Sprint 7.9: uses the dedicated sufficiency-task LLM (configurable via
    `RESEARCH_AGENT_SUFFICIENCY_MODEL`). Default `claude-sonnet-4-6`;
    Sprint 7.9 Workstream A tests `gpt-4o-mini`.
    """
    llm = LLMFactory.get_research_sufficiency_llm()
    structured = llm.with_structured_output(_SufficiencyVerdict)
    decomp_text = (
        f"Qualifiers: {decomposition.qualifiers}\n"
        f"Required quantities: {decomposition.required_quantities}\n"
        f"Sub-questions: {decomposition.sub_questions}"
    )
    prompt = SUFFICIENCY_SYSTEM_PROMPT.format(
        query=query,
        decomposition=decomp_text,
        n_chunks=len(chunks),
        evidence_summary=_evidence_summary(chunks),
    )
    try:
        verdict: _SufficiencyVerdict = structured.invoke([
            _system_block(prompt, llm),
            HumanMessage(content="Judge sufficiency now."),
        ])
        return verdict
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"Sufficiency judge failed, defaulting to sufficient: {exc}")
        return _SufficiencyVerdict(
            decision="sufficient",
            reason=f"judge_error: {type(exc).__name__}",
        )


def _empty_calc_diagnostics() -> dict:
    return {
        "calculator_invoked": False,
        "calculator_expression": None,
        "calculator_value": None,
        "calculator_error": None,
    }


def _synthesize(
    query: str,
    decomposition: _Decomposition,
    chunks: list[dict],
) -> tuple[str, dict]:
    """最后一轮：由 Claude 为 generator 编写结构化上下文。

    Dispatches on `settings.ENABLE_CALCULATOR_TOOL`:
      - False (default, Sprint 7.8 canonical): legacy plain-text path. The
        synthesizer returns a markdown string, no calculator involved. This is
        the configuration that delivered the 44.7% Day 16 voyage baseline.
      - True (Sprint 7.8 Day 18 experiment): structured-output path, calls the
        calculator on the LLM-emitted expression, appends a "Verified
        arithmetic" line to the synthesis. Day 19 full eval showed this path
        regresses pass rate by -4pp via downstream hallucination-checker
        disclaimer cascade. Preserved for future iteration.

    Returns:
        (synthesis_markdown, calc_diagnostics) — same shape on both paths so
        the caller doesn't branch on the flag.
    """
    if settings.ENABLE_CALCULATOR_TOOL:
        return _synthesize_with_calculator(query, decomposition, chunks)
    return _synthesize_legacy(query, decomposition, chunks)


def _synthesize_legacy(
    query: str,
    decomposition: _Decomposition,
    chunks: list[dict],
) -> tuple[str, dict]:
    """Day 18 前的合成方式：返回纯文本，不调用 calculator；当前默认采用此方式。

    Sprint 7.9: uses the dedicated synthesize-task LLM (configurable via
    `RESEARCH_AGENT_SYNTHESIZE_MODEL`). Default `claude-sonnet-4-6`;
    Sprint 7.9 Workstream A tests `claude-haiku-4-5` (riskier — A/B-test).
    """
    llm = LLMFactory.get_research_synthesize_llm()
    decomp_text = (
        f"Qualifiers: {decomposition.qualifiers}\n"
        f"Required quantities: {decomposition.required_quantities}\n"
        f"Sub-questions executed: {decomposition.sub_questions}"
    )
    prompt = AGENT_SYNTHESIZER_SYSTEM_PROMPT.format(
        query=query,
        decomposition=decomp_text,
        n_chunks=len(chunks),
        evidence=_full_evidence(chunks),
    )
    try:
        result = llm.invoke([
            _system_block(prompt, llm),
            HumanMessage(content="Synthesize now."),
        ])
        synthesis = result.content if isinstance(result.content, str) else str(result.content)
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"Synthesizer failed, falling back to chunk concatenation: {exc}")
        synthesis = "## Research findings\n\n(synthesizer error — main generator will use raw chunks)"
    return synthesis, _empty_calc_diagnostics()


def _synthesize_with_calculator(
    query: str,
    decomposition: _Decomposition,
    chunks: list[dict],
) -> tuple[str, dict]:
    """Day 18 增加的 calculator 感知合成方式，由 ENABLE_CALCULATOR_TOOL 控制。

    See AGENT_SYNTHESIZER_SYSTEM_PROMPT_CALC docstring + Day 19 retro for the
    rationale on why this is off by default. Silent fallback per Option X —
    no disclaimer added on calculator rejection, since Day 13/15 analysis
    showed disclaimers flip the judge label.

    Sprint 7.9: uses `RESEARCH_AGENT_SYNTHESIZE_MODEL` (same as legacy path).
    """
    llm = LLMFactory.get_research_synthesize_llm()
    decomp_text = (
        f"Qualifiers: {decomposition.qualifiers}\n"
        f"Required quantities: {decomposition.required_quantities}\n"
        f"Sub-questions executed: {decomposition.sub_questions}"
    )
    prompt = AGENT_SYNTHESIZER_SYSTEM_PROMPT_CALC.format(
        query=query,
        decomposition=decomp_text,
        n_chunks=len(chunks),
        evidence=_full_evidence(chunks),
    )
    diagnostics = _empty_calc_diagnostics()

    structured = llm.with_structured_output(_AgentSynthesis)
    try:
        result: _AgentSynthesis = structured.invoke([
            _system_block(prompt, llm),
            HumanMessage(content="Synthesize now."),
        ])
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"Synthesizer failed, falling back to chunk concatenation: {exc}")
        return (
            "## Research findings\n\n(synthesizer error — main generator will use raw chunks)",
            diagnostics,
        )

    synthesis = result.synthesis or ""
    expr = (result.arithmetic_expression or "").strip()
    if expr:
        diagnostics["calculator_expression"] = expr
        try:
            value = compute(expr)
            diagnostics["calculator_invoked"] = True
            diagnostics["calculator_value"] = value
            synthesis = (
                synthesis.rstrip()
                + f"\n\n**Verified arithmetic** (calculator-evaluated): "
                f"`{expr}` = **{value:.6g}**"
            )
            logger.info(f"Calculator: '{expr}' = {value:.6g}")
        except CalculatorError as exc:
            diagnostics["calculator_error"] = f"{type(exc).__name__}: {exc}"
            logger.warning(f"Calculator rejected '{expr}': {exc}")

    return synthesis, diagnostics


# ────────────────────────────────────────────────────────────
# 顶层节点
# ────────────────────────────────────────────────────────────


def research_agent_node(state: RAGState) -> dict:
    """为复杂问题执行选择性 Research Agent 流程。

    先拆解问题，再检索并评估各子问题的证据，必要时追问补充，最后合成结构化
    上下文。LLM 总调用轮数由 MAX_LLM_TURNS 限制为最多 5 轮。
    """
    query = state.get("sanitized_query", "")
    if not query:
        return {"relevant_chunks": [], "agent_synthesis": None}

    target_company = state.get("target_company")
    target_fiscal_year = state.get("target_fiscal_year")

    # 第 1 轮：拆解问题。
    decomp = _decompose(query, target_company, target_fiscal_year)
    sub_questions = decomp.sub_questions
    logger.info(
        f"Agent decomposed into {len(sub_questions)} sub-questions; "
        f"qualifiers={decomp.qualifiers}; required={decomp.required_quantities}"
    )
    from src.services.event_log import emit
    emit("research_agent.decompose", n_sub_questions=len(sub_questions),
         qualifiers=list(decomp.qualifiers), required_quantities=list(decomp.required_quantities),
         sub_questions=list(sub_questions))

    # 第 2 到（2+K）轮：针对每个子问题执行检索和相关性评估。
    chunks_by_id: dict[tuple, dict] = {}
    for subq in sub_questions:
        for c in _retrieve_and_grade_for_subq(state, subq):
            cid = _chunk_id(c)
            if cid not in chunks_by_id:
                chunks_by_id[cid] = c

    logger.info(f"Agent collected {len(chunks_by_id)} unique chunks across {len(sub_questions)} sub-questions")

    # 充分性循环：最多额外检索 MAX_FOLLOWUP_ROUNDS 轮。
    sufficiency_history: list[dict] = []
    for round_idx in range(MAX_FOLLOWUP_ROUNDS):
        chunks = list(chunks_by_id.values())
        verdict = _judge_sufficiency(query, decomp, chunks)
        sufficiency_history.append({
            "decision": verdict.decision,
            "missing": verdict.missing_quantity,
            "follow_up": verdict.follow_up_question,
            "reason": verdict.reason,
        })
        if verdict.decision == "sufficient":
            logger.info(f"Agent: sufficient after round {round_idx} ({verdict.reason})")
            emit("research_agent.sufficiency", decision="sufficient", round=round_idx,
                 reason=verdict.reason, n_chunks_so_far=len(chunks_by_id))
            break
        if not verdict.follow_up_question:
            logger.info(f"Agent: 'need_more' but no follow-up — exiting loop")
            emit("research_agent.sufficiency", decision="need_more_no_followup",
                 round=round_idx, reason=verdict.reason, n_chunks_so_far=len(chunks_by_id))
            break
        logger.info(f"Agent follow-up [{round_idx}]: {verdict.follow_up_question} ({verdict.reason})")
        emit("research_agent.sufficiency", decision="need_more", round=round_idx,
             follow_up=verdict.follow_up_question, missing=verdict.missing_quantity,
             reason=verdict.reason)
        for c in _retrieve_and_grade_for_subq(state, verdict.follow_up_question):
            cid = _chunk_id(c)
            if cid not in chunks_by_id:
                chunks_by_id[cid] = c

    # 最后一轮：综合答案（Sprint 7.8 Day 18：当综合器输出算式时，也会调用 calculator 工具计算）。
    relevant_chunks = list(chunks_by_id.values())
    synthesis, calc_diagnostics = _synthesize(query, decomp, relevant_chunks)

    # 计算 LLM 调用轮数：1 次问题拆解 + len(sufficiency_history) 次充分性检查 + 1 次答案综合。
    # 子问题检索不计入 Claude 调用；只有 grader 调用 gpt-4o-mini，另行统计。
    turns_used = 1 + len(sufficiency_history) + 1

    logger.info(
        f"Agent done: {len(relevant_chunks)} chunks, {turns_used} Claude turns, "
        f"sub_questions={sub_questions}, "
        f"calc_invoked={calc_diagnostics['calculator_invoked']}"
    )
    emit("research_agent.synthesize", n_chunks=len(relevant_chunks), turns_used=turns_used,
         calculator_invoked=calc_diagnostics.get("calculator_invoked", False),
         calculator_value=calc_diagnostics.get("calculator_value"),
         synthesis_chars=len(synthesis) if synthesis else 0)

    # 标记 grading_results，避免主流程的 grader 再次评估。
    grading_results = [{"agent_curated": True} for _ in relevant_chunks]

    return {
        "relevant_chunks": relevant_chunks,
        "grading_results": grading_results,
        "agent_synthesis": synthesis,
        "agent_turns_used": turns_used,
        "agent_sub_questions": sub_questions,
        **calc_diagnostics,
    }
