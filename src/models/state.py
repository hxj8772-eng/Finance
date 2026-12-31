from typing import Annotated, Optional, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class RAGState(TypedDict):
    """在 RAG Agent 图的所有节点之间传递的共享状态。"""

    # --- 输入 ---
    messages: Annotated[list[BaseMessage], add_messages]

    # --- 身份认证 ---
    user_id: str
    user_role: str  # "finance", "hr", "c_level", "analyst", "admin"
    allowed_doc_types: list[str]  # ["10k", "invoice", "expense_policy", ...]

    # --- 安全防护 ---
    guardrail_status: str  # "clean", "pii_detected", "injection_detected", "out_of_scope"
    detected_pii_entities: list[dict]
    sanitized_query: str

    # --- 路由 ---
    query_intent: str  # "retrieval", "clarification", "out_of_scope"
    # 问题复杂度分类（Sprint 7.6）："simple_lookup"（单事实检索，快速路径）或
    # "research_required"（跨章节综合、公式计算、比较分析——路由到研究 Agent 子图）。
    # None 表示分类器未设置该字段，下游按 simple_lookup 处理。
    query_complexity: str | None

    # --- 实体提取（Sprint 7a.v2）---
    # 与 Qdrant payload 中 `company` 值对应的小写 slug；若问题未限定公司则为 None
    #（例如“比较 Apple 和 MSFT”）。
    target_company: str | None
    target_fiscal_year: int | None

    # --- 检索 ---
    retrieved_chunks: list[dict]  # Hybrid candidates (top ~50 from dense+BM25 RRF)
    retrieval_query: str

    # --- 重排 ---
    reranked_chunks: list[dict]  # Cross-encoder top-K selected from retrieved_chunks
    candidate_diagnostics: list[dict]  # Optional per-candidate validation/LTR diagnostics

    # --- 可选的选择性检索评估器 ---
    retrieval_evaluator_confidence: float | None
    retrieval_evaluator_decision: str | None  # "accept", "retry"

    # --- 相关性评估 ---
    relevant_chunks: list[dict]
    grading_results: list[dict]

    # --- 空上下文 fallback 诊断（Sprint 7.7 Day 7）---
    # 当检索节点为找到片段而不得不移除实体过滤条件（检索侧 fallback），或所有片段
    # 都未通过评估、grader 因而放行 Top-K 重排片段时（grader 侧 fallback），设为 True。
    # 任一信号都表示答案是“尽力生成”，而非有充分依据的答案；可用于失败分析。
    retrieval_fallback_used: bool | None
    grader_fallback_used: bool | None

    # --- 研究 Agent（Sprint 7.6）---
    # 研究 Agent 运行时设置（query_complexity == "research_required"）。
    # `agent_synthesis` 是 Agent 生成的结构化文本推理摘要，用于指导主生成器；
    # 原始的 `relevant_chunks` 仍会保留，供幻觉检查器核对回答依据。
    agent_synthesis: str | None
    agent_turns_used: int | None
    agent_sub_questions: list[str] | None

    # --- Calculator 工具（Sprint 7.8 Day 18）---
    # 综合器输出算术表达式并由 src/tools/calculator.py 计算时设置。
    # 仅研究 Agent 路径会填充这些字段。
    calculator_invoked: bool | None
    calculator_expression: str | None
    calculator_value: float | None
    calculator_error: str | None

    # --- 生成 ---
    generated_answer: str

    # --- 幻觉检查 ---
    hallucination_status: str  # "grounded", "hallucinated"
    hallucination_score: float

    # --- 人工介入（HITL）---
    requires_human_approval: bool
    human_decision: Optional[str]  # "approved", "rejected", None
    # Phase 3.7 审计元数据：授权审批人通过 /v1/hitl/approve 或 /v1/hitl/reject
    # 恢复暂停的图时填充。之后通过 /v1/chat/result 返回给请求者，展示审批人、
    # 审批时间，以及（拒绝时）拒绝原因。
    human_decision_at: Optional[str]      # ISO-8601 timestamp
    human_decision_by: Optional[str]      # approver user_id
    human_decision_by_role: Optional[str] # approver role
    human_decision_reason: Optional[str]  # rejection reason (mandatory on reject)
    hitl_submitted_at: Optional[str]      # ISO-8601 when the gate fired
    approval_followup_response: Optional[str]  # verified per-thread audit response, not model output

    # --- 流程控制 ---
    retrieval_retry_count: int
    generation_retry_count: int

    # --- 输出 ---
    final_response: str
    response_metadata: dict
