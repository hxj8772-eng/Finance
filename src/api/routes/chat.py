"""
POST /chat
用户消息 + 登录用户
  → 确定 thread_id，读取已有对话
  → 补全可能含糊的追问
  → 组装初始 RAGState
  → graph.ainvoke() 执行 RAG 流程
  → 返回答案、来源、置信度、token/费用
  一句话记忆：chat.py 不负责具体检索和回答；它负责把 HTTP 请求整理成 LangGraph 输入，
  再把图的执行结果包装成 API 响应。
  """

import json
import logging
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request
from langchain_core.messages import HumanMessage, RemoveMessage
from sse_starlette.sse import EventSourceResponse

from src.api.dependencies import get_current_user
from src.config.rbac_config import approvers_for, get_permissions
from src.graph.builder import build_graph
from src.models.auth import User
from src.models.schemas import ChatRequest, ChatResponse
from src.services.cost_tracker import RequestScopedCostHandler
from src.services.reranker_service import get_reranker
from src.services.safe_conversation import PENDING_APPROVAL_NOTICE

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chat", tags=["chat"])

# 按 checkpointer 标识缓存已编译的 graph，避免重复编译。
_graphs: dict = {}


def _get_graph(checkpointer=None):
    key = id(checkpointer)
    if key not in _graphs:
        _graphs[key] = build_graph(checkpointer=checkpointer)
    return _graphs[key]


def _build_initial_state(message: str, user: User) -> dict:
    """为一次聊天请求构造初始 RAGState。"""
    return {
        "messages": [HumanMessage(content=message)],
        "user_id": user.user_id,
        "user_role": user.role,
        "allowed_doc_types": [],
        "guardrail_status": "clean",
        "detected_pii_entities": [],
        "sanitized_query": "",
        "query_intent": "",
        "target_company": None,
        "target_fiscal_year": None,
        "retrieved_chunks": [],
        "reranked_chunks": [],
        "retrieval_query": "",
        "relevant_chunks": [],
        "grading_results": [],
        "generated_answer": "",
        "hallucination_status": "",
        "hallucination_score": 0.0,
        "requires_human_approval": False,
        "human_decision": None,
        "human_decision_at": None,
        "human_decision_by": None,
        "human_decision_by_role": None,
        "human_decision_reason": None,
        "hitl_submitted_at": None,
        "approval_followup_response": None,
        "agent_synthesis": None,
        "agent_turns_used": None,
        "agent_sub_questions": None,
        "query_complexity": None,
        "candidate_diagnostics": [],
        "retrieval_evaluator_confidence": None,
        "retrieval_evaluator_decision": None,
        "retrieval_fallback_used": False,
        "grader_fallback_used": False,
        "calculator_invoked": False,
        "calculator_expression": None,
        "calculator_value": None,
        "calculator_error": None,
        "retrieval_retry_count": 0,
        "generation_retry_count": 0,
        "final_response": "",
        "response_metadata": {},
    }


# 用于流式进度展示的可读节点名称。
_NODE_LABELS = {
    "rbac_gate": "Checking permissions",
    "guardrails": "Running safety checks",
    "entity_extractor": "Identifying target company",
    "router": "Classifying query",
    "retrieval": "Searching documents",
    "reranker": "Reranking candidates",
    "grader": "Evaluating relevance",
    "query_rewriter": "Refining search query",
    "generator": "Generating answer",
    "hallucination_checker": "Verifying accuracy",
    "hitl_gate": "Checking approval requirements",
    "approval_followup": "Checking your approval history",
    "response_formatter": "Formatting response",
    # 终止节点也必须登记在此字典中，才能将它们的 on_chain_end 输出记录为 final_state；
    # 否则 SSE 的 `final` 事件会 fallback 到 "No response generated."。
    "no_info_response": "Compiling response",
    "blocked_response": "Compiling response",
    "out_of_scope_response": "Compiling response",
    "clarification_response": "Compiling response",
}


# Phase 3.8——对话记忆。如果 thread 有历史轮次，
# "What about MSFT?"、"How does that compare?"、"And in 2022?" 等追问需要结合上一轮问答才能理解。
# 因此在调用 graph 前，先用一次低成本 LLM 调用，将最新 query 改写为独立完整的问题。
# 如果 LLM 返回原文（说明问题本身已完整）或调用失败，就原样使用用户输入，不会阻塞聊天流程。
_QUERY_RESOLVER_PROMPT = """You rewrite a user's latest question so it can be answered without seeing the prior conversation. The retrieval pipeline downstream has no memory; it needs a self-contained query.

Conversation history (oldest first):
{history}

Latest user question: {latest}

Rewrite the LATEST question as a self-contained question. Rules:
- If the latest question is already self-contained (mentions all the entities/timeframe needed), return it unchanged.
- If it uses pronouns or comparison ("what about X", "compare to Y", "and in 2022"), expand them using the prior conversation so a retrieval system can match without seeing the history.
- Preserve the user's intent and tone. Do not add or remove substance.
- Return ONLY the rewritten question, with no preamble, no quotes, no explanation."""


def _format_prior_qa_for_resolver(messages: list, max_turns: int = 3) -> str:
    """将最近 `max_turns` 组 human/ai 问答整理为纯文本，供查询改写 prompt 使用。

    跳过 system 和 tool 消息。
    """
    from langchain_core.messages import AIMessage, HumanMessage
    lines: list[str] = []
    pair_count = 0
    last_human = None
    for msg in messages:
        if isinstance(msg, HumanMessage):
            last_human = (getattr(msg, "content", "") or "").strip()
        elif isinstance(msg, AIMessage) and last_human is not None:
            ai_text = (getattr(msg, "content", "") or "").strip()
            lines.append(f"USER: {last_human}")
            lines.append(f"ASSISTANT: {ai_text[:500]}")
            last_human = None
            pair_count += 1
    if pair_count <= max_turns:
        return "\n".join(lines) if lines else "(no prior turns)"
    keep_lines = pair_count - max_turns
    # 每组问答占两条消息（USER + ASSISTANT）；超出限制时跳过最早的问答。
    return "\n".join(lines[keep_lines * 2:])


async def _resolve_query_with_history(
    user_text: str, graph, config: dict, prior_messages: list | None = None
) -> tuple[str, bool]:
    """图执行前的步骤：若当前 thread 有历史对话，则用低成本 LLM 补全代词或比较问题。

    返回 (resolved_text, was_rewritten)。调用失败时保留用户原始问题。
    """
    # Callers supply the already-authorized, sanitized history projection. Never
    # fall back to raw checkpoint messages if reconstruction was unsuccessful.
    prior_messages = prior_messages or []
    if len(prior_messages) < 2:
        return user_text, False

    history_text = _format_prior_qa_for_resolver(prior_messages, max_turns=3)
    if history_text == "(no prior turns)":
        return user_text, False

    try:
        from langchain_core.messages import HumanMessage as _Hm
        from src.services.llm_factory import LLMFactory
        llm = LLMFactory.get_router_llm()
        prompt = _QUERY_RESOLVER_PROMPT.format(history=history_text, latest=user_text)
        resp = await llm.ainvoke([_Hm(content=prompt)])
        resolved = (getattr(resp, "content", "") or "").strip()
        if not resolved:
            return user_text, False
        rewritten = resolved != user_text.strip()
        if rewritten:
            logger.info(
                f"Query resolved with history: {user_text[:60]!r} -> {resolved[:80]!r}"
            )
        return resolved, rewritten
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"Query-resolver call failed ({type(exc).__name__}): {exc}")
        return user_text, False


async def _prepare_existing_thread(http_request, graph, checkpointer, thread_id: str, user: User):
    """Authorize before reading history and replace old model messages safely."""
    if checkpointer is None or http_request is None:
        raise HTTPException(status_code=503, detail="Conversation history is unavailable")
    pool = getattr(http_request.app.state, "pool", None)
    if pool is None:
        raise HTTPException(status_code=503, detail="Conversation authorization is unavailable")
    from src.services.safe_conversation import validated_owner, visible_history
    try:
        owner = await validated_owner(pool, thread_id)
    except Exception:
        logger.exception("Unable to verify conversation ownership")
        raise HTTPException(status_code=503, detail="Unable to verify conversation ownership")
    if owner is None:
        raise HTTPException(status_code=404, detail="Thread not found")
    if owner != user.user_id:
        raise HTTPException(status_code=403, detail="Thread belongs to a different user")
    config = {"configurable": {"thread_id": thread_id}}
    try:
        snapshot = await graph.aget_state(config)
        if snapshot is None or not snapshot.values:
            raise ValueError("Missing checkpoint")
        if snapshot.next or any(getattr(task, "interrupts", None) for task in (snapshot.tasks or [])):
            raise HTTPException(status_code=409, detail="Conversation is awaiting approval or processing")
        raw_messages = snapshot.values.get("messages") or []
        if any(not getattr(message, "id", None) for message in raw_messages):
            raise ValueError("Checkpoint message lacks an id")
        history = await visible_history(graph, config)
        # A nonempty thread with no reconstructable completed turns must not
        # silently use the raw checkpoint or pretend that history is empty.
        if raw_messages and not history:
            raise ValueError("No safe completed history")
        removals = [RemoveMessage(id=message_id) for message_id in dict.fromkeys(m.id for m in raw_messages)]
        return history, removals
    except HTTPException:
        raise
    except Exception:
        logger.exception("Unable to safely reconstruct conversation history")
        raise HTTPException(status_code=503, detail="Unable to safely load conversation history")


async def _prepare_chat_initial_state(request, http_request, graph, checkpointer, thread_id, user):
    """Build the same authorized state for both streaming and regular chat."""
    from src.services.approval_followup import approval_followup_answer, is_approval_followup

    # Match the original user input, before any LLM query rewrite.
    is_followup = is_approval_followup(request.message)
    history, removals = [], []
    message = request.message
    audit = None
    if request.thread_id:
        history, removals = await _prepare_existing_thread(http_request, graph, checkpointer, thread_id, user)
        config = {"configurable": {"thread_id": thread_id}}
        if is_followup:
            try:
                from src.api.routes.threads import _latest_completed_approval
                audit = await _latest_completed_approval(graph, config)
            except Exception:
                logger.exception("Unable to read authorized approval history")
                raise HTTPException(status_code=503, detail="Unable to safely load approval history")
        else:
            message, _ = await _resolve_query_with_history(request.message, graph, config, history)
    initial_state = _build_initial_state(message, user)
    initial_state["messages"] = removals + history + initial_state["messages"]
    if is_followup:
        initial_state["approval_followup_response"] = approval_followup_answer(request.message, audit)
    return initial_state


@router.post("", response_model=ChatResponse)
async def chat(request: ChatRequest, user: User = Depends(get_current_user), http_request: Request = None):
    """通过 RAG Agent 流程处理聊天消息，并一次性返回结果（非流式）。"""
    thread_id = request.thread_id or str(uuid.uuid4())

    checkpointer = getattr(http_request.app.state, "checkpointer", None) if http_request else None
    graph = _get_graph(checkpointer=checkpointer)

    initial_state = await _prepare_chat_initial_state(request, http_request, graph, checkpointer, thread_id, user)

    req_cost = RequestScopedCostHandler()
    config = {
        "configurable": {"thread_id": thread_id},
        "run_name": "rag_query",
        "tags": ["api", f"role:{user.role}"],
        "metadata": {"user_id": user.user_id, "name": user.name, "department": user.department, "role": user.role, "thread_id": thread_id, "hitl_enabled": checkpointer is not None},
        "callbacks": [req_cost],
    }

    try:
        result = await graph.ainvoke(initial_state, config=config)
    except Exception as e:
        logger.error(f"Graph execution failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="An error occurred processing your request.")

    # 通过 graph state（而非返回值）判断 graph 是否因 HITL 中断。
    if checkpointer is not None:
        try:
            graph_state = await graph.aget_state(config)
            if graph_state.tasks:
                for task in graph_state.tasks:
                    if hasattr(task, "interrupts") and task.interrupts:
                        return ChatResponse(
                            response=PENDING_APPROVAL_NOTICE,
                            sources=[],
                            confidence=None,
                            requires_approval=True,
                            thread_id=thread_id,
                        )
        except Exception as e:
            logger.warning(f"Failed to check graph state for interrupts: {e}")
            raise HTTPException(status_code=503, detail="Unable to verify approval status")

    metadata = result.get("response_metadata", {})
    cost_summary = req_cost.aggregate()
    return ChatResponse(
        response=result.get("final_response", "No response generated."),
        sources=metadata.get("sources", []),
        confidence=metadata.get("confidence"),
        requires_approval=result.get("requires_human_approval", False),
        thread_id=thread_id,
        cost_usd=cost_summary["cost_usd"],
        tokens=cost_summary["tokens"],
    )


@router.post("/stream")
async def chat_stream(request: ChatRequest, user: User = Depends(get_current_user), http_request: Request = None):
    """通过 SSE 流式处理聊天消息，持续返回进度和生成的 token。"""
    thread_id = request.thread_id or str(uuid.uuid4())

    checkpointer = getattr(http_request.app.state, "checkpointer", None) if http_request else None
    graph = _get_graph(checkpointer=checkpointer)

    initial_state = await _prepare_chat_initial_state(request, http_request, graph, checkpointer, thread_id, user)

    req_cost = RequestScopedCostHandler()
    config = {
        "configurable": {"thread_id": thread_id},
        "run_name": "rag_query_stream",
        "tags": ["api", "streaming", f"role:{user.role}"],
        "metadata": {"user_id": user.user_id, "name": user.name, "department": user.department, "role": user.role, "thread_id": thread_id, "hitl_enabled": checkpointer is not None},
        "callbacks": [req_cost],
    }

    # Phase 3.5：如果请求者的角色设置了 HITL 阈值，则完全关闭 token 流式输出。
    # 请求者不能看到草稿答案，只能在授权审批人通过 /v1/hitl/approve 放行后看到最终答案。
    # 对没有审批阈值的角色（admin、analyst、hr），正常进行流式输出。
    suppress_tokens = get_permissions(user.role).get("requires_hitl_above") is not None

    async def event_generator():
        final_state = None

        # 按阶段计时：从已用于发送进度的 LangGraph on_chain_start/end 事件中获取，无需修改节点代码。
        # M1 测试发现，reranker 单独在 CPU 上就需要 35–40 秒；首次 query 加载 guardrails 第二层
        # LLM Guard 还会增加约 3 分钟不可见耗时。将每阶段耗时展示在 CLI 中后，无需查看 Docker 日志，
        # 用户和后续维护者都能区分“冷启动”和“稳定运行”。
        import time as _time
        _wall_start = _time.monotonic()
        _node_starts: dict[str, float] = {}
        _stage_timings_ms: dict[str, int] = {}

        try:
            async for event in graph.astream_events(
                initial_state, config=config, version="v2"
            ):
                kind = event.get("event", "")
                name = event.get("name", "")

                # 节点开始事件：发送进度并记录开始时间。
                if kind == "on_chain_start" and name in _NODE_LABELS:
                    _node_starts[name] = _time.monotonic()
                    yield json.dumps({
                        "type": "node_start",
                        "node": name,
                        "label": _NODE_LABELS[name],
                    })

                # 节点结束事件：保存最终状态并记录耗时（毫秒）。
                elif kind == "on_chain_end" and name in _NODE_LABELS:
                    if name in _node_starts:
                        _stage_timings_ms[name] = int((_time.monotonic() - _node_starts.pop(name)) * 1000)
                    output = event.get("data", {}).get("output")
                    if isinstance(output, dict):
                        final_state = output
                    yield json.dumps({
                        "type": "node_end",
                        "node": name,
                    })

                # LLM token 流式输出：只转发 generator 节点的 token，且仅限请求者角色没有 HITL 阈值时。
                # 否则用户会看到自己无权查看的草稿答案。
                elif kind == "on_chat_model_stream" and not suppress_tokens:
                    chunk = event.get("data", {}).get("chunk")
                    if chunk and hasattr(chunk, "content") and chunk.content:
                        tags = event.get("tags", [])
                        metadata = event.get("metadata", {}) or {}
                        node_name = metadata.get("langgraph_node", "")
                        if (
                            "generator" in name
                            or any("generator" in t for t in tags)
                            or "generator" in node_name
                        ):
                            yield json.dumps({
                                "type": "token",
                                "content": chunk.content,
                            })

            # 流结束后，通过 graph state 检查是否发生 HITL interrupt。
            # Phase 3.5：发送 pending_approval 事件，并附上有权审批的角色列表；
            # 请求者的 CLI 会据此显示“等待 X|Y 审批”。事件中有意不包含草稿答案，
            # 只有审批人能通过 /v1/approvals/{thread_id} 查看。
            if checkpointer is not None:
                try:
                    graph_state = await graph.aget_state(config)
                    if graph_state.tasks:
                        for task in graph_state.tasks:
                            if hasattr(task, "interrupts") and task.interrupts:
                                yield json.dumps({
                                    "type": "pending_approval",
                                    "reason": PENDING_APPROVAL_NOTICE,
                                    "thread_id": thread_id,
                                    "approvers": approvers_for(user.role),
                                    "requester_role": user.role,
                                })
                                return
                except Exception as e:
                    logger.warning(f"Failed to check graph state for interrupts: {e}")
                    yield json.dumps({"type": "error", "message": "Unable to verify approval status."})
                    return

            # 正常完成：发送包含耗时信息的 final 事件。
            cost_summary = req_cost.aggregate()
            _wall_clock_s = round(_time.monotonic() - _wall_start, 1)
            if final_state:
                metadata = final_state.get("response_metadata", {})
                yield json.dumps({
                    "type": "final",
                    "response": final_state.get("final_response", ""),
                    "sources": metadata.get("sources", []),
                    "confidence": metadata.get("confidence"),
                    "requires_approval": final_state.get("requires_human_approval", False),
                    "thread_id": thread_id,
                    "cost_usd": cost_summary["cost_usd"],
                    "tokens": cost_summary["tokens"],
                    "wall_clock_s": _wall_clock_s,
                    "stage_timings_ms": _stage_timings_ms,
                })
            else:
                yield json.dumps({
                    "type": "final",
                    "response": "No response generated.",
                    "sources": [],
                    "confidence": None,
                    "requires_approval": False,
                    "thread_id": thread_id,
                    "cost_usd": cost_summary["cost_usd"],
                    "tokens": cost_summary["tokens"],
                    "wall_clock_s": _wall_clock_s,
                    "stage_timings_ms": _stage_timings_ms,
                })

        except Exception as e:
            logger.error(f"Streaming graph execution failed: {e}", exc_info=True)
            yield json.dumps({
                "type": "error",
                "message": "An error occurred processing your request.",
            })

    return EventSourceResponse(event_generator())


@router.get("/result/{thread_id}")
async def chat_result(
    thread_id: str,
    http_request: Request,
    user: User = Depends(get_current_user),
):
    """Phase 3.5：请求方轮询此接口，获取 HITL 暂停请求在审批后的结果。

    审批尚未完成时返回 pending；审批通过或拒绝后返回对应状态和回复。
    仅原请求方或管理员可以读取。
    """
    checkpointer = getattr(http_request.app.state, "checkpointer", None)
    if checkpointer is None:
        raise HTTPException(status_code=503, detail="Result polling unavailable (no checkpointer)")

    from src.services.thread_service import get_thread_owner_role
    pool = getattr(http_request.app.state, "pool", None)
    if pool is None:
        raise HTTPException(status_code=503, detail="Conversation authorization is unavailable")
    owner, requester_role, _name, _dept = await get_thread_owner_role(pool, thread_id)
    if owner is None:
        raise HTTPException(status_code=404, detail="Thread not found")
    if owner != user.user_id and user.role != "admin":
        raise HTTPException(status_code=403, detail="Thread belongs to a different user")

    graph = _get_graph(checkpointer=checkpointer)
    cfg = {"configurable": {"thread_id": thread_id}}
    gs = await graph.aget_state(cfg)
    if gs is None or not gs.values:
        return {"status": "pending", "thread_id": thread_id}

    for task in (gs.tasks or []):
        if getattr(task, "interrupts", None):
            return {
                "status": "pending",
                "thread_id": thread_id,
                "reason": PENDING_APPROVAL_NOTICE,
            }

    values = gs.values or {}
    final_response = values.get("final_response", "")
    metadata = values.get("response_metadata") or {}
    requires_approval = values.get("requires_human_approval", False)
    human_decision = values.get("human_decision")

    decision_audit = {
        "decided_at": values.get("human_decision_at"),
        "decided_by": values.get("human_decision_by"),
        "decided_by_role": values.get("human_decision_by_role"),
        "reason": values.get("human_decision_reason"),
        "submitted_at": values.get("hitl_submitted_at"),
    }

    if requires_approval and human_decision == "rejected":
        return {
            "status": "rejected",
            "thread_id": thread_id,
            "response": final_response,
            "decision": decision_audit,
        }

    payload: dict = {
        "status": "approved" if requires_approval else "ready",
        "thread_id": thread_id,
        "response": final_response,
        "sources": metadata.get("sources", []),
        "confidence": metadata.get("confidence"),
    }
    if requires_approval:
        payload["decision"] = decision_audit
    return payload
