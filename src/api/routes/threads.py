"""Thread (conversation) endpoints for the Sprint 9 frontend sidebar.

The sidebar lists prior conversations and lets users resume them. Three
endpoints back that:

  GET    /threads                  — list current user's threads
  GET    /threads/{thread_id}      — load messages + interrupt state
  DELETE /threads/{thread_id}      — delete a conversation

Ownership is enforced by reading the ``user_id`` we wrote into the
LangGraph metadata at chat-route time. Cross-user access returns 403,
not 404 — we want to be honest that the thread exists but isn't yours.

LangGraph's AsyncPostgresSaver doesn't expose a public "list by metadata"
API, so thread enumeration drops to raw SQL via ``thread_service``.
Per-thread *contents* go through the public ``aget_state`` API so we
don't reimplement the checkpoint deserializer.
"""
from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from langchain_core.messages import HumanMessage

from src.api.dependencies import get_current_user
from src.models.auth import User
from src.services.thread_service import (
    delete_thread,
    get_thread_owner,
    list_all_threads_paged,
    list_threads_for_user,
    ts_from_checkpoint_id,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/threads", tags=["threads"])


def _pool_or_503(http_request: Request):
    pool = getattr(http_request.app.state, "pool", None)
    if pool is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Checkpoint store not initialized — HITL/threads disabled",
        )
    return pool


def _make_title(state_values: dict[str, Any] | None) -> str:
    """Pick a sidebar title for a thread.

    Preference order:
      1. The graph state's `original_query` (set by the chat route)
      2. The graph state's `sanitized_query` (after guardrails)
      3. Empty string fallback
    Truncated to 80 chars so the sidebar stays compact.
    """
    if not state_values:
        return ""
    q = state_values.get("original_query") or state_values.get("sanitized_query") or ""
    if not q:
        q = _latest_user_message(state_values)[0] or ""
    q = q.strip().replace("\n", " ")
    return q[:80] + ("…" if len(q) > 80 else "")


def _is_interrupted(graph_state) -> tuple[bool, dict | None]:
    """Detect a pending HITL interrupt on the latest checkpoint.

    Mirrors the inspection in `src/api/routes/chat.py` — when an interrupt
    fires, `graph_state.tasks` carries the pending interrupt payload.
    """
    interrupted = False
    payload: dict | None = None
    for task in (graph_state.tasks or []):
        if getattr(task, "interrupts", None):
            interrupt_value = task.interrupts[0].value
            interrupted = True
            payload = interrupt_value if isinstance(interrupt_value, dict) else {"value": str(interrupt_value)}
            break
    return interrupted, payload


def _latest_user_message(values: dict[str, Any]) -> tuple[str | None, str | None]:
    """读取当前轮问题；旧 checkpoint 可能只保留改写后的问题。"""
    for message in reversed(values.get("messages") or []):
        if isinstance(message, HumanMessage) and isinstance(message.content, str):
            return message.content, message.id
    question = values.get("original_query")
    return (question, None) if isinstance(question, str) and question else (None, None)


async def _messages_from_history(graph, config: dict[str, Any]) -> list[dict[str, Any]]:
    """从已完成的 checkpoint 恢复问答，不读取生成中的草稿或未审批答案。"""
    turns: list[list[dict[str, Any]]] = []
    seen: set[str] = set()
    async for snapshot in graph.aget_state_history(config):
        values = snapshot.values or {}
        if snapshot.next or _is_interrupted(snapshot)[0]:
            continue
        answer = values.get("final_response")
        question, message_id = _latest_user_message(values)
        if not question or not isinstance(answer, str) or not answer:
            continue
        # 必须等待人工明确批准，拒绝时只恢复固定拦截文案，不读取草稿。
        if values.get("requires_human_approval") and values.get("human_decision") != "approved":
            from src.config.prompts import BLOCKED_RESPONSE
            if values.get("human_decision") != "rejected" or answer != BLOCKED_RESPONSE:
                continue
        # message id 在同一轮 checkpoint 中不变，避免恢复阶段重复展示。
        turn_key = message_id or f"legacy:{question}:{answer}"
        if turn_key in seen:
            continue
        seen.add(turn_key)
        meta = values.get("response_metadata") or {}
        turns.append([
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer,
             "sources": meta.get("sources", []), "confidence": meta.get("confidence")},
        ])
    return [message for turn in reversed(turns) for message in turn]


async def _latest_completed_approval(graph, config: dict[str, Any]) -> dict[str, Any] | None:
    """Find the latest completed approval even after subsequent chat turns.

    Audit fields in a later request are reset; only a terminal checkpoint of
    the approval's own turn is authoritative. Never expose generated drafts.
    """
    from src.config.prompts import BLOCKED_RESPONSE
    async for snapshot in graph.aget_state_history(config):
        values = snapshot.values or {}
        if snapshot.next or _is_interrupted(snapshot)[0] or not values.get("requires_human_approval"):
            continue
        decision = values.get("human_decision")
        if decision not in ("approved", "rejected"):
            continue
        answer = values.get("final_response")
        if not isinstance(answer, str) or not answer:
            continue
        if decision == "rejected" and answer != BLOCKED_RESPONSE:
            continue
        return {
            "hitl_submitted_at": values.get("hitl_submitted_at"),
            "decided_at": values.get("human_decision_at"),
            "decided_by": values.get("human_decision_by"),
            "decided_by_role": values.get("human_decision_by_role"),
            "decision": decision,
            "reason": values.get("human_decision_reason"),
        }
    return None


@router.get("")
async def list_threads(
    http_request: Request,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    all_users: bool = Query(
        False,
        alias="all",
        description="Admin only: enumerate every user's threads (default false). Ignored for non-admin roles.",
    ),
    user: User = Depends(get_current_user),
):
    """List conversation threads, newest first.

    Default: caller's own threads. Admin + `?all=true`: every user's threads
    (Bug A fix). Each row carries owner identity (user_id, name, role, dept),
    decoded created_at / last_activity_at timestamps, checkpoint_count, plus
    the title + is_interrupted flag derived from a per-row aget_state call.
    """
    pool = _pool_or_503(http_request)

    # Bug A（审计）：?all=true 时，admin 可以查看所有用户的会话。
    # 非 admin 角色会静默退回到仅查看自己的会话，不返回 403，以兼容可能无条件设置 ?all=true 的旧版 CLI。
    if all_users and user.role == "admin":
        rows, total = await list_all_threads_paged(pool, limit=limit, offset=offset)
        scope = "all"
    else:
        rows, total = await list_threads_for_user(pool, user.user_id, limit=limit, offset=offset)
        scope = "self"

    graph = getattr(http_request.app.state, "graph", None)
    if graph is None:
        from src.api.routes.chat import _get_graph
        graph = _get_graph(checkpointer=http_request.app.state.checkpointer)

    threads = []
    for r in rows:
        # A legacy thread may contain checkpoints from multiple users. Never
        # expose even its title until the entire thread has one clear owner.
        from src.services.thread_service import get_thread_owner_role
        try:
            verified_owner, _, _, _ = await get_thread_owner_role(pool, r["thread_id"])
        except Exception:
            logger.exception("Unable to verify listed conversation owner")
            continue
        if verified_owner is None or verified_owner != r.get("user_id"):
            continue
        if scope == "self" and verified_owner != user.user_id:
            continue
        cfg = {"configurable": {"thread_id": r["thread_id"]}}
        title = ""
        interrupted = False
        try:
            gs = await graph.aget_state(cfg)
            title = _make_title(gs.values if gs else None)
            interrupted, _ = _is_interrupted(gs)
        except Exception as e:
            logger.warning("aget_state failed for thread %s: %s", r["thread_id"], e)
        threads.append({
            "thread_id": r["thread_id"],
            "title": title,
            "checkpoint_count": r["checkpoint_count"],
            "is_interrupted": interrupted,
            # Track 2 补充信息：会话所有者身份和解码后的时间戳。
            # CLI 会用它们展示 "Owner | Role | Last activity" 等列，让 admin 一眼看出每个请求属于谁。
            "owner": {
                "user_id": r["user_id"],
                "name": r["name"],
                "role": r["role"],
                "department": r["department"],
            },
            "created_at": r["created_at"],
            "last_activity_at": r["last_activity_at"],
        })

    return {
        "threads": threads,
        "total": total,
        "limit": limit,
        "offset": offset,
        "scope": scope,
        "viewer_role": user.role,
    }


@router.get("/{thread_id}")
async def get_thread(
    thread_id: str,
    http_request: Request,
    user: User = Depends(get_current_user),
):
    """Load the messages + interrupt state + HITL audit for a single thread.

    Ownership: the thread's metadata.user_id must match the caller. Admin
    bypass per docs/cli.md spec (Bug A fix — get_thread had no bypass while
    delete_thread did, an inconsistency we're now closing).
    """
    pool = _pool_or_503(http_request)

    # Bug A（审计）和 Track 2：获取所有者身份（4 元组），而不只是 user_id，
    # 这样响应中可以包含 owner 信息；调用成本不变。
    from src.services.thread_service import get_thread_owner_role
    owner_user_id, owner_role, owner_name, owner_dept = await get_thread_owner_role(pool, thread_id)
    if owner_user_id is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Thread not found")
    if owner_user_id != user.user_id and user.role != "admin":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Thread belongs to a different user")

    graph = getattr(http_request.app.state, "graph", None)
    if graph is None:
        from src.api.routes.chat import _get_graph
        graph = _get_graph(checkpointer=http_request.app.state.checkpointer)

    cfg = {"configurable": {"thread_id": thread_id}}
    gs = await graph.aget_state(cfg)
    owner_block = {
        "user_id": owner_user_id,
        "name": owner_name,
        "role": owner_role,
        "department": owner_dept,
    }
    if gs is None or not gs.values:
        return {
            "thread_id": thread_id,
            "messages": [],
            "is_interrupted": False,
            "interrupt_payload": None,
            "owner": owner_block,
            "turn_count": 0,
            "audit": None,
            "last_activity_at": None,
        }

    interrupted, payload = _is_interrupted(gs)
    if payload is not None:
        # reason/max_amount may themselves reveal the unapproved answer.
        # The full payload is available only from authorized approval routes.
        from src.services.safe_conversation import PENDING_APPROVAL_NOTICE
        payload = {"type": "approval_required", "reason": PENDING_APPROVAL_NOTICE}
    values = gs.values or {}

    # 轮次数 = state 中 HumanMessage 的数量。计算成本低，因为上面的 aget_state 已经取得反序列化后的 state。
    try:
        from langchain_core.messages import HumanMessage
        turn_count = sum(1 for m in (values.get("messages") or []) if isinstance(m, HumanMessage))
    except Exception:
        turn_count = 0

    # HITL 审计信息（Track 2）：仅当 thread 经过 hitl_gate 并记录了审批结果时才存在。
    # 如果 thread 从未触发 HITL，则字段全部为 None。
    audit = None
    if values.get("hitl_submitted_at") or values.get("human_decision_at"):
        audit = {
            "hitl_submitted_at": values.get("hitl_submitted_at"),
            "decided_at": values.get("human_decision_at"),
            "decided_by": values.get("human_decision_by"),
            "decided_by_role": values.get("human_decision_by_role"),
            "decision": values.get("human_decision"),
            "reason": values.get("human_decision_reason"),
        }

    # 最近活动时间 = 最新 checkpoint id 中解析出的 ts。
    # 比再次查询 SQL 更省成本，因为 gs.config 已包含所用的 checkpoint_id。
    last_activity_at = ts_from_checkpoint_id(gs.config.get("configurable", {}).get("checkpoint_id"))

    try:
        messages = await _messages_from_history(graph, cfg)
        if not interrupted:
            audit = await _latest_completed_approval(graph, cfg)
    except Exception:
        logger.exception("Failed to load checkpoint history for thread %s", thread_id)
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Unable to load conversation history")

    return {
        "thread_id": thread_id,
        "messages": messages,
        "is_interrupted": interrupted,
        "interrupt_payload": payload,
        "owner": owner_block,
        "turn_count": turn_count,
        "audit": audit,
        "last_activity_at": last_activity_at,
    }


@router.delete("/{thread_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_thread_endpoint(
    thread_id: str,
    http_request: Request,
    user: User = Depends(get_current_user),
):
    """Delete a conversation. Ownership-gated; admin can delete any."""
    pool = _pool_or_503(http_request)
    owner = await get_thread_owner(pool, thread_id)
    if owner is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Thread not found")
    if owner != user.user_id and user.role != "admin":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Thread belongs to a different user")

    n = await delete_thread(pool, thread_id)
    logger.info("Deleted thread %s (%d checkpoint rows) for user %s", thread_id, n, user.user_id)
    return None
