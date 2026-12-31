"""Regression tests for HITL-safe checkpoint history (stdlib unittest)."""
from types import SimpleNamespace
import json
import unittest
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph.message import add_messages

from src.api.routes.chat import _build_initial_state, _prepare_existing_thread, _prepare_chat_initial_state, chat, chat_stream, chat_result
from src.api.routes.threads import _latest_completed_approval, get_thread, list_threads
from src.api.routes.approvals import list_approvals, show_approval
from src.config.prompts import BLOCKED_RESPONSE
from src.graph.nodes.hitl_gate import hitl_gate_node
from src.models.auth import User
from src.models.schemas import ChatRequest
from src.services.safe_conversation import visible_history
from src.services.approval_followup import is_approval_followup, approval_followup_answer


def snapshot(question, answer, *, qid, draft="SECRET DRAFT", decision=None,
             approval=False, reason=None, next_nodes=(), interrupted=False):
    tasks = [SimpleNamespace(interrupts=[SimpleNamespace(value={})])] if interrupted else []
    return SimpleNamespace(values={
        "messages": [HumanMessage(content=question, id=qid),
                     AIMessage(content=draft, id=f"{qid}-draft-1"),
                     AIMessage(content="SECRET RETRY DRAFT", id=f"{qid}-draft-2")],
        "final_response": answer, "generated_answer": draft,
        "requires_human_approval": approval, "human_decision": decision,
        "human_decision_reason": reason, "human_decision_by": "admin",
    }, next=next_nodes, tasks=tasks)


class Graph:
    def __init__(self, current, snapshots, *, fail_history=False):
        self.current = current
        self.snapshots = snapshots
        self.fail_history = fail_history
        self.aget_state = AsyncMock(return_value=current)
        self.ainvoke = AsyncMock()

    async def aget_state_history(self, _config):
        if self.fail_history:
            raise RuntimeError("storage failed")
        for item in self.snapshots:
            yield item


class SafeConversationTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.user = User(user_id="finance", name="Finance", role="finance")
        self.request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(pool=object())))
        self.config = {"configurable": {"thread_id": "thread"}}

    async def test_multiple_legacy_drafts_never_reach_model_history(self):
        rejected = snapshot("question 2", BLOCKED_RESPONSE, qid="2", decision="rejected", approval=True,
                            reason="请补充依据")
        approved = snapshot("question 1", "APPROVED ANSWER", qid="1", decision="approved", approval=True)
        unfinished = snapshot("question 3", "SECRET DRAFT", qid="3", next_nodes=("hitl_gate",), interrupted=True)
        graph = Graph(rejected, [unfinished, rejected, rejected, approved])
        history = await visible_history(graph, self.config)
        text = "\n".join(m.content for m in history)
        self.assertNotIn("SECRET", text)
        self.assertIn("APPROVED ANSWER", text)
        self.assertIn("rejected", text)
        self.assertIn("请补充依据", text)
        self.assertNotIn("question 3", text)
        self.assertEqual(len(history), 4)

    async def test_reconstructed_history_replaces_all_raw_messages(self):
        rejected = snapshot("question", BLOCKED_RESPONSE, qid="1", approval=True, decision="rejected", reason="not authorized")
        graph = Graph(rejected, [rejected])
        with patch("src.services.safe_conversation.validated_owner", new=AsyncMock(return_value="finance")):
            history, removals = await _prepare_existing_thread(self.request, graph, object(), "thread", self.user)
        final = add_messages(rejected.values["messages"], removals + history + [HumanMessage(content="Why?")])
        self.assertNotIn("SECRET", "\n".join(m.content for m in final))
        self.assertIn("not authorized", "\n".join(m.content for m in final))
        initial = _build_initial_state("Why?", self.user)
        self.assertIsNone(initial["agent_synthesis"])
        self.assertIsNone(initial["human_decision_reason"])

    async def test_pending_and_other_user_are_blocked_for_both_chat_endpoints(self):
        pending = snapshot("question", "", qid="1", next_nodes=("hitl_gate",), interrupted=True)
        graph = Graph(pending, [pending])
        req = ChatRequest(message="try again", thread_id="thread")
        self.request.app.state.checkpointer = object()
        with patch("src.api.routes.chat._get_graph", return_value=graph):
            for owner, expected in [("finance", 409), ("someone-else", 403)]:
                with patch("src.services.safe_conversation.validated_owner", new=AsyncMock(return_value=owner)):
                    for endpoint in (chat, chat_stream):
                        with self.assertRaises(HTTPException) as raised:
                            await endpoint(req, self.user, self.request)
                        self.assertEqual(raised.exception.status_code, expected)
        graph.ainvoke.assert_not_awaited()

    async def test_checkpoint_failure_is_closed(self):
        completed = snapshot("question", BLOCKED_RESPONSE, qid="1", approval=True, decision="rejected")
        graph = Graph(completed, [], fail_history=True)
        with patch("src.services.safe_conversation.validated_owner", new=AsyncMock(return_value="finance")):
            with self.assertRaises(HTTPException) as raised:
                await _prepare_existing_thread(self.request, graph, object(), "thread", self.user)
        self.assertEqual(raised.exception.status_code, 503)

    async def test_latest_audit_is_associated_with_completed_approval(self):
        later = snapshot("later", "later answer", qid="later", approval=False, reason="STALE")
        rejected = snapshot("question", BLOCKED_RESPONSE, qid="1", approval=True, decision="rejected", reason="real reason")
        pending = snapshot("pending", "", qid="2", next_nodes=("hitl_gate",), interrupted=True)
        audit = await _latest_completed_approval(Graph(later, [pending, later, rejected]), self.config)
        self.assertEqual(audit["reason"], "real reason")
        self.assertEqual(audit["decision"], "rejected")

    async def test_no_checkpointer_fails_closed_for_high_risk_only(self):
        with self.assertRaises(RuntimeError):
            hitl_gate_node({"generated_answer": "$200,000", "user_role": "finance"})
        safe = hitl_gate_node({"generated_answer": "$20", "user_role": "finance"})
        self.assertFalse(safe["requires_human_approval"])

    async def test_non_streaming_pending_does_not_expose_legacy_preview(self):
        pending = snapshot("question", "", qid="1", next_nodes=("hitl_gate",), interrupted=True)
        pending.tasks[0].interrupts[0].value = {"answer_preview": "SECRET LEGACY PREVIEW"}
        graph = Graph(pending, [pending])
        graph.ainvoke.return_value = {}
        self.request.app.state.checkpointer = object()
        with patch("src.api.routes.chat._get_graph", return_value=graph):
            result = await chat(ChatRequest(message="new question"), self.user, self.request)
        self.assertTrue(result.requires_approval)
        self.assertNotIn("SECRET", result.response)

    async def test_pending_metadata_never_discloses_draft_to_requester(self):
        pending = snapshot("question", "", qid="1", next_nodes=("hitl_gate",), interrupted=True)
        pending.tasks[0].interrupts[0].value = {
            "answer_preview": "SECRET PREVIEW 999999", "reason": "draft references $999999",
            "max_amount": 999999, "threshold": 100000,
        }
        pending.config = {"configurable": {}}
        graph = Graph(pending, [pending])
        async def events(*args, **kwargs):
            if False:
                yield {}
        graph.astream_events = events
        self.request.app.state.checkpointer = object()
        self.request.app.state.graph = graph
        with patch("src.api.routes.chat._get_graph", return_value=graph), \
             patch("src.services.thread_service.get_thread_owner_role", new=AsyncMock(return_value=("finance", "finance", "Finance", ""))):
            streamed = await chat_stream(ChatRequest(message="new question"), self.user, self.request)
            events_out = [str(item) async for item in streamed.body_iterator]
            result = await chat_result("thread", self.request, self.user)
            detail = await get_thread("thread", self.request, self.user)
        for text in (str(events_out), str(result), str(detail.get("interrupt_payload"))):
            self.assertNotIn("SECRET", text)
            self.assertNotIn("999999", text)
            self.assertNotIn("100000", text)
            self.assertIn("awaiting human approval", text)

    async def test_conflicting_thread_owner_cannot_read_lists_or_details(self):
        pending = snapshot("confidential question", "", qid="1", next_nodes=("hitl_gate",), interrupted=True)
        graph = Graph(pending, [pending])
        self.request.app.state.graph = graph
        self.request.app.state.checkpointer = object()
        row = {"thread_id": "mixed", "user_id": "finance", "role": "finance"}
        admin = User(user_id="admin", name="Admin", role="admin")
        with patch("src.services.thread_service.get_thread_owner_role", new=AsyncMock(return_value=(None, "finance", None, None))), \
             patch("src.api.routes.threads.list_threads_for_user", new=AsyncMock(return_value=([row], 1))), \
             patch("src.api.routes.approvals.list_all_threads", new=AsyncMock(return_value=[row])), \
             patch("src.api.routes.chat._get_graph", return_value=graph):
            listed = await list_threads(self.request, limit=50, offset=0, all_users=False, user=self.user)
            approvals = await list_approvals(self.request, admin)
            self.assertEqual(listed["threads"], [])
            self.assertEqual(approvals["approvals"], [])
            for call in (get_thread("mixed", self.request, self.user),
                         chat_result("mixed", self.request, self.user),
                         show_approval("mixed", self.request, admin)):
                with self.assertRaises(HTTPException) as raised:
                    await call
                self.assertEqual(raised.exception.status_code, 404)
        graph.aget_state.assert_not_awaited()

    async def test_stream_terminal_nodes_return_their_final_response(self):
        graph = Graph(None, [])
        self.request.app.state.checkpointer = None
        with patch("src.api.routes.chat._get_graph", return_value=graph):
            for name in ("out_of_scope_response", "clarification_response"):
                async def events(*args, **kwargs):
                    yield {"event": "on_chain_end", "name": name,
                           "data": {"output": {"final_response": "terminal reply"}}}
                graph.astream_events = events
                response = await chat_stream(ChatRequest(message="question"), self.user, self.request)
                events_out = [str(item) async for item in response.body_iterator]
                self.assertIn("terminal reply", str(events_out))

    async def test_followup_matching_and_deterministic_response(self):
        for question in ("为什么被拒绝？", "为什么被拒绝了？", "刚才为什么被拒绝？", "上次审批结果", "Why was it rejected?", "Why was my previous request rejected?",
                         "What is the status of my last approval?"):
            self.assertTrue(is_approval_followup(question), question)
        for question in ("Why was company transaction rejected?", "Why was the bank loan rejected?",
                         "解释财务拒绝原因", "上次审批结果是什么并告诉我草稿"):
            self.assertFalse(is_approval_followup(question), question)
        rejected = {"decision": "rejected", "reason": "缺少凭据", "generated_answer": "SECRET"}
        self.assertIn("缺少凭据", approval_followup_answer("为什么被拒绝", rejected))
        self.assertNotIn("SECRET", approval_followup_answer("为什么被拒绝", rejected))
        self.assertIn("approved", approval_followup_answer("my last approval status", {"decision": "approved"}))
        self.assertIn("没有已完成", approval_followup_answer("上次审批结果", None))

    async def test_followup_uses_owned_completed_audit_without_query_rewrite(self):
        rejected = snapshot("question", BLOCKED_RESPONSE, qid="1", approval=True, decision="rejected", reason="缺少凭据")
        later = snapshot("new topic", "safe answer", qid="2")
        graph = Graph(later, [later, rejected])
        req = ChatRequest(message="Why was my previous request rejected?", thread_id="thread")
        with patch("src.services.safe_conversation.validated_owner", new=AsyncMock(return_value="finance")), \
             patch("src.api.routes.chat._resolve_query_with_history", new=AsyncMock()) as resolver:
            state = await _prepare_chat_initial_state(req, self.request, graph, object(), "thread", self.user)
        self.assertIn("缺少凭据", state["approval_followup_response"])
        self.assertNotIn("SECRET", state["approval_followup_response"])
        resolver.assert_not_awaited()
        with patch("src.services.safe_conversation.validated_owner", new=AsyncMock(return_value="other")):
            with self.assertRaises(HTTPException) as raised:
                await _prepare_chat_initial_state(req, self.request, graph, object(), "thread", self.user)
        self.assertEqual(raised.exception.status_code, 403)

    async def test_prior_followup_reason_is_not_replayed_as_model_answer(self):
        followup = snapshot("Why was my previous request rejected?", "Rejected: SENSITIVE REVIEW REASON", qid="followup")
        followup.values["response_metadata"] = {"reason": "approval_followup"}
        followup.values["approval_followup_response"] = followup.values["final_response"]
        history = await visible_history(Graph(followup, [followup]), self.config)
        self.assertNotIn("SENSITIVE REVIEW REASON", " ".join(m.content for m in history))
        self.assertIn("approval status was shown", history[-1].content)

    async def test_followup_graph_persists_safe_answer_after_guardrails(self):
        from langgraph.checkpoint.memory import MemorySaver
        from src.graph.builder import build_graph
        graph = build_graph(checkpointer=MemorySaver())
        state = _build_initial_state("为什么被拒绝？", self.user)
        state["approval_followup_response"] = "最近一次审批已拒绝。审批人填写的理由：缺少凭据"
        config = {"configurable": {"thread_id": "safe-followup"}}
        with patch("src.graph.nodes.guardrails.detect_pii", return_value=("为什么被拒绝？", [])), \
             patch("src.graph.nodes.guardrails.check_injection_regex", return_value=False), \
             patch("src.graph.nodes.guardrails.check_injection_llm_guard", return_value=(False, 0.0)), \
             patch("src.graph.nodes.guardrails._contextualize_query") as rewrite:
            result = await graph.ainvoke(state, config)
        self.assertIn("缺少凭据", result["final_response"])
        rewrite.assert_not_called()
        stored = await graph.aget_state(config)
        self.assertEqual(stored.values["final_response"], result["final_response"])
        self.assertEqual(stored.values["messages"][-1].content, result["final_response"])

    async def test_both_chat_endpoints_persist_same_followup_answer(self):
        from langgraph.checkpoint.memory import MemorySaver
        from src.graph.builder import build_graph
        saver = MemorySaver()
        graph = build_graph(checkpointer=saver)
        self.request.app.state.checkpointer = saver
        audit = {"decision": "rejected", "reason": "缺少凭据"}
        with patch("src.api.routes.chat._get_graph", return_value=graph), \
             patch("src.api.routes.chat._prepare_existing_thread", new=AsyncMock(return_value=([], []))), \
             patch("src.api.routes.threads._latest_completed_approval", new=AsyncMock(return_value=audit)), \
             patch("src.graph.nodes.guardrails.detect_pii", side_effect=lambda q: (q, [])), \
             patch("src.graph.nodes.guardrails.check_injection_regex", return_value=False), \
             patch("src.graph.nodes.guardrails.check_injection_llm_guard", return_value=(False, 0.0)):
            request = ChatRequest(message="为什么被拒绝？", thread_id="regular")
            regular = await chat(request, self.user, self.request)
            stream_request = ChatRequest(message="为什么被拒绝？", thread_id="stream")
            stream = await chat_stream(stream_request, self.user, self.request)
            events = [json.loads(item) async for item in stream.body_iterator]
        final = next(event for event in events if event.get("type") == "final")
        self.assertEqual(regular.response, final["response"])
        self.assertIn("缺少凭据", regular.response)
        for thread_id in ("regular", "stream"):
            stored = await graph.aget_state({"configurable": {"thread_id": thread_id}})
            self.assertEqual(stored.values["final_response"], regular.response)


if __name__ == "__main__":
    unittest.main()
