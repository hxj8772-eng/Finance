"""financebench chat — REPL by default (Phase 2); --no-stream for one-shot scripting."""

from __future__ import annotations

import time
from pathlib import Path

import typer
from prompt_toolkit import PromptSession
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.history import FileHistory
from rich.markdown import Markdown

from cli import credentials, slash
from cli.api_client import APIClient, APIError
from cli.render import (
    console,
    render_error,
    render_final_footer,
    render_info,
    render_response,
    render_success,
)
from cli.sse_consumer import render_chat_stream

HISTORY_PATH = Path.home() / ".financebench" / "history"


def chat(
    message: str = typer.Argument(None, help="One-shot query. Omit to enter the REPL."),
    no_stream: bool = typer.Option(
        False,
        "--no-stream",
        help="Use the non-streaming /v1/chat endpoint. Useful for scripting; REPL is the default otherwise.",
    ),
    thread_id: str = typer.Option(None, "--thread-id", help="Continue an existing thread"),
) -> None:
    """Chat with the agent. REPL by default; pass a message + --no-stream for one-shot."""
    creds = credentials.load()
    if creds is None:
# M1 反馈（0.1.0）：硬编码的 `-u analyst` 示例会让使用其他 profile 的用户困惑。
# 改为通用提示并列出可用的开发用户，使用户不受 FB_PROFILE 设置影响，都能选择正确账号。
        render_error(
            "Not logged in. Run:  financebench login -u <username>\n\n"
            "Available dev accounts: analyst | finance | hr | clevel | admin"
        )
        raise typer.Exit(1)

    if message and no_stream:
        _one_shot_non_streaming(message, thread_id)
        return
    if message and not no_stream:
        _one_shot_streaming(message, thread_id)
        return

    _repl(creds)


def _one_shot_non_streaming(message: str, thread_id: str | None) -> None:
    client = APIClient()
    try:
        body: dict = {"message": message}
        if thread_id:
            body["thread_id"] = thread_id
        render_info(f"Querying {client.base_url}/v1/chat (non-streaming) ...")
        resp = client.post("/v1/chat", body)
    except APIError as e:
        if e.status_code == 401:
            render_error("Auth expired. Run: financebench login")
        else:
            render_error(f"Chat failed: {e.message}")
        raise typer.Exit(1)
    finally:
        client.close()

    render_response(
        text=resp.get("response", ""),
        sources=resp.get("sources", []),
        confidence=resp.get("confidence"),
    )
    render_final_footer({
        "sources": [],
        "confidence": None,
        "cost_usd": resp.get("cost_usd"),
        "tokens": resp.get("tokens"),
    })


def _one_shot_streaming(message: str, thread_id: str | None) -> None:
    client = APIClient()
    try:
        body: dict = {"message": message}
        if thread_id:
            body["thread_id"] = thread_id
        render_chat_stream(client.stream_chat(body))
    except APIError as e:
        if e.status_code == 401:
            render_error("Auth expired. Run: financebench login")
        else:
            render_error(f"Chat failed: {e.message}")
        raise typer.Exit(1)
    finally:
        client.close()


def _wait_or_fail_clean(base_url: str) -> None:
    """Probe /v1/health with a short timeout before any heavier auth call.

    If the backend is unreachable or mid-boot (TCP RST window during
    lifespan startup on macOS Docker Desktop), render a clean message
    and exit instead of dumping the raw httpx connection traceback.
    """
    import httpx

    try:
        r = httpx.get(f"{base_url}/v1/health", timeout=5.0)
        if r.status_code == 200:
            return
        render_error(
            f"Backend at {base_url} returned HTTP {r.status_code} on /v1/health. "
            f"Run `financebench setup` to (re)bring up the stack."
        )
        raise typer.Exit(1)
    except typer.Exit:
        raise
    except Exception:  # noqa: BLE001
        render_error(
            f"Backend at {base_url} is not reachable. If you just ran "
            f"`docker compose up`, wait ~3 min for first-boot model download "
            f"to finish. Otherwise run `financebench setup`."
        )
        raise typer.Exit(1)


def _prewarm(client: APIClient) -> None:
    """Force the backend to lazy-load the BGE reranker + sparse embedder before
    the user's first query, so first-query latency matches subsequent queries
    (Phase 1 feedback)."""
    try:
        with console.status("Pre-warming backend models (BGE reranker, sparse embedder)...", spinner="dots"):
            client.get("/v1/warm", auth_required=False)
    except APIError as e:
        render_info(f"Pre-warm skipped: {e.message}")
    except Exception as e:  # noqa: BLE001
        render_info(f"Pre-warm skipped: {e}")


def _repl(creds: dict) -> None:
    user_id = creds.get("user_id", "?")
    base_url = creds.get("base_url", "http://localhost:8000")

# 0.1.3：执行任何认证请求前，先快速检查服务是否可达。此前用户刚运行完
# `docker compose up -d --build` 就执行 `financebench chat` 时，CLI 会输出约 700 行 httpx traceback：
# uvicorn 虽已绑定 8000 端口，但应用 lifespan 尚未结束（BGE 下载约需 3 分钟）；
# 这段时间内，macOS Docker Desktop 会返回 TCP RST。
    _wait_or_fail_clean(base_url)

    client = APIClient(base_url=base_url, token=creds.get("token"))

    role = "?"
    try:
        me = client.get("/v1/auth/me")
        role = me.get("role", "?")
    except APIError as e:
        render_error(f"Could not load identity from {base_url}: {e.message}")
        client.close()
        raise typer.Exit(1)
    except Exception as e:  # noqa: BLE001
        render_error(
            f"Backend at {base_url} reset the connection mid-request. "
            f"It's likely still starting up. Wait 30s and retry, or run "
            f"`docker compose -f compose.minimal.yml logs api --tail 50`."
        )
        client.close()
        raise typer.Exit(1) from e

# 获取后端版本信息以显示在启动横幅中。尽力获取即可——即使 /version 不可达，
# 横幅仍会显示，只是版本位置使用“?”占位。
    api_version = api_semver = api_git_sha = None
    try:
        v = client.get("/version", auth_required=False)
        api_version = v.get("api_version")
        api_semver = v.get("semver")
        api_git_sha = v.get("git_sha")
    except Exception:  # noqa: BLE001
        pass

    profile = credentials.current_profile()

    from cli.render import render_startup_banner
    render_startup_banner(
        backend_url=base_url,
        api_version=api_version,
        api_semver=api_semver,
        api_git_sha=api_git_sha,
        user_id=user_id,
        role=role,
        profile=profile,
    )

# Bug B（审计）：REPL 启动时将 JWT 固定到会话状态，确保后续 slash 命令访问后端时，
# 使用的身份与用户登录时看到的一致。否则，过期或被并发覆盖的 profile 文件可能导致
# slash 命令使用的身份与 REPL 提示符标签不一致。
    session_state = slash.ChatSession(
        user_id=user_id, role=role, base_url=base_url, token=creds.get("token")
    )

    _prewarm(client)

    HISTORY_PATH.parent.mkdir(mode=0o700, exist_ok=True)
    prompt_session: PromptSession = PromptSession(history=FileHistory(str(HISTORY_PATH)))

    if profile == "default":
        console.print(
            "[dim]Tip: export FB_PROFILE=admin (or any name) in different terminals "
            "to keep separate identities for the multi-party HITL demo.[/dim]"
        )
    console.print("[dim]Type a question, or /help for slash commands. Ctrl+D to exit.[/dim]")

    while True:
        prompt_text = HTML(f"<ansicyan>{session_state.prompt_label}</ansicyan>&gt; ")
        try:
            text = prompt_session.prompt(prompt_text)
        except (EOFError, KeyboardInterrupt):
            render_info("Bye.")
            break

        text = text.strip()
        if not text:
            continue

        if text.startswith("/"):
            if not slash.handle(text, session_state):
                break
# /role 可能已更改凭证，因此重新加载客户端 token。会话状态中的 `token` 是权威来源（Bug B 修复）；
# 只有 slash 命令没有更新它时，才回退到磁盘文件。
            if session_state.user_id != user_id or session_state.role != role:
                user_id = session_state.user_id
                role = session_state.role
                client.close()
                new_token = session_state.token or (credentials.load() or {}).get("token")
                client = APIClient(base_url=base_url, token=new_token)
            continue

        _run_turn(client, text, session_state)

    client.close()


def _run_turn(client: APIClient, message: str, session: slash.ChatSession) -> None:
    body: dict = {"message": message}
    if session.thread_id:
        body["thread_id"] = session.thread_id
    try:
        terminal = render_chat_stream(client.stream_chat(body))
    except APIError as e:
        if e.status_code == 401:
            render_error("Auth expired. Run: financebench login (or use /role <name>)")
            return
        render_error(f"Chat failed: {e.message}")
        return

    session.turn_count += 1
    if terminal.get("thread_id"):
        session.thread_id = terminal["thread_id"]
    cost = terminal.get("cost_usd") or 0.0
    tokens = terminal.get("tokens") or {}
    session.session_cost_usd += float(cost)
    session.session_tokens_in += int(tokens.get("input", 0))
    session.session_tokens_out += int(tokens.get("output", 0))

# 记录每轮的可观测性数据，供 /thread show 和 /timings 使用。
# 根据 M1 测试反馈（“/thread show 信息太少”）在 0.1.2 中补充了这些数据；最多保留最近 50 轮以限制内存占用。
    session.history.append({
        "turn": session.turn_count,
        "query_preview": message[:80],
        "cost_usd": float(cost),
        "tokens_in": int(tokens.get("input", 0)),
        "tokens_out": int(tokens.get("output", 0)),
        "wall_clock_s": terminal.get("wall_clock_s"),
        "stage_timings_ms": terminal.get("stage_timings_ms") or {},
        "confidence": terminal.get("confidence"),
        "n_sources": len(terminal.get("sources") or []),
        "thread_id": session.thread_id,
    })
    if len(session.history) > 50:
        session.history = session.history[-50:]

    if terminal.get("type") in ("pending_approval", "hitl_interrupt"):
        _wait_for_approval(client, terminal)


def _wait_for_approval(client: APIClient, pending_event: dict) -> None:
    """Phase 3.5: requester poll-waits for an authorized approver to release
    the answer (or reject). Polls /v1/chat/result/{thread_id} every 3s for up
    to 5 minutes. Ctrl+C drops out cleanly; the pause stays alive in Postgres."""
    thread_id = pending_event.get("thread_id")
    if not thread_id:
        render_error("No thread_id in pending event; can't poll.")
        return

    approvers = pending_event.get("approvers") or []
    approver_str = ", ".join(approvers) if approvers else "an authorized role"

    console.print()
    poll_interval_s = 3
    max_wait_s = 300

    started = time.monotonic()
    try:
        with console.status(
            f"Waiting for approval by {approver_str}... "
            f"(thread {thread_id[:8]}..., Ctrl+C to drop)",
            spinner="dots",
        ) as status_ui:
            while time.monotonic() - started < max_wait_s:
                time.sleep(poll_interval_s)
                try:
                    resp = client.get(f"/v1/chat/result/{thread_id}")
                except APIError as e:
                    render_error(f"Poll failed: {e.message}")
                    return
                st = resp.get("status")
                if st in ("approved", "ready"):
                    status_ui.stop()
                    console.print()
                    decision = resp.get("decision") or {}
                    decided_by = decision.get("decided_by")
                    decided_by_role = decision.get("decided_by_role")
                    decided_at = decision.get("decided_at")
                    reason = (decision.get("reason") or "").strip()
# Bug E（审计）：面向请求者时使用 “Released”，而不是 “Approved”。
# 流程动作（审批人释放草稿）与答复内容中的动作含义不同（AI 可能会说“我无法批准这笔费用”），
# 在同一面板混用会让测试人员困惑。
                    if decided_by:
                        suffix = f" by {decided_by} ({decided_by_role})" if decided_by_role else f" by {decided_by}"
                        suffix += f" at {decided_at}" if decided_at else ""
                        render_success(f"Draft released{suffix}:")
                        if reason:
                            console.print(f"[dim]Approver note:[/dim] {reason}")
                    else:
                        render_success("Draft released:")
                    response_text = (resp.get("response") or "").strip()
                    if response_text:
                        console.print(Markdown(response_text))
                    render_final_footer({
                        "sources": resp.get("sources") or [],
                        "confidence": resp.get("confidence"),
                    })
                    return
                if st == "rejected":
                    status_ui.stop()
                    console.print()
                    decision = resp.get("decision") or {}
                    decided_by = decision.get("decided_by")
                    decided_by_role = decision.get("decided_by_role")
                    decided_at = decision.get("decided_at")
                    reason = (decision.get("reason") or "").strip()
                    if decided_by:
                        suffix = f" by {decided_by} ({decided_by_role})" if decided_by_role else f" by {decided_by}"
                        suffix += f" at {decided_at}" if decided_at else ""
                        render_info(f"Draft withheld{suffix}.")
                    else:
                        render_info("Draft withheld by approver.")
                    if reason:
                        console.print(f"[yellow]Reason:[/yellow] {reason}")
                    response_text = (resp.get("response") or "").strip()
                    if response_text:
                        console.print(Markdown(response_text))
                    return
# status == "pending”时继续等待。
# 已超时。
        render_info(
            f"Timed out after {max_wait_s}s waiting for approval. The pause "
            f"is still alive in Postgres -- resume later with: financebench "
            f"chat (will pick up if no new turn) or check `financebench threads show {thread_id}`."
        )
    except KeyboardInterrupt:
        render_info(
            f"Wait cancelled. Approval pause remains; check back with "
            f"`financebench threads show {thread_id}`."
        )
