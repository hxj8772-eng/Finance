"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Plus, RefreshCw } from "lucide-react";

import { Button } from "@/components/ui/button";
import { ChatInput } from "@/components/chat/chat-input";
import { ChatMessage } from "@/components/chat/chat-message";
import { ApprovalResult } from "@/components/chat/approval-result";
import { RbacProbe } from "@/components/chat/rbac-probe";
import { useStreamChat, type ChatTurn } from "@/hooks/use-stream-chat";
import type { ThreadAudit, ThreadDetail, ThreadList, ThreadSummary } from "@/lib/api-types";

const EXAMPLES = [
  "What was Apple's total revenue in fiscal year 2023?",
  "What is the maximum daily travel expense allowed?",
  "Summarize Microsoft's FY2023 operating income drivers",
];

export default function ChatPage() {
  const { messages, threadId, isStreaming, send, abort, reset, hydrate } = useStreamChat();
  const [threads, setThreads] = useState<ThreadSummary[]>([]);
  const [historyLoading, setHistoryLoading] = useState(true);
  const [historyError, setHistoryError] = useState<string | null>(null);
  const [openingThread, setOpeningThread] = useState<string | null>(null);
  const [openError, setOpenError] = useState<string | null>(null);
  const [interrupted, setInterrupted] = useState(false);
  const [historyInterruptReason, setHistoryInterruptReason] = useState<string | null>(null);
  const [audit, setAudit] = useState<ThreadAudit | null>(null);
  const [draftKey, setDraftKey] = useState(0);
  const endRef = useRef<HTMLDivElement>(null);

  const refreshThreads = useCallback(async () => {
    setHistoryLoading(true);
    setHistoryError(null);
    try {
      const response = await fetch("/api/threads", { cache: "no-store" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const result = (await response.json()) as ThreadList;
      setThreads(result.threads);
    } catch (error) {
      setHistoryError(error instanceof Error ? error.message : "请求失败");
    } finally {
      setHistoryLoading(false);
    }
  }, []);

  // Refresh on initial load and after each streaming response has finished.
  useEffect(() => {
    let active = true;
    if (!isStreaming) queueMicrotask(() => { if (active) void refreshThreads(); });
    return () => { active = false; };
  }, [isStreaming, refreshThreads]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages]);

  async function openThread(id: string) {
    if (isStreaming || openingThread) return;
    setOpeningThread(id);
    setOpenError(null);
    try {
      const response = await fetch(`/api/threads/${encodeURIComponent(id)}`, { cache: "no-store" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const detail = (await response.json()) as ThreadDetail;
      const turns: ChatTurn[] = detail.messages.map((message, index) => ({
        id: `history_${id}_${index}`,
        role: message.role,
        content: message.content,
        sources: message.sources,
        confidence: message.confidence,
        status: "done",
      }));
      hydrate(turns, detail.thread_id);
      setAudit(detail.audit ?? null);
      setInterrupted(detail.is_interrupted);
      setHistoryInterruptReason(detail.is_interrupted ? detail.interrupt_payload?.reason ?? null : null);
      setDraftKey((key) => key + 1);
    } catch (error) {
      setOpenError(error instanceof Error ? error.message : "请求失败");
    } finally {
      setOpeningThread(null);
    }
  }

  function newThread() {
    if (isStreaming || openingThread) return;
    reset();
    setAudit(null);
    setInterrupted(false);
    setHistoryInterruptReason(null);
    setOpenError(null);
    setDraftKey((key) => key + 1);
  }

  const empty = messages.length === 0;
  const blocked = isStreaming || openingThread !== null;
  const needsApproval = interrupted || messages.some((message) => message.status === "interrupted");
  const interruptReason = messages.find((message) => message.status === "interrupted")?.interrupt?.reason ?? historyInterruptReason;

  return (
    <div className="flex min-h-0 flex-1 flex-col md:flex-row">
      <aside className="flex max-h-48 flex-col border-b bg-muted/30 md:max-h-none md:w-64 md:shrink-0 md:border-b-0 md:border-r" aria-label="历史会话">
        <div className="flex items-center justify-between px-4 py-3">
          <h2 className="text-sm font-medium">历史会话</h2>
          <Button variant="ghost" size="icon" onClick={() => void refreshThreads()} disabled={historyLoading} aria-label="刷新历史会话">
            <RefreshCw className="h-4 w-4" />
          </Button>
        </div>
        <div className="flex-1 overflow-y-auto px-2 pb-2">
          {historyLoading && threads.length === 0 && <p className="px-2 py-2 text-sm text-muted-foreground">正在加载…</p>}
          {historyError && <p className="px-2 py-2 text-sm text-destructive" role="alert">加载失败：{historyError}。请点击刷新重试。</p>}
          {!historyLoading && !historyError && threads.length === 0 && <p className="px-2 py-2 text-sm text-muted-foreground">还没有历史会话</p>}
          {threads.map((thread) => (
            <button
              key={thread.thread_id}
              type="button"
              onClick={() => void openThread(thread.thread_id)}
              disabled={blocked}
              aria-current={thread.thread_id === threadId ? "true" : undefined}
              className={`mb-1 block w-full rounded-md px-3 py-2 text-left text-sm hover:bg-accent disabled:cursor-not-allowed disabled:opacity-60 ${thread.thread_id === threadId ? "bg-accent" : ""}`}
            >
              <span className="block truncate">{thread.title || "未命名会话"}</span>
              {thread.is_interrupted && <span className="text-xs text-muted-foreground">待人工审批</span>}
            </button>
          ))}
        </div>
      </aside>

      <section className="flex min-w-0 flex-1 flex-col">
        <div className="flex items-center justify-between border-b px-4 py-2 md:px-6">
          <h1 className="text-sm font-medium text-muted-foreground">{empty ? "新会话" : "对话"}</h1>
          <Button variant="ghost" size="sm" onClick={newThread} disabled={blocked || (empty && !threadId)}>
            <Plus className="mr-1.5 h-4 w-4" />
            新建会话
          </Button>
        </div>

        <RbacProbe />

        {!needsApproval && <ApprovalResult audit={audit} />}

        {openError && <p className="px-4 py-2 text-sm text-destructive" role="alert">打开历史会话失败：{openError}</p>}
        {openingThread && <p className="px-4 py-2 text-sm text-muted-foreground">正在打开会话…</p>}
        {needsApproval && <p className="px-4 py-2 text-sm text-amber-700" role="status">此会话正在等待人工审批，请联系有权限的审批人在顶部「人工审批」中处理。处理后可刷新页面并从历史会话查看结果。{interruptReason && <> 触发审批的原因：{interruptReason}。</>}{threadId && <> 会话编号：{threadId}</>}</p>}

        <div className="flex-1 overflow-y-auto">
          <div className="mx-auto max-w-3xl px-4 py-6 md:px-6">
            {empty ? <EmptyState onPick={(text) => void send(text)} disabled={blocked || needsApproval} /> : (
              <div className="space-y-6">
                {messages.map((message) => <ChatMessage key={message.id} turn={message} />)}
                <div ref={endRef} />
              </div>
            )}
          </div>
        </div>

        <div className="border-t bg-background">
          <div className="mx-auto max-w-3xl px-4 py-3 md:px-6">
            <ChatInput key={draftKey} onSend={send} onAbort={abort} isStreaming={isStreaming} disabled={openingThread !== null || needsApproval} />
            <p className="mt-2 text-center text-[11px] text-muted-foreground">
              Answers are grounded in retrieved documents with hallucination checking. Verify high-stakes figures against the source PDF.
            </p>
          </div>
        </div>
      </section>
    </div>
  );
}

function EmptyState({ onPick, disabled }: { onPick: (text: string) => void; disabled: boolean }) {
  return (
    <div className="flex flex-col items-center gap-6 py-16 text-center">
      <div>
        <h2 className="text-2xl font-semibold tracking-tight">Ask the RAG agent</h2>
        <p className="mt-2 text-sm text-muted-foreground">RBAC-scoped Q&amp;A over your financial documents. Try one of these:</p>
      </div>
      <div className="grid w-full max-w-2xl gap-2 sm:grid-cols-2">
        {EXAMPLES.map((example) => (
          <button key={example} disabled={disabled} onClick={() => onPick(example)} className="rounded-lg border bg-background p-3 text-left text-sm transition hover:bg-accent hover:text-accent-foreground disabled:cursor-not-allowed disabled:opacity-60">
            {example}
          </button>
        ))}
      </div>
    </div>
  );
}
