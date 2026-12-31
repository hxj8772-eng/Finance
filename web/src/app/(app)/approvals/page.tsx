"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import Link from "next/link";
import { RefreshCw } from "lucide-react";

import { Button } from "@/components/ui/button";

type Approval = {
  thread_id: string;
  requester_user_id: string;
  requester_name?: string | null;
  requester_role: string;
  query: string;
  reason?: string | null;
  max_amount?: number | null;
  threshold?: number | null;
  submitted_at?: string | null;
};

type ApprovalDetail = Approval & {
  draft_answer: string;
  source_files?: string[];
};

async function readResponse<T>(response: Response): Promise<T> {
  const payload: unknown = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = payload && typeof payload === "object" && "detail" in payload
      ? (payload as { detail: unknown }).detail : null;
    const message = typeof detail === "string" ? detail : `HTTP ${response.status}`;
    throw new Error(message);
  }
  return payload as T;
}

function amount(value: number | null | undefined) {
  return value == null ? "未提供" : `$${value.toLocaleString("en-US")}`;
}

function submittedAt(value: string | null | undefined) {
  if (!value) return "未提供";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString("zh-CN");
}

export default function ApprovalsPage() {
  const [approvals, setApprovals] = useState<Approval[]>([]);
  const [loading, setLoading] = useState(true);
  const [listError, setListError] = useState<string | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detail, setDetail] = useState<ApprovalDetail | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState<string | null>(null);
  const [reason, setReason] = useState("");
  const [action, setAction] = useState<"approve" | "reject" | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const detailRequest = useRef(0);
  const actionInFlight = useRef(false);

  const refresh = useCallback(async () => {
    setLoading(true);
    setListError(null);
    try {
      const result = await readResponse<{ approvals: Approval[] }>(
        await fetch("/api/approvals", { cache: "no-store" }),
      );
      setApprovals(result.approvals);
    } catch (error) {
      setListError(error instanceof Error ? error.message : "无法连接审批服务");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    queueMicrotask(() => void refresh());
  }, [refresh]);

  async function selectApproval(id: string) {
    if (actionInFlight.current) return;
    const request = ++detailRequest.current;
    setSelectedId(id);
    setDetail(null);
    setDetailLoading(true);
    setDetailError(null);
    setActionError(null);
    setReason("");
    setNotice(null);
    try {
      const result = await readResponse<ApprovalDetail>(
        await fetch(`/api/approvals/${encodeURIComponent(id)}`, { cache: "no-store" }),
      );
      if (detailRequest.current === request) setDetail(result);
    } catch (error) {
      if (detailRequest.current === request) setDetailError(error instanceof Error ? error.message : "获取审批详情失败");
    } finally {
      if (detailRequest.current === request) setDetailLoading(false);
    }
  }

  async function decide(decision: "approve" | "reject") {
    if (!detail || actionInFlight.current) return;
    if (decision === "reject" && !reason.trim()) {
      setActionError("拒绝时请先填写审批理由。");
      return;
    }
    const label = decision === "approve" ? "批准" : "拒绝";
    if (!window.confirm(`确定${label}这条审批吗？提交后流程将继续，此操作无法在此页面撤销。`)) return;
    actionInFlight.current = true;
    setAction(decision);
    setActionError(null);
    try {
      const result = await readResponse<{ status: string }>(
        await fetch(`/api/hitl/${decision}`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ thread_id: detail.thread_id, reason: reason.trim() || null }),
        }),
      );
      if (result.status !== (decision === "approve" ? "approved" : "rejected")) {
        throw new Error("服务返回的审批状态异常，请刷新列表核实。");
      }
      setApprovals((items) => items.filter((item) => item.thread_id !== detail.thread_id));
      setDetail(null);
      setSelectedId(null);
      setReason("");
      setNotice(`已${label}。申请人可切回原账号，在历史会话中查看处理结果。`);
      await refresh();
    } catch (error) {
      setActionError(error instanceof Error ? error.message : "审批请求失败，请刷新后核实状态");
    } finally {
      actionInFlight.current = false;
      setAction(null);
    }
  }

  return (
    <div className="mx-auto w-full max-w-6xl flex-1 px-4 py-6 md:px-6">
      <div className="mb-5 flex flex-wrap items-start justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold">人工审批</h1>
          <p className="mt-1 text-sm text-muted-foreground">查看当前账号有权处理的申请，审核回答草稿后决定是否继续。</p>
        </div>
        <div className="flex gap-2">
          <Button variant="outline" size="sm" onClick={() => void refresh()} disabled={loading || !!action}>
            <RefreshCw className="mr-1.5 h-4 w-4" />刷新列表
          </Button>
          <Button variant="outline" size="sm" render={<Link href="/chat" />}>返回聊天</Button>
        </div>
      </div>

      {notice && <p role="status" className="mb-4 rounded-md border border-green-300 bg-green-50 p-3 text-sm text-green-900">{notice}</p>}
      <div className="grid gap-4 md:grid-cols-[minmax(220px,320px)_1fr]">
        <section className="rounded-lg border p-4" aria-label="待审批列表">
          <h2 className="mb-3 font-medium">待审批（{approvals.length}）</h2>
          {loading && <p className="text-sm text-muted-foreground">正在加载…</p>}
          {listError && <p role="alert" className="text-sm text-destructive">加载失败：{listError}。请检查权限或稍后重试。</p>}
          {!loading && !listError && approvals.length === 0 && <p className="text-sm text-muted-foreground">当前没有可审批的申请。</p>}
          <div className="space-y-2">
            {approvals.map((item) => (
              <button key={item.thread_id} type="button" disabled={!!action} onClick={() => void selectApproval(item.thread_id)}
                className={`w-full rounded-md border p-3 text-left text-sm hover:bg-accent disabled:opacity-60 ${selectedId === item.thread_id ? "border-primary bg-accent" : ""}`}>
                <span className="block break-words font-medium">{item.query || "未提供问题"}</span>
                <span className="mt-1 block text-xs text-muted-foreground">{item.requester_user_id} · {item.requester_role}</span>
                <span className="mt-1 block text-xs text-muted-foreground">{submittedAt(item.submitted_at)}</span>
              </button>
            ))}
          </div>
        </section>

        <section className="min-w-0 rounded-lg border p-4 md:p-5" aria-label="审批详情">
          {!selectedId && <p className="text-sm text-muted-foreground">选择左侧申请以查看详情。</p>}
          {detailLoading && <p className="text-sm text-muted-foreground">正在加载审批详情…</p>}
          {detailError && <p role="alert" className="text-sm text-destructive">加载详情失败：{detailError}。申请可能已被处理，请刷新列表。</p>}
          {detail && <div className="space-y-5">
            <div>
              <h2 className="font-semibold">审批详情</h2>
              <p className="mt-1 break-all text-xs text-muted-foreground">会话 ID：{detail.thread_id}</p>
            </div>
            <dl className="grid gap-3 text-sm sm:grid-cols-2">
              <div><dt className="text-muted-foreground">申请人 / 角色</dt><dd>{detail.requester_name || detail.requester_user_id}（{detail.requester_role}）</dd></div>
              <div><dt className="text-muted-foreground">提交时间</dt><dd>{submittedAt(detail.submitted_at)}</dd></div>
              <div><dt className="text-muted-foreground">识别金额</dt><dd>{amount(detail.max_amount)}</dd></div>
              <div><dt className="text-muted-foreground">审批阈值</dt><dd>{amount(detail.threshold)}</dd></div>
            </dl>
            <div><h3 className="text-sm font-medium">申请问题（可能经过改写）</h3><p className="mt-1 whitespace-pre-wrap break-words text-sm">{detail.query || "未提供"}</p></div>
            <div><h3 className="text-sm font-medium">触发原因</h3><p className="mt-1 whitespace-pre-wrap break-words text-sm">{detail.reason || "未提供"}</p></div>
            <div><h3 className="text-sm font-medium">回答草稿</h3><p className="mt-2 max-h-80 overflow-y-auto whitespace-pre-wrap break-words rounded-md bg-muted p-3 text-sm">{detail.draft_answer || "未提供回答草稿"}</p></div>
            {detail.source_files && detail.source_files.length > 0 && <div><h3 className="text-sm font-medium">来源文件</h3><ul className="mt-1 list-inside list-disc break-all text-sm text-muted-foreground">{detail.source_files.map((file) => <li key={file}>{file}</li>)}</ul></div>}
            <div>
              <label htmlFor="decision-reason" className="text-sm font-medium">审批理由（拒绝时必填）</label>
              <textarea id="decision-reason" value={reason} onChange={(event) => setReason(event.target.value)} disabled={!!action} rows={3}
                className="mt-2 w-full rounded-md border bg-background p-2 text-sm disabled:opacity-60" placeholder="填写你的审核意见" />
              <p className="mt-1 text-xs text-muted-foreground">审批理由会对申请人显示，请勿填写敏感信息。批准或拒绝后流程将继续；提交后不能在此页面撤销。</p>
            </div>
            {actionError && <p role="alert" className="text-sm text-destructive">操作失败：{actionError}。请刷新列表核实状态后再重试。</p>}
            <div className="flex flex-wrap gap-2">
              <Button onClick={() => void decide("approve")} disabled={!!action}>{action === "approve" ? "正在批准…" : "批准"}</Button>
              <Button variant="destructive" onClick={() => void decide("reject")} disabled={!!action}>{action === "reject" ? "正在拒绝…" : "拒绝"}</Button>
            </div>
          </div>}
        </section>
      </div>
    </div>
  );
}
