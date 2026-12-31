import { NextResponse } from "next/server";
import { ApiError, backendJson } from "@/lib/api";
import type { HITLDecisionRequest, HITLDecisionResponse } from "@/lib/api-types";

const headers = { "Cache-Control": "no-store" };

export async function POST(
  request: Request,
  { params }: { params: Promise<{ decision: string }> },
) {
  const { decision } = await params;
  if (decision !== "approve" && decision !== "reject") {
    return NextResponse.json({ detail: "无效的审批操作" }, { status: 404, headers });
  }

  if (!request.headers.get("content-type")?.toLowerCase().startsWith("application/json")) {
    return NextResponse.json({ detail: "请使用 JSON 提交审批" }, { status: 415, headers });
  }

  let body: unknown;
  try {
    body = await request.json();
  } catch {
    return NextResponse.json({ detail: "请求内容不是有效的 JSON" }, { status: 400, headers });
  }
  if (!body || typeof body !== "object" || Array.isArray(body)) {
    return NextResponse.json({ detail: "请求内容格式错误" }, { status: 400, headers });
  }
  const { thread_id, reason } = body as Record<string, unknown>;
  if (typeof thread_id !== "string" || !thread_id.trim() || thread_id.length > 256) {
    return NextResponse.json({ detail: "请提供有效的会话 ID" }, { status: 400, headers });
  }
  if (reason !== undefined && reason !== null && typeof reason !== "string") {
    return NextResponse.json({ detail: "审批原因必须是文本" }, { status: 400, headers });
  }
  const cleanReason = typeof reason === "string" ? reason.trim() : "";
  if (decision === "reject" && !cleanReason) {
    return NextResponse.json({ detail: "拒绝时请填写原因" }, { status: 400, headers });
  }
  const payload: HITLDecisionRequest = { thread_id: thread_id.trim(), reason: cleanReason };

  try {
    const result = await backendJson<HITLDecisionResponse>(`/hitl/${decision}`, {
      method: "POST",
      body: JSON.stringify(payload),
    });
    return NextResponse.json(result, { headers });
  } catch (error) {
    if (error instanceof ApiError) {
      return NextResponse.json({ detail: error.detail }, { status: error.status, headers });
    }
    return NextResponse.json({ detail: "审批操作暂时不可用" }, { status: 502, headers });
  }
}
