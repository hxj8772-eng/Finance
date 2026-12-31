import { NextResponse } from "next/server";
import { ApiError, backendJson } from "@/lib/api";
import type { ApprovalDetail } from "@/lib/api-types";

const headers = { "Cache-Control": "no-store" };

export async function GET(
  _request: Request,
  { params }: { params: Promise<{ thread_id: string }> },
) {
  const { thread_id } = await params;
  try {
    // 审批资格在后端校验，不能依赖浏览器传入的角色。
    const result = await backendJson<ApprovalDetail>(
      `/approvals/${encodeURIComponent(thread_id)}`,
    );
    return NextResponse.json(result, { headers });
  } catch (error) {
    if (error instanceof ApiError) {
      return NextResponse.json({ detail: error.detail }, { status: error.status, headers });
    }
    return NextResponse.json({ detail: "审批详情暂时不可用" }, { status: 502, headers });
  }
}
