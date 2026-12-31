import { NextResponse } from "next/server";
import { ApiError, backendJson } from "@/lib/api";
import type { ApprovalList } from "@/lib/api-types";

const headers = { "Cache-Control": "no-store" };

export async function GET() {
  try {
    // 后端根据服务端 Cookie 中的 JWT 过滤可审批的申请。
    const result = await backendJson<ApprovalList>("/approvals");
    return NextResponse.json(result, { headers });
  } catch (error) {
    if (error instanceof ApiError) {
      return NextResponse.json({ detail: error.detail }, { status: error.status, headers });
    }
    return NextResponse.json({ detail: "审批列表暂时不可用" }, { status: 502, headers });
  }
}
