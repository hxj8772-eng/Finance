import { NextResponse } from "next/server";
import { ApiError, backendJson } from "@/lib/api";

// JWT 从 httpOnly cookie 由服务端转发；角色由后端验证，不接受前端指定。
export async function GET(request: Request) {
  const docType = new URL(request.url).searchParams.get("doc_type");
  if (!docType || !["10k", "10q", "8k"].includes(docType)) {
    return NextResponse.json({ detail: "Invalid document type" }, { status: 400 });
  }
  try {
    const result = await backendJson(`/rbac/probe?doc_type=${encodeURIComponent(docType)}`);
    return NextResponse.json(result, { headers: { "Cache-Control": "no-store" } });
  } catch (error) {
    if (error instanceof ApiError) {
      return NextResponse.json(
        { detail: error.status >= 500 ? "Permission probe unavailable" : error.detail },
        { status: error.status >= 500 ? 503 : error.status },
      );
    }
    return NextResponse.json({ detail: "Permission probe unavailable" }, { status: 503 });
  }
}
