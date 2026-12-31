import { NextResponse } from "next/server";
import { ApiError, backendJson } from "@/lib/api";
import type { ThreadDetail } from "@/lib/api-types";

export async function GET(
  _request: Request,
  { params }: { params: Promise<{ thread_id: string }> },
) {
  const { thread_id } = await params;
  try {
    // Authorization and thread ownership are checked by FastAPI.
    const data = await backendJson<ThreadDetail>(`/threads/${encodeURIComponent(thread_id)}`);
    return NextResponse.json(data, { headers: { "Cache-Control": "no-store" } });
  } catch (error) {
    if (error instanceof ApiError) {
      return NextResponse.json({ detail: error.detail }, { status: error.status });
    }
    return NextResponse.json({ detail: "Upstream error" }, { status: 502 });
  }
}
