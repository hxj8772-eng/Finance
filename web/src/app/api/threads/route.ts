import { NextResponse } from "next/server";
import { ApiError, backendJson } from "@/lib/api";
import type { ThreadList } from "@/lib/api-types";

// Only forward pagination: the sidebar always lists the current user's threads.
export async function GET(request: Request) {
  const url = new URL(request.url);
  const params = new URLSearchParams();
  for (const key of ["limit", "offset"]) {
    const value = url.searchParams.get(key);
    if (value !== null) params.set(key, value);
  }

  try {
    const query = params.toString();
    const data = await backendJson<ThreadList>(`/threads${query ? `?${query}` : ""}`);
    return NextResponse.json(data, { headers: { "Cache-Control": "no-store" } });
  } catch (error) {
    if (error instanceof ApiError) {
      return NextResponse.json({ detail: error.detail }, { status: error.status });
    }
    return NextResponse.json({ detail: "Upstream error" }, { status: 502 });
  }
}
