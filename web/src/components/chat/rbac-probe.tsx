"use client";

import { useState } from "react";
import { Button } from "@/components/ui/button";

type DocumentType = "10k" | "10q" | "8k";
type ProbeResult = {
  doc_type: DocumentType;
  role: string;
  allowed: boolean;
  accessible_chunk_count: number;
};

export function RbacProbe() {
  const [docType, setDocType] = useState<DocumentType>("10q");
  const [result, setResult] = useState<ProbeResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  async function check() {
    if (loading) return;
    setLoading(true);
    setResult(null);
    setError(null);
    try {
      const response = await fetch(`/api/rbac/probe?doc_type=${encodeURIComponent(docType)}`, { cache: "no-store" });
      if (!response.ok) throw new Error(`请求失败（HTTP ${response.status}），请检查服务后重试。`);
      setResult(await response.json() as ProbeResult);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "验证失败，请检查服务后重试。");
    } finally {
      setLoading(false);
    }
  }

  return (
    <details className="border-b bg-muted/20 px-4 py-2 text-sm md:px-6">
      <summary className="cursor-pointer font-medium">权限验证演示</summary>
      <p className="mt-2 text-xs leading-relaxed text-muted-foreground">
        选择文档类型，查看当前账号按权限过滤后可见的知识库片段数量。该验证不调用大模型，也不代表实际问答结果。
      </p>
      <div className="mt-2 flex flex-wrap items-center gap-2">
        <label htmlFor="rbac-document-type" className="text-xs">文档类型</label>
        <select
          id="rbac-document-type"
          value={docType}
          disabled={loading}
          onChange={(event) => { setDocType(event.target.value as DocumentType); setResult(null); setError(null); }}
          className="h-7 rounded-md border bg-background px-2 text-xs"
        >
          <option value="10k">10-K（年报）</option>
          <option value="10q">10-Q（季报）</option>
          <option value="8k">8-K（重大事项）</option>
        </select>
        <Button type="button" size="sm" variant="outline" onClick={() => void check()} disabled={loading}>
          {loading ? "验证中…" : "验证当前权限"}
        </Button>
      </div>
      {error && <p className="mt-2 text-xs text-destructive" role="alert">{error}</p>}
      {result && (
        <p className="mt-2 text-xs" role="status">
          当前角色：{result.role}；{result.doc_type.toUpperCase()}：{result.allowed ? "文档类型在权限范围内" : "文档类型不在权限范围内"}；可见片段：{result.accessible_chunk_count}。
          {result.allowed && result.accessible_chunk_count === 0 && " 当前权限下没有匹配片段。"}
        </p>
      )}
    </details>
  );
}
