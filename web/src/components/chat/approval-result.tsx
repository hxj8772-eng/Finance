import type { ThreadAudit } from "@/lib/api-types";

function displayTime(value: string | null): string {
  if (!value) return "未记录";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString("zh-CN");
}

/** 最近一次已完成的人工审批。审批意见不同于触发审批的原因。 */
export function ApprovalResult({ audit }: { audit: ThreadAudit | null }) {
  if (!audit || (audit.decision !== "approved" && audit.decision !== "rejected")) return null;
  const approved = audit.decision === "approved";

  return (
    <div className="mx-4 mt-3 rounded-md border bg-muted/30 px-4 py-3 text-sm md:mx-6" role="status">
      <p className="font-medium">最近一次人工审批：{approved ? "已批准" : "已拒绝"}</p>
      <p className="mt-1 text-muted-foreground">
        审批人：{audit.decided_by || "未记录"}
        {audit.decided_by_role ? `（${audit.decided_by_role}）` : ""}；
        审批时间：{displayTime(audit.decided_at)}
      </p>
      <p className="mt-1 text-muted-foreground">审批人意见（申请人可见）：{audit.reason || "未填写"}</p>
    </div>
  );
}
