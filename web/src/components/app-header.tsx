"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { LogOut, User } from "lucide-react";
import { toast } from "sonner";

import { Avatar, AvatarFallback } from "@/components/ui/avatar";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { ThemeToggle } from "@/components/theme-toggle";
import type { UserMe } from "@/lib/api-types";

function initials(name: string) {
  return name
    .split(/\s+/)
    .map((p) => p[0])
    .filter(Boolean)
    .slice(0, 2)
    .join("")
    .toUpperCase();
}

function roleVariant(role: string): "default" | "secondary" | "destructive" | "outline" {
  if (role === "admin") return "destructive";
  if (role === "c_level") return "default";
  return "secondary";
}

export function AppHeader() {
  const [me, setMe] = useState<UserMe | null>(null);
  const [identityError, setIdentityError] = useState(false);
  const [signingOut, setSigningOut] = useState(false);

  useEffect(() => {
    let cancelled = false;
    fetch("/api/auth/me", { cache: "no-store" })
      .then((r) => {
        if (!r.ok) throw new Error("身份信息获取失败");
        return r.json() as Promise<UserMe>;
      })
      .then((data) => {
        if (!cancelled) setMe(data);
      })
      .catch(() => { if (!cancelled) setIdentityError(true); });
    return () => {
      cancelled = true;
    };
  }, []);

  async function logout() {
    if (signingOut) return;
    setSigningOut(true);
    try {
      const response = await fetch("/api/auth/logout", { method: "POST" });
      if (!response.ok) throw new Error("退出失败，请重试");
      // 完整页面跳转会销毁当前页面内存中的对话和会话列表。
      window.location.replace("/login");
    } catch {
      setSigningOut(false);
      toast.error("退出失败，请检查服务后重试");
    }
  }

  return (
    <>
    <header className="flex h-14 items-center justify-between gap-4 border-b bg-background px-4 md:px-6">
      <Link href="/chat" className="font-semibold tracking-tight">
        RAG Agent
      </Link>

      <div className="flex items-center gap-2">
        {(me?.role === "admin" || me?.role === "c_level") && (
          <Link
            href="/approvals"
            className="inline-flex h-7 items-center rounded-md px-2.5 text-[0.8rem] font-medium hover:bg-muted hover:text-foreground"
          >
            人工审批
          </Link>
        )}
        {me?.role === "admin" && (
          <Link
            href="/admin"
            className="inline-flex h-7 items-center rounded-md px-2.5 text-[0.8rem] font-medium hover:bg-muted hover:text-foreground"
          >
            Admin
          </Link>
        )}
        <Button variant="outline" size="sm" onClick={logout} disabled={signingOut}>
          {signingOut ? "正在退出…" : "切换账号"}
        </Button>
        <ThemeToggle />
        <DropdownMenu>
          <DropdownMenuTrigger
            className="inline-flex h-7 items-center gap-2 rounded-md px-2 text-[0.8rem] font-medium hover:bg-muted hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/50"
          >
            <Avatar className="h-6 w-6">
              <AvatarFallback className="text-[10px]">
                {me ? initials(me.name) : <User className="h-3 w-3" />}
              </AvatarFallback>
            </Avatar>
            <span className="hidden sm:inline-flex items-center gap-2">
              {me?.name ?? "Loading…"}
              {me && <Badge variant={roleVariant(me.role)}>{me.role}</Badge>}
            </span>
          </DropdownMenuTrigger>
          <DropdownMenuContent align="end" className="w-56">
            <DropdownMenuLabel>
              <div className="flex flex-col">
                <span>{me?.name ?? ""}</span>
                <span className="text-xs font-normal text-muted-foreground">{me?.department ?? ""}</span>
              </div>
            </DropdownMenuLabel>
            <DropdownMenuSeparator />
            <DropdownMenuItem onClick={logout} disabled={signingOut} className="text-destructive focus:text-destructive">
              <LogOut className="mr-2 h-4 w-4" />
              Sign out
            </DropdownMenuItem>
          </DropdownMenuContent>
        </DropdownMenu>
      </div>
    </header>
    <div className="border-b bg-muted/30 px-4 py-2 text-xs leading-relaxed text-muted-foreground md:px-6" aria-live="polite">
      {me ? (
        <>
          <span className="font-medium text-foreground">当前身份：{me.user_id}（{me.role}）</span>
          {" · "}允许的文档类型：{me.permissions.allowed_doc_types.join("、") || "无"}
          {" · "}允许的密级：{me.permissions.allowed_confidentiality.join("、") || "无"}
          <span className="ml-2">（权限来自后端；切换账号需重新登录）</span>
          <span className="ml-2">仅供本地演示，测试账号不适合生产。</span>
        </>
      ) : identityError ? "无法获取身份和权限，请检查登录状态或稍后刷新。" : "正在获取身份和权限…"}
    </div>
    </>
  );
}
