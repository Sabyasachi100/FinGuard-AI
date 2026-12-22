"use client";

import React, { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Loader2, LogOut, ShieldCheck, UserCircle2, X } from "lucide-react";
import { apiFetch, setStoredToken } from "@/lib/api";

interface UserInfo {
  id: number;
  email: string;
  full_name: string;
  role: string;
}

const DEMO_CREDENTIALS = [
  { label: "Fraud Analyst", email: "analyst@finguard.demo", pw: "FinGuardDemo123!", role: "analyst" },
  { label: "Risk Lead / Admin", email: "admin@finguard.demo", pw: "FinGuardAdmin123!", role: "admin" },
  { label: "Read-Only Viewer", email: "viewer@finguard.demo", pw: "FinGuardView123!", role: "viewer" },
];

export function DemoAuthControl() {
  const qc = useQueryClient();
  const [open, setOpen] = useState(false);
  const [email, setEmail] = useState("analyst@finguard.demo");
  const [password, setPassword] = useState("FinGuardDemo123!");
  const [err, setErr] = useState<string | null>(null);

  const meQuery = useQuery<UserInfo | null>({
    queryKey: ["auth-me"],
    queryFn: async () => {
      try {
        return await apiFetch<UserInfo>("/api/auth/me");
      } catch {
        return null;
      }
    },
    retry: false,
  });

  const loginMutation = useMutation({
    mutationFn: (creds: { email: string; password: string }) =>
      apiFetch<{ access_token: string; user: UserInfo }>("/api/auth/login", {
        method: "POST",
        body: JSON.stringify(creds),
      }),
    onSuccess: (res) => {
      setStoredToken(res.access_token);
      setErr(null);
      setOpen(false);
      qc.invalidateQueries({ queryKey: ["auth-me"] });
    },
    onError: (e) => setErr((e as Error).message),
  });

  const handleLogout = () => {
    setStoredToken(null);
    qc.setQueryData(["auth-me"], null);
  };

  const user = meQuery.data;

  return (
    <>
      {user ? (
        <div className="flex items-center gap-1.5">
          <span
            className="hidden lg:inline-flex items-center gap-1.5 rounded-full border border-accent/30 bg-accent/10 px-2.5 py-1 text-[11px] font-medium text-accent"
            title={user.email}
          >
            <ShieldCheck className="h-3.5 w-3.5" />
            <span className="capitalize">{user.role}</span>
          </span>
          <button
            onClick={handleLogout}
            className="inline-flex h-9 w-9 items-center justify-center rounded-lg border border-borderline bg-elevated text-muted transition hover:border-rose-500/40 hover:text-rose-400"
            title={`Sign out (${user.email})`}
            aria-label="Sign out"
          >
            <LogOut className="h-4 w-4" />
          </button>
        </div>
      ) : (
        <button
          onClick={() => setOpen(true)}
          className="inline-flex items-center gap-1.5 rounded-lg border border-borderline bg-elevated px-2.5 py-1.5 text-xs font-medium text-ink transition hover:border-accent/50 hover:text-accent"
        >
          <UserCircle2 className="h-4 w-4" />
          <span className="hidden sm:inline">Sign In</span>
        </button>
      )}

      {open && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/65 p-4 backdrop-blur-sm">
          <div className="fg-card w-full max-w-md p-6 space-y-4">
            <div className="flex items-start justify-between">
              <div>
                <h2 className="text-base font-semibold text-ink">
                  Demo Role Authentication
                </h2>
                <p className="mt-0.5 text-xs text-muted">
                  JWT-backed session for audit logging & RBAC demonstration.
                </p>
              </div>
              <button
                onClick={() => setOpen(false)}
                className="rounded-lg p-1 text-muted hover:bg-elevated hover:text-ink"
                aria-label="Close sign in dialog"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="grid grid-cols-3 gap-2">
              {DEMO_CREDENTIALS.map((c) => (
                <button
                  key={c.role}
                  type="button"
                  onClick={() => {
                    setEmail(c.email);
                    setPassword(c.pw);
                    setErr(null);
                  }}
                  className={`rounded-lg border px-2 py-2 text-[11px] font-medium transition ${
                    email === c.email
                      ? "border-accent bg-accent/12 text-accent"
                      : "border-borderline bg-elevated text-muted hover:text-ink"
                  }`}
                >
                  {c.label}
                </button>
              ))}
            </div>

            <form
              onSubmit={(e) => {
                e.preventDefault();
                loginMutation.mutate({ email, password });
              }}
              className="space-y-3"
            >
              <div>
                <label className="mb-1 block text-xs text-muted">Email</label>
                <input
                  type="email"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  required
                  className="fg-input w-full"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs text-muted">Password</label>
                <input
                  type="password"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  required
                  className="fg-input w-full"
                />
              </div>
              {err && (
                <p className="text-xs text-rose-500">{err}</p>
              )}
              <button
                type="submit"
                disabled={loginMutation.isPending}
                className="fg-btn-primary w-full"
              >
                {loginMutation.isPending && (
                  <Loader2 className="h-4 w-4 animate-spin" />
                )}
                Authenticate Demo Session
              </button>
            </form>
          </div>
        </div>
      )}
    </>
  );
}
