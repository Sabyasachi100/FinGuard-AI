/**
 * Typed REST API client for FinGuard AI FastAPI backend.
 * Zero hardcoded statistics — every value originates from live backend APIs.
 */

export const API_BASE =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") || "http://localhost:8000";

function getStoredToken(): string | null {
  if (typeof window === "undefined") return null;
  return window.localStorage.getItem("finguard_token");
}

export function setStoredToken(token: string | null) {
  if (typeof window === "undefined") return;
  if (token) window.localStorage.setItem("finguard_token", token);
  else window.localStorage.removeItem("finguard_token");
}

export async function apiFetch<T>(
  path: string,
  options: RequestInit = {}
): Promise<T> {
  const token = getStoredToken();
  const headers: Record<string, string> = {
    ...(options.headers as Record<string, string> | undefined),
  };
  if (!(options.body instanceof FormData) && !headers["Content-Type"]) {
    headers["Content-Type"] = "application/json";
  }
  if (token) {
    headers["Authorization"] = `Bearer ${token}`;
  }

  const res = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers,
    cache: "no-store",
  });

  if (!res.ok) {
    let message = `Request failed (${res.status})`;
    try {
      const err = await res.json();
      message = err.detail || message;
    } catch {
      // ignore parse failure
    }
    throw new Error(message);
  }
  return res.json() as Promise<T>;
}

export function formatCurrency(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: value >= 1000 ? 0 : 2,
  }).format(value);
}

export function formatPct(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return `${(value * 100).toFixed(digits)}%`;
}

export function formatDateTime(iso: string | null | undefined): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString("en-US", {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function riskBadgeClasses(level: string | null | undefined): string {
  const l = (level || "LOW").toUpperCase();
  if (l === "HIGH") {
    return "bg-rose-500/15 text-rose-500 dark:text-rose-400 border-rose-500/30";
  }
  if (l === "MEDIUM") {
    return "bg-amber-500/15 text-amber-600 dark:text-amber-400 border-amber-500/30";
  }
  return "bg-emerald-500/15 text-emerald-600 dark:text-emerald-400 border-emerald-500/30";
}

export function statusBadgeClasses(status: string | null | undefined): string {
  const s = (status || "NONE").toLowerCase();
  if (s === "escalated") return "bg-rose-500/15 text-rose-500 dark:text-rose-400 border-rose-500/30";
  if (s === "under review") return "bg-blue-500/15 text-blue-600 dark:text-blue-400 border-blue-500/30";
  if (s === "pending") return "bg-amber-500/15 text-amber-600 dark:text-amber-400 border-amber-500/30";
  if (s === "resolved") return "bg-emerald-500/15 text-emerald-600 dark:text-emerald-400 border-emerald-500/30";
  if (s === "false positive") return "bg-slate-500/15 text-slate-600 dark:text-slate-300 border-slate-500/30";
  return "bg-elevated text-muted border-borderline";
}
