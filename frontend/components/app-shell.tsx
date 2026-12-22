"use client";

import React, { useState } from "react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useQuery } from "@tanstack/react-query";
import {
  Activity,
  Bot,
  Database,
  LayoutDashboard,
  ListChecks,
  Menu,
  Moon,
  Network,
  Search,
  ShieldAlert,
  Sun,
  X,
} from "lucide-react";
import { apiFetch } from "@/lib/api";
import { FinGuardLogo } from "./logo";
import { useTheme } from "./providers";
import { DemoAuthControl } from "./auth-modal";

const NAV_ITEMS = [
  { href: "/", label: "Executive Overview", icon: LayoutDashboard },
  { href: "/transactions", label: "Transactions", icon: ListChecks },
  { href: "/investigations", label: "Investigation Center", icon: ShieldAlert },
  { href: "/assistant", label: "AI Assistant", icon: Bot },
  { href: "/graph", label: "Network Graph", icon: Network },
  { href: "/models", label: "Model Performance", icon: Activity },
  { href: "/datasets", label: "Datasets & Audit", icon: Database },
];

interface HealthPayload {
  status: string;
  llm_mode: string;
  is_live_llm: boolean;
  ml_model: { loaded: boolean; model_name: string | null };
  database: { connected: boolean; dialect: string; transactions: number };
}

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const router = useRouter();
  const { theme, toggleTheme } = useTheme();
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [quickSearch, setQuickSearch] = useState("");

  const { data: health } = useQuery<HealthPayload>({
    queryKey: ["health"],
    queryFn: () => apiFetch<HealthPayload>("/api/health"),
    refetchInterval: 45_000,
  });

  const handleQuickSearch = (e: React.FormEvent) => {
    e.preventDefault();
    const q = quickSearch.trim();
    if (!q) return;
    if (/^TXN-\d+$/i.test(q)) {
      router.push(`/transactions/${q.toUpperCase()}`);
    } else {
      router.push(`/transactions?search=${encodeURIComponent(q)}`);
    }
    setQuickSearch("");
  };

  return (
    <div className="flex min-h-screen bg-canvas text-ink">
      {/* Mobile backdrop */}
      {sidebarOpen && (
        <div
          className="fixed inset-0 z-30 bg-black/60 lg:hidden"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      {/* Sidebar */}
      <aside
        className={`fixed inset-y-0 left-0 z-40 flex w-64 flex-col border-r border-borderline bg-surface transition-transform duration-200 lg:static lg:translate-x-0 ${
          sidebarOpen ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        <div className="flex h-16 items-center justify-between border-b border-borderline px-5">
          <Link href="/" onClick={() => setSidebarOpen(false)}>
            <FinGuardLogo />
          </Link>
          <button
            className="rounded-lg p-1.5 text-muted hover:bg-elevated lg:hidden"
            onClick={() => setSidebarOpen(false)}
            aria-label="Close navigation"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <nav className="flex-1 space-y-1 overflow-y-auto px-3 py-4">
          <p className="mb-2 px-3 text-[10.5px] font-semibold uppercase tracking-widest text-muted/80">
            Workspace
          </p>
          {NAV_ITEMS.map(({ href, label, icon: Icon }) => {
            const active =
              href === "/" ? pathname === "/" : pathname.startsWith(href);
            return (
              <Link
                key={href}
                href={href}
                onClick={() => setSidebarOpen(false)}
                className={`flex items-center gap-3 rounded-lg px-3 py-2.5 text-[13.5px] font-medium transition ${
                  active
                    ? "bg-accent/12 text-accent ring-1 ring-accent/25"
                    : "text-muted hover:bg-elevated hover:text-ink"
                }`}
              >
                <Icon className="h-4 w-4 shrink-0" />
                <span>{label}</span>
              </Link>
            );
          })}
        </nav>

        {/* System telemetry footer */}
        <div className="border-t border-borderline p-4 space-y-2.5">
          <div className="rounded-lg border border-borderline bg-elevated/70 p-2.5 text-[11.5px]">
            <div className="flex items-center justify-between">
              <span className="text-muted">Backend API</span>
              <span
                className={`inline-flex items-center gap-1.5 font-medium ${
                  health?.database.connected
                    ? "text-emerald-500"
                    : "text-amber-500"
                }`}
              >
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    health?.database.connected
                      ? "bg-emerald-500"
                      : "bg-amber-500"
                  }`}
                />
                {health?.database.connected ? "Connected" : "Checking…"}
              </span>
            </div>
            <div className="mt-1.5 flex items-center justify-between">
              <span className="text-muted">Database</span>
              <span className="font-mono text-[10.5px] text-ink">
                {health?.database.dialect?.toUpperCase() || "—"}
              </span>
            </div>
            <div className="mt-1.5 flex items-center justify-between">
              <span className="text-muted">LLM Engine</span>
              <span
                className="truncate max-w-[115px] font-mono text-[10.5px] text-accent"
                title={health?.llm_mode || "Loading"}
              >
                {health?.is_live_llm ? "Gemini Live" : "Offline Mode"}
              </span>
            </div>
          </div>
          <p className="text-[10.5px] leading-relaxed text-muted/85">
            Independent educational prototype. Synthetic data only — not
            affiliated with PayPal.
          </p>
        </div>
      </aside>

      {/* Main Content */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-20 flex h-16 items-center justify-between gap-4 border-b border-borderline bg-surface/90 px-4 backdrop-blur lg:px-6">
          <div className="flex items-center gap-3 flex-1 max-w-md">
            <button
              className="rounded-lg border border-borderline p-2 text-muted hover:text-ink lg:hidden"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open navigation"
            >
              <Menu className="h-4 w-4" />
            </button>
            <form onSubmit={handleQuickSearch} className="relative w-full">
              <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted" />
              <input
                type="text"
                value={quickSearch}
                onChange={(e) => setQuickSearch(e.target.value)}
                placeholder="Search TXN ID, account, merchant…"
                className="fg-input w-full pl-9 py-1.5"
              />
            </form>
          </div>

          <div className="flex items-center gap-2.5">
            {health && (
              <span
                className={`hidden sm:inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-medium ${
                  health.is_live_llm
                    ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-400"
                    : "border-amber-500/30 bg-amber-500/10 text-amber-500 dark:text-amber-400"
                }`}
              >
                <Bot className="h-3 w-3" />
                {health.is_live_llm
                  ? `LLM: ${health.llm_mode}`
                  : "Offline Deterministic Agent"}
              </span>
            )}
            <span className="hidden md:inline-flex items-center rounded-full border border-borderline bg-elevated px-2.5 py-1 text-[11px] font-medium text-muted">
              Research Prototype
            </span>
            <DemoAuthControl />
            <button
              onClick={toggleTheme}
              className="inline-flex h-9 w-9 items-center justify-center rounded-lg border border-borderline bg-elevated text-muted transition hover:border-accent/50 hover:text-ink"
              aria-label="Toggle color theme"
              title={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
            >
              {theme === "dark" ? (
                <Sun className="h-4 w-4" />
              ) : (
                <Moon className="h-4 w-4" />
              )}
            </button>
          </div>
        </header>

        <main className="flex-1 px-4 py-6 lg:px-6">{children}</main>
      </div>
    </div>
  );
}
