import React from "react";
import Link from "next/link";
import { AlertTriangle, CheckCircle2, Inbox } from "lucide-react";
import { riskBadgeClasses, statusBadgeClasses } from "@/lib/api";

export function PageHeader({
  title,
  subtitle,
  eyebrow,
  actions,
}: {
  title: string;
  subtitle: string;
  eyebrow?: string;
  actions?: React.ReactNode;
}) {
  return (
    <div className="mb-6 flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
      <div>
        {eyebrow && (
          <p className="mb-1 text-[10.5px] font-semibold uppercase tracking-[0.14em] text-accent">
            {eyebrow}
          </p>
        )}
        <h1 className="text-2xl font-semibold tracking-tight text-ink">
          {title}
        </h1>
        <p className="mt-1 max-w-3xl text-sm text-muted">{subtitle}</p>
      </div>
      {actions && (
        <div className="flex flex-wrap items-center gap-2">{actions}</div>
      )}
    </div>
  );
}

export function KpiCard({
  label,
  value,
  hint,
  icon,
  href,
  tone = "default",
}: {
  label: string;
  value: string;
  hint?: string;
  icon?: React.ReactNode;
  href?: string;
  tone?: "default" | "accent" | "danger" | "warning" | "success";
}) {
  const toneRing =
    tone === "danger"
      ? "text-rose-500 dark:text-rose-400"
      : tone === "warning"
      ? "text-amber-500 dark:text-amber-400"
      : tone === "success"
      ? "text-emerald-500 dark:text-emerald-400"
      : tone === "accent"
      ? "text-accent"
      : "text-ink";

  const body = (
    <div className="fg-card h-full p-4 transition duration-150 hover:border-accent/50 hover:shadow-md">
      <div className="flex items-center justify-between gap-2">
        <span className="text-[11px] font-semibold uppercase tracking-wider text-muted">
          {label}
        </span>
        {icon && <span className="text-muted/75">{icon}</span>}
      </div>
      <div
        className={`mt-2 text-2xl font-semibold tracking-tight tabular ${toneRing}`}
      >
        {value}
      </div>
      {hint && <p className="mt-1 text-[11.5px] text-muted">{hint}</p>}
    </div>
  );

  return href ? (
    <Link href={href} className="block focus:outline-none">
      {body}
    </Link>
  ) : (
    body
  );
}

export function RiskBadge({ level }: { level: string | null | undefined }) {
  const label = (level || "LOW").toUpperCase();
  return (
    <span
      className={`inline-flex items-center rounded-full border px-2 py-0.5 text-[10.5px] font-semibold tracking-wide ${riskBadgeClasses(
        label
      )}`}
    >
      {label}
    </span>
  );
}

export function StatusBadge({ status }: { status: string | null | undefined }) {
  const label = status && status !== "NONE" ? status : "Unreviewed";
  return (
    <span
      className={`inline-flex items-center rounded-full border px-2 py-0.5 text-[10.5px] font-medium ${statusBadgeClasses(
        status
      )}`}
    >
      {label}
    </span>
  );
}

export function ErrorBanner({ message }: { message: string }) {
  return (
    <div className="flex items-start gap-2.5 rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 text-sm text-rose-600 dark:text-rose-300">
      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
      <span>{message}</span>
    </div>
  );
}

export function SuccessBanner({ message }: { message: string }) {
  return (
    <div className="flex items-start gap-2.5 rounded-xl border border-emerald-500/30 bg-emerald-500/10 p-3.5 text-xs text-emerald-600 dark:text-emerald-300">
      <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0" />
      <span>{message}</span>
    </div>
  );
}

export function EmptyState({
  title,
  description,
  action,
}: {
  title: string;
  description: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-borderline bg-elevated/40 px-6 py-12 text-center">
      <Inbox className="mb-3 h-7 w-7 text-muted/70" />
      <p className="text-sm font-medium text-ink">{title}</p>
      <p className="mt-1 max-w-sm text-xs text-muted">{description}</p>
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}

export function LoadingCard({ lines = 4 }: { lines?: number }) {
  return (
    <div className="fg-card animate-pulse p-5 space-y-3">
      {Array.from({ length: lines }).map((_, idx) => (
        <div
          key={idx}
          className="h-3.5 rounded bg-elevated"
          style={{ width: `${92 - idx * 10}%` }}
        />
      ))}
    </div>
  );
}
