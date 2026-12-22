"use client";

import React, { useState } from "react";
import Link from "next/link";
import { useQuery } from "@tanstack/react-query";
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  ClipboardList,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
  TrendingUp,
} from "lucide-react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { apiFetch, formatCurrency, formatDateTime, formatPct } from "@/lib/api";
import {
  EmptyState,
  ErrorBanner,
  KpiCard,
  LoadingCard,
  PageHeader,
  RiskBadge,
  StatusBadge,
} from "@/components/ui-primitives";

interface DashboardSummary {
  kpis: {
    total_transactions: number;
    total_volume: number;
    flagged_transactions: number;
    high_risk_transactions: number;
    confirmed_fraud_cases: number | null;
    labels_available: boolean;
    investigation_queue: number;
    fraud_detection_rate: number | null;
    model_precision: number | null;
    model_recall: number | null;
  };
  risk_distribution: { name: string; level: string; count: number }[];
  volume_trends: {
    date: string;
    total: number;
    flagged: number;
    high_risk: number;
    fraud_labels: number;
    volume: number;
  }[];
  model_health: {
    loaded: boolean;
    model_name: string | null;
    version_tag: string | null;
    is_calibrated: boolean;
    decision_threshold: number | null;
    precision: number | null;
    recall: number | null;
    f1_score: number | null;
    roc_auc: number | null;
    pr_auc: number | null;
    false_positive_rate: number | null;
    inference_latency_ms: number | null;
    drift_status: string;
  };
  recent_suspicious: {
    transaction_id: string;
    timestamp: string;
    origin_account_id: string;
    dest_id: string;
    amount: number;
    tx_type: string;
    location: string | null;
    fraud_probability: number | null;
    risk_score: number | null;
    risk_level: string;
    investigation_status: string;
  }[];
  dataset_note: string;
}

const RISK_COLORS: Record<string, string> = {
  LOW: "#10B981",
  MEDIUM: "#F59E0B",
  HIGH: "#F43F5E",
};

export default function ExecutiveOverviewPage() {
  const [riskFilter, setRiskFilter] = useState("ALL");
  const [typeFilter, setTypeFilter] = useState("ALL");
  const [startDate, setStartDate] = useState("");
  const [endDate, setEndDate] = useState("");
  const [trendMode, setTrendMode] = useState<"count" | "volume">("count");

  const hasFilters =
    riskFilter !== "ALL" || typeFilter !== "ALL" || startDate !== "" || endDate !== "";

  const clearFilters = () => {
    setRiskFilter("ALL");
    setTypeFilter("ALL");
    setStartDate("");
    setEndDate("");
  };

  const params = new URLSearchParams();
  if (riskFilter !== "ALL") params.set("risk_level", riskFilter);
  if (typeFilter !== "ALL") params.set("tx_type", typeFilter);
  if (startDate) params.set("start_date", `${startDate}T00:00:00Z`);
  if (endDate) params.set("end_date", `${endDate}T23:59:59Z`);

  const { data, isLoading, isFetching, error, refetch } = useQuery<DashboardSummary>({
    queryKey: ["dashboard-summary", riskFilter, typeFilter, startDate, endDate],
    queryFn: () =>
      apiFetch<DashboardSummary>(`/api/dashboard/summary?${params.toString()}`),
  });

  const totalRiskCount =
    data?.risk_distribution.reduce((acc, r) => acc + r.count, 0) || 0;

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="FinGuard AI • Risk Operations"
        title="Executive Risk Overview"
        subtitle="Real-time transaction intelligence, model health, and active human-review queue backed directly by FastAPI and persisted ML evaluations."
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <input
              type="date"
              value={startDate}
              onChange={(e) => setStartDate(e.target.value)}
              className="fg-input py-1.5 text-xs"
              aria-label="Start date"
            />
            <input
              type="date"
              value={endDate}
              onChange={(e) => setEndDate(e.target.value)}
              className="fg-input py-1.5 text-xs"
              aria-label="End date"
            />
            <select
              value={typeFilter}
              onChange={(e) => setTypeFilter(e.target.value)}
              className="fg-input py-1.5 text-xs"
              aria-label="Transaction type filter"
            >
              <option value="ALL">All Types</option>
              <option value="TRANSFER">TRANSFER</option>
              <option value="CASH_OUT">CASH_OUT</option>
              <option value="PAYMENT">PAYMENT</option>
              <option value="CASH_IN">CASH_IN</option>
              <option value="DEBIT">DEBIT</option>
            </select>
            <select
              value={riskFilter}
              onChange={(e) => setRiskFilter(e.target.value)}
              className="fg-input py-1.5 text-xs"
              aria-label="Risk category filter"
            >
              <option value="ALL">All Risk Levels</option>
              <option value="HIGH">High Risk</option>
              <option value="MEDIUM">Medium Risk</option>
              <option value="LOW">Low Risk</option>
            </select>
            {hasFilters && (
              <button
                onClick={clearFilters}
                className="fg-btn-secondary py-1.5 text-xs"
              >
                <RotateCcw className="h-3.5 w-3.5" /> Reset
              </button>
            )}
            <button
              onClick={() => refetch()}
              className="fg-btn-secondary py-1.5 text-xs"
            >
              <RefreshCw
                className={`h-3.5 w-3.5 ${isFetching ? "animate-spin" : ""}`}
              />
              Refresh
            </button>
          </div>
        }
      />

      {error && <ErrorBanner message={(error as Error).message} />}

      {isLoading || !data ? (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6">
          {Array.from({ length: 6 }).map((_, i) => (
            <LoadingCard key={i} lines={2} />
          ))}
        </div>
      ) : (
        <>
          {/* Click-through KPI Strip */}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6">
            <KpiCard
              href="/transactions"
              label="Transactions Analyzed"
              value={data.kpis.total_transactions.toLocaleString()}
              hint={`Volume: ${formatCurrency(data.kpis.total_volume)}`}
              icon={<TrendingUp className="h-4 w-4" />}
            />
            <KpiCard
              href="/transactions?risk_level=HIGH"
              label="Flagged Activity"
              value={data.kpis.flagged_transactions.toLocaleString()}
              hint={`${data.kpis.high_risk_transactions} High Risk`}
              tone="warning"
              icon={<AlertTriangle className="h-4 w-4" />}
            />
            <KpiCard
              label="Confirmed Fraud Labels"
              value={
                data.kpis.labels_available &&
                data.kpis.confirmed_fraud_cases !== null
                  ? data.kpis.confirmed_fraud_cases.toLocaleString()
                  : "N/A"
              }
              hint={
                data.kpis.labels_available
                  ? "Synthetic ground-truth"
                  : "No labels in slice"
              }
              tone="danger"
            />
            <KpiCard
              href="/investigations"
              label="Investigation Queue"
              value={data.kpis.investigation_queue.toLocaleString()}
              hint="Pending / Review / Escalated"
              tone="accent"
              icon={<ClipboardList className="h-4 w-4" />}
            />
            <KpiCard
              label="Detection Rate"
              value={formatPct(data.kpis.fraud_detection_rate)}
              hint="Labeled fraud (Med + High)"
              tone="success"
              icon={<ShieldCheck className="h-4 w-4" />}
            />
            <KpiCard
              href="/models"
              label="Precision / Recall"
              value={`${formatPct(data.kpis.model_precision)} / ${formatPct(
                data.kpis.model_recall
              )}`}
              hint="Held-out test evaluation"
              icon={<CheckCircle2 className="h-4 w-4" />}
            />
          </div>

          {/* Charts Row */}
          <div className="grid grid-cols-1 gap-6 xl:grid-cols-3">
            <div className="fg-card p-5 xl:col-span-2">
              <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-sm font-semibold text-ink">
                    {trendMode === "count"
                      ? "Transaction Count & Flagged Alerts"
                      : "Daily Transaction Volume (USD)"}
                  </h2>
                  <p className="text-xs text-muted">
                    {data.volume_trends.length} active day(s) in current filter slice
                  </p>
                </div>
                <div className="flex rounded-lg border border-borderline bg-elevated p-0.5 text-[11px]">
                  <button
                    onClick={() => setTrendMode("count")}
                    className={`rounded-md px-2.5 py-1 font-medium transition ${
                      trendMode === "count"
                        ? "bg-accent text-white"
                        : "text-muted hover:text-ink"
                    }`}
                  >
                    Counts
                  </button>
                  <button
                    onClick={() => setTrendMode("volume")}
                    className={`rounded-md px-2.5 py-1 font-medium transition ${
                      trendMode === "volume"
                        ? "bg-accent text-white"
                        : "text-muted hover:text-ink"
                    }`}
                  >
                    USD Volume
                  </button>
                </div>
              </div>
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={data.volume_trends}>
                    <defs>
                      <linearGradient id="txTotalFill" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="5%" stopColor="#3B82F6" stopOpacity={0.28} />
                        <stop offset="95%" stopColor="#3B82F6" stopOpacity={0} />
                      </linearGradient>
                      <linearGradient id="txFlagFill" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="5%" stopColor="#F43F5E" stopOpacity={0.32} />
                        <stop offset="95%" stopColor="#F43F5E" stopOpacity={0} />
                      </linearGradient>
                    </defs>
                    <CartesianGrid
                      strokeDasharray="3 3"
                      stroke="rgba(148,163,184,0.15)"
                    />
                    <XAxis
                      dataKey="date"
                      tick={{ fontSize: 11, fill: "#94A3B8" }}
                      tickFormatter={(v) => v.slice(5)}
                    />
                    <YAxis
                      tick={{ fontSize: 11, fill: "#94A3B8" }}
                      tickFormatter={(v) =>
                        trendMode === "volume"
                          ? `$${(v / 1000).toFixed(0)}k`
                          : String(v)
                      }
                    />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#0B1324",
                        border: "1px solid #1E2D48",
                        borderRadius: "8px",
                        fontSize: "12px",
                        color: "#F1F5F9",
                      }}
                    />
                    {trendMode === "count" ? (
                      <>
                        <Area
                          type="monotone"
                          dataKey="total"
                          name="Total Transactions"
                          stroke="#3B82F6"
                          strokeWidth={2}
                          fill="url(#txTotalFill)"
                        />
                        <Area
                          type="monotone"
                          dataKey="flagged"
                          name="Flagged (Med + High)"
                          stroke="#F43F5E"
                          strokeWidth={2}
                          fill="url(#txFlagFill)"
                        />
                      </>
                    ) : (
                      <Area
                        type="monotone"
                        dataKey="volume"
                        name="Daily Volume (USD)"
                        stroke="#3B82F6"
                        strokeWidth={2}
                        fill="url(#txTotalFill)"
                      />
                    )}
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="space-y-6">
              <div className="fg-card p-5">
                <h2 className="text-sm font-semibold text-ink">
                  Risk Category Distribution
                </h2>
                <p className="mb-3 text-xs text-muted">
                  Share across composite triage tiers
                </p>
                <div className="h-40 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={data.risk_distribution} layout="vertical">
                      <CartesianGrid
                        strokeDasharray="3 3"
                        stroke="rgba(148,163,184,0.14)"
                      />
                      <XAxis type="number" tick={{ fontSize: 11, fill: "#94A3B8" }} />
                      <YAxis
                        type="category"
                        dataKey="name"
                        width={85}
                        tick={{ fontSize: 11, fill: "#94A3B8" }}
                      />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "#0B1324",
                          border: "1px solid #1E2D48",
                          borderRadius: "8px",
                          fontSize: "12px",
                        }}
                      />
                      <Bar dataKey="count" radius={[0, 4, 4, 0]}>
                        {data.risk_distribution.map((entry) => (
                          <Cell
                            key={entry.level}
                            fill={RISK_COLORS[entry.level] || "#3B82F6"}
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <div className="mt-2 grid grid-cols-3 gap-2 text-center text-[11px]">
                  {data.risk_distribution.map((r) => (
                    <div
                      key={r.level}
                      className="rounded-lg border border-borderline bg-elevated/60 py-1.5"
                    >
                      <span className="block font-mono font-semibold text-ink tabular">
                        {totalRiskCount > 0
                          ? `${((r.count / totalRiskCount) * 100).toFixed(1)}%`
                          : "—"}
                      </span>
                      <span className="text-muted">{r.level}</span>
                    </div>
                  ))}
                </div>
              </div>

              <div className="fg-card p-5">
                <div className="flex items-center justify-between">
                  <h2 className="text-sm font-semibold text-ink">
                    Active Model Health
                  </h2>
                  <Link
                    href="/models"
                    className="text-xs font-medium text-accent hover:underline"
                  >
                    Open center →
                  </Link>
                </div>
                <dl className="mt-3 space-y-2 text-xs">
                  <div className="flex justify-between">
                    <dt className="text-muted">Classifier</dt>
                    <dd className="font-medium text-ink">
                      {data.model_health.model_name || "Not loaded"}
                    </dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-muted">PR-AUC / ROC-AUC</dt>
                    <dd className="font-mono tabular text-ink">
                      {data.model_health.pr_auc?.toFixed(4) ?? "—"} /{" "}
                      {data.model_health.roc_auc?.toFixed(4) ?? "—"}
                    </dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-muted">F1 / Threshold</dt>
                    <dd className="font-mono tabular text-ink">
                      {data.model_health.f1_score?.toFixed(4) ?? "—"} @{" "}
                      {data.model_health.decision_threshold?.toFixed(2) ?? "—"}
                    </dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-muted">Latency (per tx)</dt>
                    <dd className="font-mono tabular text-ink">
                      {data.model_health.inference_latency_ms != null
                        ? `${data.model_health.inference_latency_ms.toFixed(4)} ms`
                        : "—"}
                    </dd>
                  </div>
                  <div className="flex justify-between">
                    <dt className="text-muted">Drift Status (PSI)</dt>
                    <dd
                      className={`font-medium capitalize ${
                        data.model_health.drift_status === "stable"
                          ? "text-emerald-500"
                          : data.model_health.drift_status === "moderate_shift"
                          ? "text-amber-500"
                          : "text-rose-500"
                      }`}
                    >
                      {data.model_health.drift_status.replace(/_/g, " ")}
                    </dd>
                  </div>
                </dl>
              </div>
            </div>
          </div>

          {/* Recent Suspicious Transactions */}
          <div className="fg-card overflow-hidden">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-borderline px-5 py-4">
              <div>
                <h2 className="text-sm font-semibold text-ink">
                  Recent Suspicious Transactions
                </h2>
                <p className="text-xs text-muted">{data.dataset_note}</p>
              </div>
              <Link
                href="/transactions?risk_level=HIGH"
                className="inline-flex items-center gap-1 text-xs font-medium text-accent hover:underline"
              >
                Explore high risk <ArrowRight className="h-3.5 w-3.5" />
              </Link>
            </div>
            {data.recent_suspicious.length === 0 ? (
              <div className="p-6">
                <EmptyState
                  title="No suspicious transactions match"
                  description="Adjust or reset your active filters to view flagged activity."
                  action={
                    hasFilters ? (
                      <button onClick={clearFilters} className="fg-btn-secondary text-xs">
                        Reset filters
                      </button>
                    ) : undefined
                  }
                />
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-borderline bg-elevated/70 text-[11px] uppercase tracking-wider text-muted">
                    <tr>
                      <th className="px-4 py-3">Transaction</th>
                      <th className="px-4 py-3">Timestamp</th>
                      <th className="px-4 py-3">Origin → Dest</th>
                      <th className="px-4 py-3">Type</th>
                      <th className="px-4 py-3 text-right">Amount</th>
                      <th className="px-4 py-3 text-right">ML Prob</th>
                      <th className="px-4 py-3">Risk</th>
                      <th className="px-4 py-3">Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-borderline/60">
                    {data.recent_suspicious.map((tx) => (
                      <tr
                        key={tx.transaction_id}
                        className="transition hover:bg-elevated/50"
                      >
                        <td className="px-4 py-3 font-mono font-medium">
                          <Link
                            href={`/transactions/${tx.transaction_id}`}
                            className="text-accent hover:underline"
                          >
                            {tx.transaction_id}
                          </Link>
                        </td>
                        <td className="px-4 py-3 text-muted tabular">
                          {formatDateTime(tx.timestamp)}
                        </td>
                        <td className="px-4 py-3 font-mono text-[11.5px] text-ink">
                          {tx.origin_account_id} → {tx.dest_id}
                        </td>
                        <td className="px-4 py-3 text-muted">{tx.tx_type}</td>
                        <td className="px-4 py-3 text-right font-mono tabular font-medium text-ink">
                          {formatCurrency(tx.amount)}
                        </td>
                        <td className="px-4 py-3 text-right font-mono tabular text-ink">
                          {formatPct(tx.fraud_probability)}
                        </td>
                        <td className="px-4 py-3">
                          <RiskBadge level={tx.risk_level} />
                        </td>
                        <td className="px-4 py-3">
                          <StatusBadge status={tx.investigation_status} />
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
}
