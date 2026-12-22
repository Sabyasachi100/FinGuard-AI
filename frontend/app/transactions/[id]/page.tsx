"use client";

import React from "react";
import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import { useMutation, useQuery } from "@tanstack/react-query";
import {
  ArrowLeft,
  Bot,
  Loader2,
  Network,
  ShieldAlert,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  apiFetch,
  formatCurrency,
  formatDateTime,
  formatPct,
} from "@/lib/api";
import {
  ErrorBanner,
  LoadingCard,
  PageHeader,
  RiskBadge,
  StatusBadge,
} from "@/components/ui-primitives";

interface TxDetailPayload {
  transaction: {
    transaction_id: string;
    step: number;
    timestamp: string;
    tx_type: string;
    amount: number;
    origin_account_id: string;
    dest_id: string;
    oldbalance_org: number;
    newbalance_orig: number;
    oldbalance_dest: number;
    newbalance_dest: number;
    location: string | null;
    device_id: string | null;
    ip_address: string | null;
    risk_level: string;
    investigation_status: string;
    is_fraud_label: number | null;
    is_synthetic_enrichment: boolean;
    extracted_features: Record<string, number>;
  };
  prediction: {
    model_version_tag: string;
    fraud_probability: number;
    predicted_class: number;
    decision_threshold: number;
    risk_category: string;
    composite_risk_score: number;
    latency_ms: number;
  } | null;
  explanation: {
    method: string;
    top_contributions: {
      feature: string;
      value: number;
      contribution: number;
      direction: string;
    }[];
    disclaimer?: string;
  } | null;
  anomaly: {
    detector_name: string;
    raw_decision_score: number;
    normalized_anomaly_score: number;
    is_anomaly: boolean;
    classification: string;
    contributing_signals: {
      feature: string;
      value: number;
      baseline_mean: number;
      abs_zscore: number;
      direction: string;
    }[];
  } | null;
  related_transactions: {
    transaction_id: string;
    timestamp: string;
    tx_type: string;
    amount: number;
    dest_id: string;
    risk_level: string;
  }[];
  investigations: {
    investigation_id: string;
    status: string;
    composite_risk_score: number;
    risk_category: string;
    llm_mode: string;
    summary: string;
    created_at: string;
  }[];
}

export default function TransactionDetailPage() {
  const params = useParams<{ id: string }>();
  const router = useRouter();
  const txId = params?.id || "";

  const { data, isLoading, error } = useQuery<TxDetailPayload>({
    queryKey: ["tx-detail", txId],
    queryFn: () => apiFetch<TxDetailPayload>(`/api/transactions/${txId}`),
    enabled: Boolean(txId),
  });

  const launchMutation = useMutation({
    mutationFn: () =>
      apiFetch<{ investigation_id: string }>("/api/agent/investigate", {
        method: "POST",
        body: JSON.stringify({ transaction_id: txId }),
      }),
    onSuccess: (res) => {
      router.push(`/investigations?id=${encodeURIComponent(res.investigation_id)}`);
    },
  });

  if (isLoading) return <LoadingCard lines={10} />;
  if (error || !data) {
    return (
      <div className="space-y-4">
        <Link href="/transactions" className="text-xs text-accent hover:underline">
          ← Back to transactions
        </Link>
        <ErrorBanner message={(error as Error)?.message || "Transaction not found."} />
      </div>
    );
  }

  const tx = data.transaction;
  const shapData = (data.explanation?.top_contributions || []).map((c) => ({
    feature: c.feature,
    contribution: c.contribution,
    value: c.value,
  }));

  return (
    <div className="space-y-6">
      <div className="flex items-center gap-2 text-xs text-muted">
        <Link href="/transactions" className="inline-flex items-center gap-1 hover:text-accent">
          <ArrowLeft className="h-3.5 w-3.5" /> Transactions
        </Link>
        <span>/</span>
        <span className="font-mono text-ink">{tx.transaction_id}</span>
      </div>

      <PageHeader
        title={`Transaction ${tx.transaction_id}`}
        subtitle={`${tx.tx_type} • ${formatCurrency(tx.amount)} • ${formatDateTime(tx.timestamp)}`}
        actions={
          <>
            <Link
              href={`/graph?tx=${encodeURIComponent(tx.transaction_id)}`}
              className="fg-btn-secondary"
            >
              <Network className="h-4 w-4" /> Explore Graph
            </Link>
            <Link
              href={`/assistant?tx=${encodeURIComponent(tx.transaction_id)}`}
              className="fg-btn-secondary"
            >
              <Bot className="h-4 w-4" /> Ask AI Assistant
            </Link>
            <button
              onClick={() => launchMutation.mutate()}
              disabled={launchMutation.isPending}
              className="fg-btn-primary"
            >
              {launchMutation.isPending ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <ShieldAlert className="h-4 w-4" />
              )}
              Run Multi-Agent Investigation
            </button>
          </>
        }
      />

      {launchMutation.isError && (
        <ErrorBanner message={(launchMutation.error as Error).message} />
      )}

      {/* Top Snapshot Cards */}
      <div className="grid grid-cols-1 gap-4 md:grid-cols-4">
        <div className="fg-card p-4">
          <p className="text-xs uppercase tracking-wider text-muted">ML Fraud Probability</p>
          <p className="mt-1.5 text-2xl font-semibold tabular text-ink">
            {formatPct(data.prediction?.fraud_probability)}
          </p>
          <p className="mt-1 text-xs text-muted">
            Threshold: {data.prediction?.decision_threshold?.toFixed(2) ?? "—"} •{" "}
            {data.prediction?.model_version_tag || "—"}
          </p>
        </div>
        <div className="fg-card p-4">
          <p className="text-xs uppercase tracking-wider text-muted">Isolation Forest Anomaly</p>
          <p className="mt-1.5 text-2xl font-semibold tabular text-ink">
            {data.anomaly ? data.anomaly.normalized_anomaly_score.toFixed(3) : "—"}
          </p>
          <p className="mt-1 text-xs text-muted">
            {data.anomaly?.classification || "Not scored"} (independent of supervised ML)
          </p>
        </div>
        <div className="fg-card p-4">
          <p className="text-xs uppercase tracking-wider text-muted">Risk Classification</p>
          <div className="mt-2 flex items-center gap-2">
            <RiskBadge level={tx.risk_level} />
            <StatusBadge status={tx.investigation_status} />
          </div>
          <p className="mt-2 text-xs text-muted">
            Composite score: {data.prediction?.composite_risk_score?.toFixed(3) ?? "—"}
          </p>
        </div>
        <div className="fg-card p-4">
          <p className="text-xs uppercase tracking-wider text-muted">Synthetic Label</p>
          <p className="mt-1.5 text-2xl font-semibold text-ink">
            {tx.is_fraud_label === 1
              ? "Fraud (1)"
              : tx.is_fraud_label === 0
              ? "Legit (0)"
              : "Unlabeled"}
          </p>
          <p className="mt-1 text-xs text-muted">Split: {tx.is_synthetic_enrichment ? "Synthetic demo" : "Observed"}</p>
        </div>
      </div>

      {/* SHAP Explanation & Original Details */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        <div className="fg-card p-5">
          <div className="mb-3 flex items-center justify-between">
            <div>
              <h2 className="text-sm font-semibold text-ink">Local Feature Contributions (SHAP)</h2>
              <p className="text-xs text-muted">
                Method: {data.explanation?.method || "unavailable"} — rose increases risk, emerald reduces risk
              </p>
            </div>
          </div>
          {shapData.length > 0 ? (
            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={shapData} layout="vertical" margin={{ left: 20, right: 20 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.16)" />
                  <XAxis type="number" tick={{ fontSize: 11, fill: "#94A3B8" }} />
                  <YAxis
                    type="category"
                    dataKey="feature"
                    width={150}
                    tick={{ fontSize: 10.5, fill: "#94A3B8" }}
                  />
                  <ReferenceLine x={0} stroke="#64748B" />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0F172A",
                      border: "1px solid #1E293B",
                      borderRadius: "8px",
                      fontSize: "12px",
                    }}
                  />
                  <Bar dataKey="contribution" radius={[3, 3, 3, 3]}>
                    {shapData.map((entry) => (
                      <Cell
                        key={entry.feature}
                        fill={entry.contribution >= 0 ? "#F43F5E" : "#10B981"}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <p className="py-12 text-center text-xs text-muted">Explanation unavailable.</p>
          )}
          <p className="mt-2 text-[11px] text-muted">
            {data.explanation?.disclaimer ||
              "Attributions reflect statistical model associations, not causal proof."}
          </p>
        </div>

        <div className="fg-card p-5 space-y-4">
          <h2 className="text-sm font-semibold text-ink">Original Transaction Record</h2>
          <dl className="grid grid-cols-2 gap-x-4 gap-y-2.5 text-xs">
            <div>
              <dt className="text-muted">Origin Account</dt>
              <dd className="font-mono font-medium text-ink">{tx.origin_account_id}</dd>
            </div>
            <div>
              <dt className="text-muted">Destination / Merchant</dt>
              <dd className="font-mono font-medium text-ink">{tx.dest_id}</dd>
            </div>
            <div>
              <dt className="text-muted">Old → New Origin Balance</dt>
              <dd className="font-mono tabular text-ink">
                {formatCurrency(tx.oldbalance_org)} → {formatCurrency(tx.newbalance_orig)}
              </dd>
            </div>
            <div>
              <dt className="text-muted">Old → New Dest Balance</dt>
              <dd className="font-mono tabular text-ink">
                {formatCurrency(tx.oldbalance_dest)} → {formatCurrency(tx.newbalance_dest)}
              </dd>
            </div>
            <div>
              <dt className="text-muted">Location (Demo Field)</dt>
              <dd className="text-ink">{tx.location || "—"}</dd>
            </div>
            <div>
              <dt className="text-muted">Device ID (Demo Field)</dt>
              <dd className="font-mono text-ink">{tx.device_id || "—"}</dd>
            </div>
            <div>
              <dt className="text-muted">IP Address (Demo Field)</dt>
              <dd className="font-mono text-ink">{tx.ip_address || "—"}</dd>
            </div>
            <div>
              <dt className="text-muted">Time Step (Hour)</dt>
              <dd className="font-mono text-ink">{tx.step}</dd>
            </div>
          </dl>

          {data.anomaly && data.anomaly.contributing_signals.length > 0 && (
            <div className="border-t border-borderline pt-3">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-muted mb-2">
                Anomaly Deviation Signals
              </h3>
              <ul className="space-y-1.5 text-xs">
                {data.anomaly.contributing_signals.map((sig) => (
                  <li key={sig.feature} className="flex items-center justify-between rounded bg-elevated px-2.5 py-1.5">
                    <span className="font-mono text-ink">{sig.feature}</span>
                    <span className="font-mono tabular text-amber-500">
                      {sig.value} ({sig.abs_zscore}σ {sig.direction})
                    </span>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      </div>

      {/* Extracted Features & Related Activity */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        <div className="fg-card p-5">
          <h2 className="mb-3 text-sm font-semibold text-ink">Engineered Feature Vector</h2>
          <div className="grid grid-cols-2 gap-2 text-[11.5px] max-h-72 overflow-y-auto pr-1">
            {Object.entries(tx.extracted_features || {}).map(([k, v]) => (
              <div
                key={k}
                className="flex items-center justify-between rounded border border-borderline/60 bg-elevated/50 px-2.5 py-1.5"
              >
                <span className="font-mono text-muted truncate pr-2">{k}</span>
                <span className="font-mono tabular text-ink">{Number(v).toFixed(3)}</span>
              </div>
            ))}
          </div>
        </div>

        <div className="fg-card p-5 space-y-4">
          <h2 className="text-sm font-semibold text-ink">Investigation History & Related Activity</h2>
          {data.investigations.length > 0 ? (
            <div className="space-y-2">
              {data.investigations.map((inv) => (
                <Link
                  key={inv.investigation_id}
                  href={`/investigations?id=${encodeURIComponent(inv.investigation_id)}`}
                  className="block rounded-lg border border-borderline bg-elevated/60 p-3 transition hover:border-accent/50"
                >
                  <div className="flex items-center justify-between">
                    <span className="font-mono text-xs font-medium text-accent">
                      {inv.investigation_id}
                    </span>
                    <div className="flex items-center gap-1.5">
                      <RiskBadge level={inv.risk_category} />
                      <StatusBadge status={inv.status} />
                    </div>
                  </div>
                  <p className="mt-1.5 line-clamp-2 text-xs text-muted">{inv.summary}</p>
                </Link>
              ))}
            </div>
          ) : (
            <p className="text-xs text-muted">
              No investigations run yet. Click &ldquo;Run Multi-Agent Investigation&rdquo; above.
            </p>
          )}

          {data.related_transactions.length > 0 && (
            <div className="border-t border-borderline pt-3">
              <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-muted">
                Other Activity from {tx.origin_account_id}
              </h3>
              <div className="space-y-1.5 text-xs">
                {data.related_transactions.map((rt) => (
                  <div key={rt.transaction_id} className="flex items-center justify-between">
                    <Link
                      href={`/transactions/${rt.transaction_id}`}
                      className="font-mono text-accent hover:underline"
                    >
                      {rt.transaction_id}
                    </Link>
                    <span className="text-muted">{rt.tx_type}</span>
                    <span className="font-mono tabular">{formatCurrency(rt.amount)}</span>
                    <RiskBadge level={rt.risk_level} />
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
