"use client";

import React, { Suspense, useEffect, useState } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  AlertCircle,
  BookOpen,
  CheckCircle2,
  Clock,
  Download,
  GitBranch,
  Loader2,
  Play,
  ShieldAlert,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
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

interface InvSummary {
  investigation_id: string;
  transaction_id: string;
  amount: number;
  tx_type: string;
  status: string;
  composite_risk_score: number;
  risk_category: string;
  fraud_probability: number | null;
  llm_mode: string;
  created_at: string;
}

interface InvDetail extends InvSummary {
  anomaly_score: number | null;
  behavioral_score: number | null;
  graph_score: number | null;
  uncertainty_level: string;
  missing_signals: string[];
  summary: string;
  supporting_evidence: string[];
  contradictory_evidence: string[];
  recommended_next_steps: string[];
  uncertainty_notes: string | null;
  reviewer_notes: string | null;
  risk_breakdown: {
    configured_weights?: Record<string, number>;
    effective_weights?: Record<string, number>;
    weighted_contributions?: Record<string, number>;
    methodology_note?: string;
    is_calibrated_probability?: boolean;
  };
  behavioral_findings: {
    account_id?: string;
    prior_tx_count?: number;
    avg_amount?: number;
    velocity_1h?: number;
    velocity_24h?: number;
    balance_drain_ratio?: number;
    flags?: string[];
  };
  graph_findings: {
    graph_risk_score?: number;
    findings?: string[];
    metrics?: Record<string, unknown>;
    caveat?: string;
  };
  policy_citations: {
    doc_id: string;
    document_name: string;
    heading: string;
    score: number;
    passage: string;
    source: string;
  }[];
  workflow_trace: string[];
  agent_logs: {
    id: number;
    agent_name: string;
    status: string;
    duration_ms: number;
    tool_calls: string[];
    output_summary: string;
  }[];
}

const REVIEW_STATUSES = [
  "Pending",
  "Under Review",
  "Escalated",
  "Resolved",
  "False Positive",
] as const;

function InvestigationCenterInner() {
  const sp = useSearchParams();
  const qc = useQueryClient();
  const [selectedId, setSelectedId] = useState<string>(sp.get("id") || "");
  const [statusFilter, setStatusFilter] = useState("ALL");
  const [riskFilter, setRiskFilter] = useState("ALL");
  const [newTxId, setNewTxId] = useState("");
  const [reviewNotes, setReviewNotes] = useState("");
  const [newStatus, setNewStatus] = useState<string>("Under Review");

  const listQuery = useQuery<{ items: InvSummary[]; total: number }>({
    queryKey: ["investigations", statusFilter, riskFilter],
    queryFn: () => {
      const p = new URLSearchParams({ page_size: "50" });
      if (statusFilter !== "ALL") p.set("status", statusFilter);
      if (riskFilter !== "ALL") p.set("risk_category", riskFilter);
      return apiFetch(`/api/investigations?${p.toString()}`);
    },
  });

  useEffect(() => {
    if (!selectedId && listQuery.data?.items?.length) {
      setSelectedId(listQuery.data.items[0].investigation_id);
    }
  }, [listQuery.data, selectedId]);

  const detailQuery = useQuery<InvDetail>({
    queryKey: ["investigation-detail", selectedId],
    queryFn: () => apiFetch<InvDetail>(`/api/investigations/${selectedId}`),
    enabled: Boolean(selectedId),
  });

  useEffect(() => {
    if (detailQuery.data) {
      setReviewNotes(detailQuery.data.reviewer_notes || "");
      setNewStatus(detailQuery.data.status);
    }
  }, [detailQuery.data]);

  const runAgentMutation = useMutation({
    mutationFn: (txId: string) =>
      apiFetch<InvDetail>("/api/agent/investigate", {
        method: "POST",
        body: JSON.stringify({ transaction_id: txId }),
      }),
    onSuccess: (created) => {
      setNewTxId("");
      setSelectedId(created.investigation_id);
      qc.invalidateQueries({ queryKey: ["investigations"] });
      qc.invalidateQueries({ queryKey: ["dashboard-summary"] });
    },
  });

  const statusMutation = useMutation({
    mutationFn: () =>
      apiFetch<InvDetail>(`/api/investigations/${selectedId}/status`, {
        method: "PATCH",
        body: JSON.stringify({
          status: newStatus,
          reviewer_notes: reviewNotes,
        }),
      }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["investigations"] });
      qc.invalidateQueries({ queryKey: ["investigation-detail", selectedId] });
      qc.invalidateQueries({ queryKey: ["dashboard-summary"] });
    },
  });

  const inv = detailQuery.data;

  return (
    <div className="space-y-6">
      <PageHeader
        title="Fraud Investigation Center"
        subtitle="Multi-agent LangGraph evidence dossiers with human-in-the-loop review controls. No automated financial actions are ever executed."
        actions={
          <form
            onSubmit={(e) => {
              e.preventDefault();
              if (newTxId.trim()) runAgentMutation.mutate(newTxId.trim().toUpperCase());
            }}
            className="flex items-center gap-2"
          >
            <input
              type="text"
              value={newTxId}
              onChange={(e) => setNewTxId(e.target.value)}
              placeholder="e.g. TXN-111500"
              className="fg-input w-44 py-1.5 font-mono text-xs"
            />
            <button
              type="submit"
              disabled={!newTxId.trim() || runAgentMutation.isPending}
              className="fg-btn-primary py-1.5 text-xs"
            >
              {runAgentMutation.isPending ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Play className="h-3.5 w-3.5" />
              )}
              Investigate
            </button>
          </form>
        }
      />

      {runAgentMutation.isError && (
        <ErrorBanner message={(runAgentMutation.error as Error).message} />
      )}

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        {/* Left Queue */}
        <div className="fg-card xl:col-span-4 flex flex-col max-h-[78vh]">
          <div className="border-b border-borderline p-4 space-y-2.5">
            <h2 className="text-sm font-semibold text-ink">
              Case Queue ({listQuery.data?.total ?? 0})
            </h2>
            <div className="grid grid-cols-2 gap-2">
              <select
                value={statusFilter}
                onChange={(e) => setStatusFilter(e.target.value)}
                className="fg-input py-1 px-2 text-xs"
              >
                <option value="ALL">All Statuses</option>
                {REVIEW_STATUSES.map((s) => (
                  <option key={s} value={s}>
                    {s}
                  </option>
                ))}
              </select>
              <select
                value={riskFilter}
                onChange={(e) => setRiskFilter(e.target.value)}
                className="fg-input py-1 px-2 text-xs"
              >
                <option value="ALL">All Risk</option>
                <option value="HIGH">High</option>
                <option value="MEDIUM">Medium</option>
                <option value="LOW">Low</option>
              </select>
            </div>
          </div>
          <div className="flex-1 overflow-y-auto divide-y divide-borderline/60">
            {listQuery.isLoading && <div className="p-4"><LoadingCard lines={4} /></div>}
            {listQuery.data?.items.map((item) => {
              const active = item.investigation_id === selectedId;
              return (
                <button
                  key={item.investigation_id}
                  onClick={() => setSelectedId(item.investigation_id)}
                  className={`w-full text-left p-4 transition hover:bg-elevated/60 ${
                    active ? "bg-accent/10 border-l-2 border-accent" : ""
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-xs font-semibold text-ink">
                      {item.transaction_id}
                    </span>
                    <RiskBadge level={item.risk_category} />
                  </div>
                  <div className="mt-1 flex items-center justify-between text-xs text-muted">
                    <span>
                      {item.tx_type} • {formatCurrency(item.amount)}
                    </span>
                    <span className="font-mono tabular text-ink">
                      {item.composite_risk_score.toFixed(2)}
                    </span>
                  </div>
                  <div className="mt-2 flex items-center justify-between">
                    <StatusBadge status={item.status} />
                    <span className="text-[11px] text-muted">
                      {formatDateTime(item.created_at)}
                    </span>
                  </div>
                </button>
              );
            })}
            {!listQuery.isLoading && listQuery.data?.items.length === 0 && (
              <p className="p-6 text-center text-xs text-muted">
                No investigations match this status filter.
              </p>
            )}
          </div>
        </div>

        {/* Right Detail Workspace */}
        <div className="xl:col-span-8 space-y-5">
          {detailQuery.isLoading && <LoadingCard lines={8} />}
          {detailQuery.isError && (
            <ErrorBanner message={(detailQuery.error as Error).message} />
          )}
          {!inv && !detailQuery.isLoading && (
            <div className="fg-card p-10 text-center text-sm text-muted">
              Select an investigation case from the queue or run the multi-agent workflow on a transaction ID.
            </div>
          )}
          {inv && (
            <>
              {/* Header Banner */}
              <div className="fg-card p-5 space-y-4">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <div className="flex items-center gap-2">
                      <ShieldAlert className="h-5 w-5 text-rose-500" />
                      <h2 className="font-mono text-base font-semibold text-ink">
                        {inv.investigation_id}
                      </h2>
                      <RiskBadge level={inv.risk_category} />
                      <StatusBadge status={inv.status} />
                    </div>
                    <p className="mt-1 text-xs text-muted">
                      Transaction{" "}
                      <Link
                        href={`/transactions/${inv.transaction_id}`}
                        className="font-mono text-accent hover:underline"
                      >
                        {inv.transaction_id}
                      </Link>{" "}
                      • {inv.tx_type} • {formatCurrency(inv.amount)} • Uncertainty:{" "}
                      <span className="font-semibold text-ink">
                        {inv.uncertainty_level}
                      </span>{" "}
                      • Synthesis:{" "}
                      <span className="font-mono text-accent">{inv.llm_mode}</span>
                    </p>
                  </div>
                  <div className="text-right">
                    <p className="text-[11px] uppercase tracking-wider text-muted">
                      Composite Triage Index
                    </p>
                    <p className="font-mono text-3xl font-semibold tabular text-ink">
                      {inv.composite_risk_score.toFixed(2)}
                    </p>
                    <p className="text-[10.5px] text-muted">
                      Not a calibrated probability
                    </p>
                  </div>
                </div>

                {/* 4-Signal Breakdown */}
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                  <div className="rounded-lg border border-borderline bg-elevated/60 p-3">
                    <p className="text-[11px] text-muted">ML Probability</p>
                    <p className="mt-1 font-mono text-lg font-semibold tabular text-ink">
                      {formatPct(inv.fraud_probability)}
                    </p>
                  </div>
                  <div className="rounded-lg border border-borderline bg-elevated/60 p-3">
                    <p className="text-[11px] text-muted">Anomaly Score</p>
                    <p className="mt-1 font-mono text-lg font-semibold tabular text-ink">
                      {inv.anomaly_score != null ? inv.anomaly_score.toFixed(2) : "—"}
                    </p>
                  </div>
                  <div className="rounded-lg border border-borderline bg-elevated/60 p-3">
                    <p className="text-[11px] text-muted">Behavioral Index</p>
                    <p className="mt-1 font-mono text-lg font-semibold tabular text-ink">
                      {inv.behavioral_score != null ? inv.behavioral_score.toFixed(2) : "—"}
                    </p>
                  </div>
                  <div className="rounded-lg border border-borderline bg-elevated/60 p-3">
                    <p className="text-[11px] text-muted">Graph Indicator</p>
                    <p className="mt-1 font-mono text-lg font-semibold tabular text-ink">
                      {inv.graph_score != null ? inv.graph_score.toFixed(2) : "—"}
                    </p>
                  </div>
                </div>

                {/* Weighted Signal Contribution Chart + JSON Export */}
                <div className="grid grid-cols-1 gap-4 md:grid-cols-12 items-center">
                  <div className="md:col-span-9 h-32">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        layout="vertical"
                        data={Object.entries(
                          inv.risk_breakdown?.weighted_contributions || {}
                        ).map(([k, v]) => ({
                          signal: k.toUpperCase(),
                          value: Number(v || 0),
                        }))}
                      >
                        <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                        <XAxis type="number" domain={[0, 0.6]} tick={{ fontSize: 10, fill: "#94A3B8" }} />
                        <YAxis type="category" dataKey="signal" width={85} tick={{ fontSize: 10, fill: "#94A3B8" }} />
                        <Tooltip contentStyle={{ backgroundColor: "#0B1324", border: "1px solid #1E2D48", fontSize: "11px" }} />
                        <Bar dataKey="value" name="Weighted Contribution" radius={[0, 4, 4, 0]}>
                          {Object.keys(inv.risk_breakdown?.weighted_contributions || {}).map((k, idx) => (
                            <Cell
                              key={k}
                              fill={["#3B82F6", "#F59E0B", "#8B5CF6", "#10B981"][idx % 4]}
                            />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                  <div className="md:col-span-3 flex flex-col gap-2">
                    <button
                      onClick={() => {
                        const blob = new Blob([JSON.stringify(inv, null, 2)], {
                          type: "application/json",
                        });
                        const url = URL.createObjectURL(blob);
                        const a = document.createElement("a");
                        a.href = url;
                        a.download = `${inv.investigation_id}_dossier.json`;
                        a.click();
                        URL.revokeObjectURL(url);
                      }}
                      className="fg-btn-secondary w-full py-1.5 text-xs"
                    >
                      <Download className="h-3.5 w-3.5" /> Export JSON Dossier
                    </button>
                    <p className="text-[10.5px] text-muted text-center">
                      Weighted heuristic breakdown
                    </p>
                  </div>
                </div>

                {/* AI Summary */}
                <div className="rounded-lg border border-accent/25 bg-accent/5 p-3.5 text-sm leading-relaxed text-ink">
                  {inv.summary}
                </div>
                {inv.uncertainty_notes && (
                  <p className="text-xs text-amber-500 flex items-start gap-1.5">
                    <AlertCircle className="h-3.5 w-3.5 shrink-0 mt-0.5" />
                    <span>{inv.uncertainty_notes}</span>
                  </p>
                )}
              </div>

              {/* Supporting vs Contradictory Evidence */}
              <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                <div className="fg-card p-4">
                  <h3 className="mb-2.5 text-xs font-semibold uppercase tracking-wider text-rose-500">
                    Supporting Risk Evidence
                  </h3>
                  <ul className="space-y-2 text-xs leading-relaxed text-ink">
                    {inv.supporting_evidence.map((item, i) => (
                      <li key={i} className="flex gap-2">
                        <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-rose-500" />
                        <span>{item}</span>
                      </li>
                    ))}
                  </ul>
                </div>
                <div className="fg-card p-4">
                  <h3 className="mb-2.5 text-xs font-semibold uppercase tracking-wider text-emerald-500">
                    Contradictory / Mitigating Factors
                  </h3>
                  <ul className="space-y-2 text-xs leading-relaxed text-ink">
                    {inv.contradictory_evidence.map((item, i) => (
                      <li key={i} className="flex gap-2">
                        <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-emerald-500" />
                        <span>{item}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              </div>

              {/* Graph & Behavioral + Next Steps */}
              <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                <div className="fg-card p-4 space-y-2">
                  <div className="flex items-center justify-between">
                    <h3 className="text-xs font-semibold uppercase tracking-wider text-muted flex items-center gap-1.5">
                      <GitBranch className="h-3.5 w-3.5" /> Graph Relationship Findings
                    </h3>
                    <Link
                      href={`/graph?tx=${encodeURIComponent(inv.transaction_id)}`}
                      className="text-xs text-accent hover:underline"
                    >
                      Open Graph →
                    </Link>
                  </div>
                  <ul className="space-y-1.5 text-xs text-ink">
                    {(inv.graph_findings?.findings || ["No graph findings available."]).map(
                      (f, i) => (
                        <li key={i} className="rounded bg-elevated/70 p-2">
                          {f}
                        </li>
                      )
                    )}
                  </ul>
                  {inv.graph_findings?.caveat && (
                    <p className="text-[11px] text-muted">{inv.graph_findings.caveat}</p>
                  )}
                </div>

                <div className="fg-card p-4 space-y-2">
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-muted flex items-center gap-1.5">
                    <CheckCircle2 className="h-3.5 w-3.5" /> Recommended Investigative Next Steps
                  </h3>
                  <ul className="space-y-1.5 text-xs text-ink">
                    {inv.recommended_next_steps.map((step, i) => (
                      <li key={i} className="rounded bg-elevated/70 p-2">
                        {i + 1}. {step}
                      </li>
                    ))}
                  </ul>
                </div>
              </div>

              {/* Retrieved Policies (RAG) */}
              <div className="fg-card p-4 space-y-3">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-muted flex items-center gap-1.5">
                  <BookOpen className="h-3.5 w-3.5" /> Retrieved Investigation Policies (Educational Examples)
                </h3>
                <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                  {inv.policy_citations.map((pol, idx) => (
                    <div
                      key={idx}
                      className="rounded-lg border border-borderline bg-elevated/50 p-3 text-xs"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-semibold text-ink">
                          {pol.document_name}
                        </span>
                        <span className="rounded bg-accent/15 px-1.5 py-0.5 font-mono text-[10px] text-accent">
                          {pol.doc_id} • {pol.score.toFixed(2)}
                        </span>
                      </div>
                      <p className="mt-1 line-clamp-3 text-muted">{pol.passage}</p>
                    </div>
                  ))}
                  {inv.policy_citations.length === 0 && (
                    <p className="text-xs text-muted">
                      No policy passages met the similarity threshold for this case.
                    </p>
                  )}
                </div>
              </div>

              {/* Execution Timeline (LangGraph) */}
              <div className="fg-card p-4 space-y-3">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-muted flex items-center gap-1.5">
                  <Clock className="h-3.5 w-3.5" /> LangGraph Agent Execution Timeline
                </h3>
                <div className="space-y-2">
                  {inv.agent_logs.map((log) => (
                    <div
                      key={log.id}
                      className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-borderline/70 bg-elevated/40 px-3 py-2 text-xs"
                    >
                      <div className="flex items-center gap-2">
                        <span
                          className={`h-2 w-2 rounded-full ${
                            log.status === "success"
                              ? "bg-emerald-500"
                              : log.status === "partial"
                              ? "bg-amber-500"
                              : "bg-rose-500"
                          }`}
                        />
                        <span className="font-mono font-medium text-ink">
                          {log.agent_name}
                        </span>
                        <span className="text-muted hidden sm:inline">
                          — {log.output_summary}
                        </span>
                      </div>
                      <span className="font-mono text-[11px] tabular text-muted">
                        {log.duration_ms.toFixed(1)} ms
                      </span>
                    </div>
                  ))}
                </div>
              </div>

              {/* Human-in-the-Loop Decision Panel */}
              <div className="fg-card p-5 space-y-3">
                <h3 className="text-sm font-semibold text-ink">
                  Human Analyst Disposition
                </h3>
                <p className="text-xs text-muted">
                  AI agents provide evidence summaries only. Select a human-review status and record your rationale.
                </p>
                <div className="grid grid-cols-1 gap-3 md:grid-cols-4">
                  <select
                    value={newStatus}
                    onChange={(e) => setNewStatus(e.target.value)}
                    className="fg-input"
                  >
                    {REVIEW_STATUSES.map((s) => (
                      <option key={s} value={s}>
                        {s}
                      </option>
                    ))}
                  </select>
                  <input
                    type="text"
                    value={reviewNotes}
                    onChange={(e) => setReviewNotes(e.target.value)}
                    placeholder="Document supporting / mitigating rationale…"
                    className="fg-input md:col-span-2"
                  />
                  <button
                    onClick={() => statusMutation.mutate()}
                    disabled={statusMutation.isPending}
                    className="fg-btn-primary"
                  >
                    {statusMutation.isPending ? (
                      <Loader2 className="h-4 w-4 animate-spin" />
                    ) : (
                      "Update Status"
                    )}
                  </button>
                </div>
                {statusMutation.isSuccess && (
                  <p className="text-xs text-emerald-500">
                    Investigation status persisted and audit-logged.
                  </p>
                )}
                {statusMutation.isError && (
                  <ErrorBanner message={(statusMutation.error as Error).message} />
                )}
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}

export default function InvestigationsPage() {
  return (
    <Suspense fallback={<LoadingCard lines={8} />}>
      <InvestigationCenterInner />
    </Suspense>
  );
}
