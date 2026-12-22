"use client";

import React, { useEffect, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { apiFetch, formatDateTime, formatPct } from "@/lib/api";
import { ErrorBanner, KpiCard, LoadingCard, PageHeader } from "@/components/ui-primitives";

interface ModelEvalEntry {
  key: string;
  version_tag: string;
  model_name: string;
  algorithm: string;
  is_calibrated: boolean;
  calibration_method: string;
  calibration_comparison?: Record<string, number>;
  decision_threshold: number;
  high_recall_threshold?: { threshold: number; precision: number; recall: number; f1: number } | null;
  hyperparameters?: Record<string, unknown>;
  tuning_summary?: {
    cv_splits: number;
    n_candidates_evaluated: number;
    best_cv_pr_auc: number | null;
  };
  mlflow_run_id: string | null;
  metrics: {
    sample_count: number;
    positive_count: number;
    precision: number;
    recall: number;
    f1_score: number;
    roc_auc: number;
    pr_auc: number;
    log_loss?: number;
    brier_score: number;
    false_positive_rate: number;
    false_negative_rate: number;
    inference_latency_ms: number;
    confusion_matrix: { tn: number; fp: number; fn: number; tp: number };
    roc_curve: { x: number; y: number }[];
    pr_curve: { x: number; y: number }[];
    calibration_curve?: { mean_predicted: number; fraction_positive: number }[];
  };
  explainability: {
    method: string;
    feature_importance: { feature: string; mean_abs_shap: number }[];
  };
}

interface ComparisonPayload {
  active_version_tag: string;
  dataset_version: string;
  split_sizes: { train: number; val: number; test: number };
  models: ModelEvalEntry[];
}

interface MetricsPayload {
  evaluation_history: {
    id: number;
    version_tag: string;
    model_name: string;
    is_active: boolean;
    pr_auc: number;
    roc_auc: number;
    f1_score: number;
    threshold: number;
    latency_ms: number;
    mlflow_run_id: string | null;
    evaluated_at: string;
  }[];
}

interface DriftPayload {
  overall_status: string;
  reference_count: number;
  current_count: number;
  feature_drift: {
    feature: string;
    psi: number;
    status: string;
    ks_statistic: number;
    ks_pvalue: number;
    ref_mean: number;
    cur_mean: number;
  }[];
  prediction_drift: {
    psi: number;
    status: string;
    ref_mean_prob: number;
    cur_mean_prob: number;
  } | null;
  caveat: string;
}

interface ThresholdSim {
  threshold: number;
  precision: number;
  recall: number;
  f1_score: number;
  false_positive_rate: number;
  false_negative_rate: number;
  flagged_count: number;
  confusion_matrix: { tn: number; fp: number; fn: number; tp: number };
}

export default function ModelPerformancePage() {
  const [threshold, setThreshold] = useState(0.28);

  const compQuery = useQuery<ComparisonPayload>({
    queryKey: ["models-comparison"],
    queryFn: () => apiFetch<ComparisonPayload>("/api/models/comparison"),
  });

  const histQuery = useQuery<MetricsPayload>({
    queryKey: ["models-metrics"],
    queryFn: () => apiFetch<MetricsPayload>("/api/models/metrics"),
  });

  const driftQuery = useQuery<DriftPayload>({
    queryKey: ["monitoring-drift"],
    queryFn: () => apiFetch<DriftPayload>("/api/monitoring/drift"),
  });

  const simMutation = useMutation({
    mutationFn: (thr: number) =>
      apiFetch<ThresholdSim>("/api/models/threshold-simulate", {
        method: "POST",
        body: JSON.stringify({ threshold: thr }),
      }),
  });

  const active =
    compQuery.data?.models.find(
      (m) => m.version_tag === compQuery.data?.active_version_tag
    ) || compQuery.data?.models[0];

  useEffect(() => {
    if (active?.decision_threshold != null) {
      setThreshold(active.decision_threshold);
    }
  }, [active?.version_tag, active?.decision_threshold]);

  const sim = simMutation.data;
  const cm = sim ? sim.confusion_matrix : active?.metrics.confusion_matrix;

  const comparisonBarData = (compQuery.data?.models || []).map((m) => ({
    name: m.model_name.replace(" (SMOTE)", ""),
    "PR-AUC": m.metrics.pr_auc,
    "ROC-AUC": m.metrics.roc_auc,
    Precision: m.metrics.precision,
    Recall: m.metrics.recall,
    F1: m.metrics.f1_score,
  }));

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="ML Evaluation & Drift Monitoring"
        title="Model Performance Center"
        subtitle="Held-out chronological evaluation metrics, TimeSeriesSplit tuning summaries, calibration curves, live threshold simulation, global SHAP importance, and PSI drift checks."
      />

      {compQuery.isError && (
        <ErrorBanner message={(compQuery.error as Error).message} />
      )}

      {compQuery.isLoading || !active ? (
        <LoadingCard lines={10} />
      ) : (
        <>
          <div className="grid grid-cols-2 gap-4 md:grid-cols-3 xl:grid-cols-6">
            <KpiCard
              label="PR-AUC"
              value={active.metrics.pr_auc.toFixed(4)}
              tone="accent"
              hint="Primary imbalanced metric"
            />
            <KpiCard label="ROC-AUC" value={active.metrics.roc_auc.toFixed(4)} />
            <KpiCard label="Precision" value={formatPct(active.metrics.precision)} />
            <KpiCard
              label="Recall"
              value={formatPct(active.metrics.recall)}
              tone="success"
            />
            <KpiCard label="F1-Score" value={active.metrics.f1_score.toFixed(4)} />
            <KpiCard
              label="Brier / Latency"
              value={active.metrics.brier_score.toFixed(4)}
              hint={`${active.metrics.inference_latency_ms.toFixed(4)} ms/tx`}
            />
          </div>

          {/* Model Comparison Grouped Bar Chart + Table */}
          <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
            <div className="fg-card p-5 xl:col-span-5">
              <h2 className="mb-1 text-sm font-semibold text-ink">
                Model Metric Comparison
              </h2>
              <p className="mb-3 text-xs text-muted">
                Held-out chronological test split ({compQuery.data?.split_sizes.test.toLocaleString()} rows)
              </p>
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={comparisonBarData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.15)" />
                    <XAxis dataKey="name" tick={{ fontSize: 10.5, fill: "#94A3B8" }} />
                    <YAxis domain={[0, 1]} tick={{ fontSize: 10.5, fill: "#94A3B8" }} />
                    <Tooltip
                      contentStyle={{ backgroundColor: "#0B1324", border: "1px solid #1E2D48", fontSize: "12px" }}
                    />
                    <Legend wrapperStyle={{ fontSize: "11px" }} />
                    <Bar dataKey="PR-AUC" fill="#3B82F6" radius={[3, 3, 0, 0]} />
                    <Bar dataKey="Precision" fill="#10B981" radius={[3, 3, 0, 0]} />
                    <Bar dataKey="Recall" fill="#F59E0B" radius={[3, 3, 0, 0]} />
                    <Bar dataKey="F1" fill="#8B5CF6" radius={[3, 3, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="fg-card overflow-hidden xl:col-span-7">
              <div className="border-b border-borderline px-5 py-4">
                <h2 className="text-sm font-semibold text-ink">
                  Evaluated Models & Tuning Metadata
                </h2>
                <p className="text-xs text-muted">
                  Train {compQuery.data?.split_sizes.train.toLocaleString()} • Val{" "}
                  {compQuery.data?.split_sizes.val.toLocaleString()} • Test{" "}
                  {compQuery.data?.split_sizes.test.toLocaleString()} • Dataset{" "}
                  {compQuery.data?.dataset_version}
                </p>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-borderline bg-elevated/70 text-[10.5px] uppercase tracking-wider text-muted">
                    <tr>
                      <th className="px-4 py-3">Model</th>
                      <th className="px-3 py-3 text-right">PR-AUC</th>
                      <th className="px-3 py-3 text-right">ROC-AUC</th>
                      <th className="px-3 py-3 text-right">F1</th>
                      <th className="px-3 py-3 text-right">Brier</th>
                      <th className="px-3 py-3 text-right">Thr</th>
                      <th className="px-3 py-3">Calibrator</th>
                      <th className="px-3 py-3 text-right">CV PR-AUC</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-borderline/60">
                    {compQuery.data?.models.map((m) => (
                      <tr
                        key={m.version_tag}
                        className={m.version_tag === active.version_tag ? "bg-accent/5" : ""}
                      >
                        <td className="px-4 py-3 font-medium text-ink">
                          {m.model_name}
                          {m.version_tag === active.version_tag && (
                            <span className="ml-1.5 rounded bg-accent/20 px-1.5 py-0.5 text-[10px] text-accent">
                              ACTIVE
                            </span>
                          )}
                        </td>
                        <td className="px-3 py-3 text-right font-mono tabular">{m.metrics.pr_auc.toFixed(4)}</td>
                        <td className="px-3 py-3 text-right font-mono tabular">{m.metrics.roc_auc.toFixed(4)}</td>
                        <td className="px-3 py-3 text-right font-mono tabular">{m.metrics.f1_score.toFixed(4)}</td>
                        <td className="px-3 py-3 text-right font-mono tabular">{m.metrics.brier_score.toFixed(5)}</td>
                        <td className="px-3 py-3 text-right font-mono tabular">{m.decision_threshold.toFixed(3)}</td>
                        <td className="px-3 py-3 font-mono text-[11px] text-muted">{m.calibration_method}</td>
                        <td className="px-3 py-3 text-right font-mono tabular text-muted">
                          {m.tuning_summary?.best_cv_pr_auc?.toFixed(4) ?? "—"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {active.hyperparameters && (
                <div className="border-t border-borderline px-5 py-3 text-[11px] text-muted">
                  <span className="font-semibold text-ink">Active Best Params:</span>{" "}
                  <code className="font-mono">{JSON.stringify(active.hyperparameters)}</code>
                </div>
              )}
            </div>
          </div>

          {/* Curves Row (PR, ROC, Reliability) */}
          <div className="grid grid-cols-1 gap-6 xl:grid-cols-3">
            <div className="fg-card p-5">
              <h2 className="mb-1 text-sm font-semibold text-ink">Precision-Recall Curve</h2>
              <p className="mb-3 text-xs text-muted">Recall (x) vs Precision (y)</p>
              <div className="h-56 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={active.metrics.pr_curve}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.15)" />
                    <XAxis dataKey="x" type="number" domain={[0, 1]} tick={{ fontSize: 10.5, fill: "#94A3B8" }} />
                    <YAxis domain={[0, 1]} tick={{ fontSize: 10.5, fill: "#94A3B8" }} />
                    <Tooltip contentStyle={{ backgroundColor: "#0B1324", border: "1px solid #1E2D48", fontSize: "12px" }} />
                    <Line type="monotone" dataKey="y" name="Precision" stroke="#3B82F6" strokeWidth={2.2} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="fg-card p-5">
              <h2 className="mb-1 text-sm font-semibold text-ink">ROC Curve</h2>
              <p className="mb-3 text-xs text-muted">FPR (x) vs True Positive Rate (y)</p>
              <div className="h-56 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={active.metrics.roc_curve}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.15)" />
                    <XAxis dataKey="x" type="number" domain={[0, 1]} tick={{ fontSize: 10.5, fill: "#94A3B8" }} />
                    <YAxis domain={[0, 1]} tick={{ fontSize: 10.5, fill: "#94A3B8" }} />
                    <Tooltip contentStyle={{ backgroundColor: "#0B1324", border: "1px solid #1E2D48", fontSize: "12px" }} />
                    <Line type="monotone" dataKey="y" name="TPR" stroke="#10B981" strokeWidth={2.2} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="fg-card p-5">
              <h2 className="mb-1 text-sm font-semibold text-ink">Calibration Reliability Curve</h2>
              <p className="mb-3 text-xs text-muted">
                Predicted prob vs observed fraud rate ({active.calibration_method})
              </p>
              <div className="h-56 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={active.metrics.calibration_curve || []}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.15)" />
                    <XAxis dataKey="mean_predicted" type="number" domain={[0, 1]} tick={{ fontSize: 10.5, fill: "#94A3B8" }} />
                    <YAxis domain={[0, 1]} tick={{ fontSize: 10.5, fill: "#94A3B8" }} />
                    <ReferenceLine
                      segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]}
                      stroke="#64748B"
                      strokeDasharray="4 4"
                    />
                    <Tooltip contentStyle={{ backgroundColor: "#0B1324", border: "1px solid #1E2D48", fontSize: "12px" }} />
                    <Line
                      type="monotone"
                      dataKey="fraction_positive"
                      name="Observed Rate"
                      stroke="#F59E0B"
                      strokeWidth={2.2}
                      dot={{ r: 3.5 }}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* Threshold Tuner + Global SHAP */}
          <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
            <div className="fg-card p-5 space-y-4">
              <div>
                <h2 className="text-sm font-semibold text-ink">Interactive Threshold Tuning</h2>
                <p className="text-xs text-muted">
                  Live recalculation via <code>POST /api/models/threshold-simulate</code> on held-out probabilities
                </p>
              </div>
              <div className="space-y-2">
                <div className="flex justify-between text-xs">
                  <span className="text-muted">Operating Threshold</span>
                  <span className="font-mono font-semibold text-accent">
                    {threshold.toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  min={0.05}
                  max={0.95}
                  step={0.01}
                  value={threshold}
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    setThreshold(v);
                    simMutation.mutate(v);
                  }}
                  className="w-full accent-blue-500"
                />
              </div>

              {cm && (
                <div className="grid grid-cols-2 gap-3 text-center">
                  <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 p-3">
                    <p className="text-[10.5px] uppercase text-muted">True Negative (TN)</p>
                    <p className="mt-1 font-mono text-xl font-semibold text-emerald-500 tabular">{cm.tn}</p>
                  </div>
                  <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 p-3">
                    <p className="text-[10.5px] uppercase text-muted">False Positive (FP)</p>
                    <p className="mt-1 font-mono text-xl font-semibold text-amber-500 tabular">{cm.fp}</p>
                  </div>
                  <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 p-3">
                    <p className="text-[10.5px] uppercase text-muted">False Negative (FN)</p>
                    <p className="mt-1 font-mono text-xl font-semibold text-rose-500 tabular">{cm.fn}</p>
                  </div>
                  <div className="rounded-lg border border-accent/30 bg-accent/10 p-3">
                    <p className="text-[10.5px] uppercase text-muted">True Positive (TP)</p>
                    <p className="mt-1 font-mono text-xl font-semibold text-accent tabular">{cm.tp}</p>
                  </div>
                </div>
              )}
              {sim && (
                <p className="text-xs font-mono text-muted">
                  Simulated → Prec {formatPct(sim.precision)} | Rec {formatPct(sim.recall)} | F1 {sim.f1_score.toFixed(4)} | FPR {formatPct(sim.false_positive_rate)} | Flagged {sim.flagged_count}
                </p>
              )}
            </div>

            <div className="fg-card p-5">
              <h2 className="mb-1 text-sm font-semibold text-ink">
                Global Feature Importance (SHAP)
              </h2>
              <p className="mb-3 text-xs text-muted">
                Method: {active.explainability.method} — statistical correlation magnitude, not causality
              </p>
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={active.explainability.feature_importance.slice(0, 12)}
                    layout="vertical"
                    margin={{ left: 20 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.15)" />
                    <XAxis type="number" tick={{ fontSize: 10.5, fill: "#94A3B8" }} />
                    <YAxis
                      type="category"
                      dataKey="feature"
                      width={145}
                      tick={{ fontSize: 10.5, fill: "#94A3B8" }}
                    />
                    <Tooltip contentStyle={{ backgroundColor: "#0B1324", border: "1px solid #1E2D48", fontSize: "12px" }} />
                    <Bar dataKey="mean_abs_shap" name="Mean |SHAP|" fill="#3B82F6" radius={[0, 4, 4, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* Data Drift Table (PSI + KS) */}
          {driftQuery.data && (
            <div className="fg-card overflow-hidden">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-borderline px-5 py-4">
                <div>
                  <h2 className="text-sm font-semibold text-ink">
                    Data Drift Monitoring (PSI & KS Statistic)
                  </h2>
                  <p className="text-xs text-muted">
                    Train reference ({driftQuery.data.reference_count.toLocaleString()}) vs test window ({driftQuery.data.current_count.toLocaleString()})
                  </p>
                </div>
                <span className="rounded-full border border-borderline bg-elevated px-2.5 py-1 text-xs font-medium capitalize text-ink">
                  {driftQuery.data.overall_status.replace(/_/g, " ")}
                </span>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-borderline bg-elevated/70 text-[10.5px] uppercase tracking-wider text-muted">
                    <tr>
                      <th className="px-4 py-2.5">Feature</th>
                      <th className="px-4 py-2.5 text-right">PSI</th>
                      <th className="px-4 py-2.5 text-right">KS Stat</th>
                      <th className="px-4 py-2.5 text-right">Ref Mean</th>
                      <th className="px-4 py-2.5 text-right">Cur Mean</th>
                      <th className="px-4 py-2.5">Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-borderline/60">
                    {driftQuery.data.feature_drift.slice(0, 10).map((fd) => (
                      <tr key={fd.feature}>
                        <td className="px-4 py-2.5 font-mono text-ink">{fd.feature}</td>
                        <td className="px-4 py-2.5 text-right font-mono tabular">{fd.psi.toFixed(4)}</td>
                        <td className="px-4 py-2.5 text-right font-mono tabular text-muted">{fd.ks_statistic.toFixed(4)}</td>
                        <td className="px-4 py-2.5 text-right font-mono tabular text-muted">{fd.ref_mean.toFixed(2)}</td>
                        <td className="px-4 py-2.5 text-right font-mono tabular text-ink">{fd.cur_mean.toFixed(2)}</td>
                        <td className="px-4 py-2.5">
                          <span
                            className={`text-[11px] font-medium capitalize ${
                              fd.status === "stable"
                                ? "text-emerald-500"
                                : fd.status === "moderate_shift"
                                ? "text-amber-500"
                                : "text-rose-500"
                            }`}
                          >
                            {fd.status.replace(/_/g, " ")}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="border-t border-borderline px-5 py-3 text-[11px] text-muted">
                {driftQuery.data.caveat}
              </p>
            </div>
          )}

          {/* Evaluation History */}
          {histQuery.data?.evaluation_history?.length ? (
            <div className="fg-card overflow-hidden">
              <div className="border-b border-borderline px-5 py-3.5">
                <h2 className="text-sm font-semibold text-ink">
                  Persisted Evaluation History (Database & MLflow)
                </h2>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-borderline bg-elevated/70 text-[10.5px] uppercase tracking-wider text-muted">
                    <tr>
                      <th className="px-4 py-2.5">Version Tag</th>
                      <th className="px-4 py-2.5">Model</th>
                      <th className="px-4 py-2.5 text-right">PR-AUC</th>
                      <th className="px-4 py-2.5 text-right">ROC-AUC</th>
                      <th className="px-4 py-2.5 text-right">F1</th>
                      <th className="px-4 py-2.5">MLflow Run</th>
                      <th className="px-4 py-2.5">Evaluated</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-borderline/60">
                    {histQuery.data.evaluation_history.map((r) => (
                      <tr key={r.id}>
                        <td className="px-4 py-2.5 font-mono text-ink">{r.version_tag}</td>
                        <td className="px-4 py-2.5 text-muted">{r.model_name}</td>
                        <td className="px-4 py-2.5 text-right font-mono tabular">{r.pr_auc.toFixed(4)}</td>
                        <td className="px-4 py-2.5 text-right font-mono tabular">{r.roc_auc.toFixed(4)}</td>
                        <td className="px-4 py-2.5 text-right font-mono tabular">{r.f1_score.toFixed(4)}</td>
                        <td className="px-4 py-2.5 font-mono text-[11px] text-muted">
                          {r.mlflow_run_id ? r.mlflow_run_id.slice(0, 12) : "—"}
                        </td>
                        <td className="px-4 py-2.5 text-muted tabular">{formatDateTime(r.evaluated_at)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ) : null}
        </>
      )}
    </div>
  );
}
