"use client";

import React, { useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { Loader2, Sparkles, X } from "lucide-react";
import { apiFetch, formatPct } from "@/lib/api";
import { ErrorBanner, RiskBadge } from "./ui-primitives";

interface PredictResponse {
  fraud_probability: number;
  predicted_class: number;
  decision_threshold: number;
  risk_category: string;
  model_name: string;
  model_version: string;
  latency_ms: number;
  anomaly: {
    classification: string;
    normalized_anomaly_score: number;
  };
  explanation: {
    method: string;
    top_contributions: {
      feature: string;
      value: number;
      contribution: number;
      direction: string;
    }[];
  };
  composite_risk: {
    composite_risk_score: number;
    risk_category: string;
    uncertainty_level: string;
  };
}

export function LiveScorerModal({
  open,
  onClose,
}: {
  open: boolean;
  onClose: () => void;
}) {
  const [form, setForm] = useState({
    step: "250",
    type: "TRANSFER",
    amount: "24500",
    nameOrig: "C999123",
    oldbalanceOrg: "25000",
    newbalanceOrig: "500",
    nameDest: "C888456",
    oldbalanceDest: "0",
    newbalanceDest: "24500",
  });

  const predictMutation = useMutation({
    mutationFn: () =>
      apiFetch<PredictResponse>("/api/transactions/predict", {
        method: "POST",
        body: JSON.stringify({
          step: Number(form.step),
          type: form.type,
          amount: Number(form.amount),
          nameOrig: form.nameOrig.trim(),
          oldbalanceOrg: Number(form.oldbalanceOrg),
          newbalanceOrig: Number(form.newbalanceOrig),
          nameDest: form.nameDest.trim(),
          oldbalanceDest: Number(form.oldbalanceDest),
          newbalanceDest: Number(form.newbalanceDest),
        }),
      }),
  });

  if (!open) return null;

  const setField = (k: keyof typeof form, v: string) =>
    setForm((prev) => ({ ...prev, [k]: v }));

  const res = predictMutation.data;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/65 p-4 backdrop-blur-sm">
      <div className="fg-card w-full max-w-2xl max-h-[90vh] overflow-y-auto p-6 space-y-5">
        <div className="flex items-start justify-between">
          <div>
            <h2 className="flex items-center gap-2 text-base font-semibold text-ink">
              <Sparkles className="h-4 w-4 text-accent" />
              Live Transaction Risk Scorer
            </h2>
            <p className="mt-0.5 text-xs text-muted">
              Calls <code>POST /api/transactions/predict</code> using the active calibrated ML model, Isolation Forest, and SHAP explainer.
            </p>
          </div>
          <button
            onClick={onClose}
            className="rounded-lg p-1 text-muted hover:bg-elevated hover:text-ink"
            aria-label="Close live scorer"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            predictMutation.mutate();
          }}
          className="grid grid-cols-2 gap-3 sm:grid-cols-3 text-xs"
        >
          <div>
            <label className="mb-1 block text-muted">Type</label>
            <select
              value={form.type}
              onChange={(e) => setField("type", e.target.value)}
              className="fg-input w-full py-1.5 text-xs"
            >
              <option value="TRANSFER">TRANSFER</option>
              <option value="CASH_OUT">CASH_OUT</option>
              <option value="PAYMENT">PAYMENT</option>
              <option value="CASH_IN">CASH_IN</option>
              <option value="DEBIT">DEBIT</option>
            </select>
          </div>
          <div>
            <label className="mb-1 block text-muted">Amount (USD)</label>
            <input
              type="number"
              step="0.01"
              value={form.amount}
              onChange={(e) => setField("amount", e.target.value)}
              className="fg-input w-full py-1.5 font-mono text-xs"
              required
            />
          </div>
          <div>
            <label className="mb-1 block text-muted">Time Step (Hour)</label>
            <input
              type="number"
              value={form.step}
              onChange={(e) => setField("step", e.target.value)}
              className="fg-input w-full py-1.5 font-mono text-xs"
              required
            />
          </div>
          <div>
            <label className="mb-1 block text-muted">Origin Account</label>
            <input
              value={form.nameOrig}
              onChange={(e) => setField("nameOrig", e.target.value)}
              className="fg-input w-full py-1.5 font-mono text-xs"
              required
            />
          </div>
          <div>
            <label className="mb-1 block text-muted">Old Origin Bal</label>
            <input
              type="number"
              step="0.01"
              value={form.oldbalanceOrg}
              onChange={(e) => setField("oldbalanceOrg", e.target.value)}
              className="fg-input w-full py-1.5 font-mono text-xs"
              required
            />
          </div>
          <div>
            <label className="mb-1 block text-muted">New Origin Bal</label>
            <input
              type="number"
              step="0.01"
              value={form.newbalanceOrig}
              onChange={(e) => setField("newbalanceOrig", e.target.value)}
              className="fg-input w-full py-1.5 font-mono text-xs"
              required
            />
          </div>
          <div>
            <label className="mb-1 block text-muted">Dest Account / Merchant</label>
            <input
              value={form.nameDest}
              onChange={(e) => setField("nameDest", e.target.value)}
              className="fg-input w-full py-1.5 font-mono text-xs"
              required
            />
          </div>
          <div>
            <label className="mb-1 block text-muted">Old Dest Bal</label>
            <input
              type="number"
              step="0.01"
              value={form.oldbalanceDest}
              onChange={(e) => setField("oldbalanceDest", e.target.value)}
              className="fg-input w-full py-1.5 font-mono text-xs"
              required
            />
          </div>
          <div>
            <label className="mb-1 block text-muted">New Dest Bal</label>
            <input
              type="number"
              step="0.01"
              value={form.newbalanceDest}
              onChange={(e) => setField("newbalanceDest", e.target.value)}
              className="fg-input w-full py-1.5 font-mono text-xs"
              required
            />
          </div>
          <div className="col-span-2 sm:col-span-3 flex items-center justify-end gap-2 pt-1">
            <button
              type="button"
              onClick={() =>
                setForm({
                  step: "12",
                  type: "PAYMENT",
                  amount: "42.50",
                  nameOrig: "C100025",
                  oldbalanceOrg: "4200",
                  newbalanceOrig: "4157.50",
                  nameDest: "M500010",
                  oldbalanceDest: "0",
                  newbalanceDest: "0",
                })
              }
              className="fg-btn-secondary py-1.5 text-xs"
            >
              Load Benign Preset
            </button>
            <button
              type="submit"
              disabled={predictMutation.isPending}
              className="fg-btn-primary py-1.5 text-xs"
            >
              {predictMutation.isPending && (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              )}
              Score Transaction
            </button>
          </div>
        </form>

        {predictMutation.isError && (
          <ErrorBanner message={(predictMutation.error as Error).message} />
        )}

        {res && (
          <div className="rounded-xl border border-borderline bg-elevated/60 p-4 space-y-3">
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 text-xs">
              <div>
                <p className="text-muted">ML Fraud Prob</p>
                <p className="mt-0.5 font-mono text-xl font-semibold tabular text-ink">
                  {formatPct(res.fraud_probability)}
                </p>
              </div>
              <div>
                <p className="text-muted">Anomaly (IsoForest)</p>
                <p className="mt-0.5 font-mono text-base font-semibold text-ink">
                  {res.anomaly.classification}
                </p>
                <p className="font-mono text-[10.5px] text-muted">
                  Score {res.anomaly.normalized_anomaly_score.toFixed(3)}
                </p>
              </div>
              <div>
                <p className="text-muted">Risk Tier</p>
                <div className="mt-1">
                  <RiskBadge level={res.composite_risk.risk_category} />
                </div>
                <p className="mt-1 text-[10.5px] text-muted">
                  Uncertainty: {res.composite_risk.uncertainty_level}
                </p>
              </div>
              <div>
                <p className="text-muted">Latency / Model</p>
                <p className="mt-0.5 font-mono text-sm font-medium text-ink">
                  {res.latency_ms.toFixed(2)} ms
                </p>
                <p className="truncate font-mono text-[10.5px] text-muted">
                  {res.model_name}
                </p>
              </div>
            </div>

            <div className="border-t border-borderline pt-2.5">
              <p className="mb-1.5 text-[11px] font-semibold uppercase tracking-wider text-muted">
                Top Local SHAP Contributions ({res.explanation.method})
              </p>
              <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2 text-xs">
                {res.explanation.top_contributions.slice(0, 6).map((c) => (
                  <div
                    key={c.feature}
                    className="flex items-center justify-between rounded bg-surface px-2.5 py-1.5"
                  >
                    <span className="font-mono text-muted truncate pr-2">
                      {c.feature}
                    </span>
                    <span
                      className={`font-mono tabular font-medium ${
                        c.contribution >= 0 ? "text-rose-500" : "text-emerald-500"
                      }`}
                    >
                      {c.contribution >= 0 ? "+" : ""}
                      {c.contribution.toFixed(4)}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
