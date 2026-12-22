"use client";

import React, { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { FileUp, ShieldCheck } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { apiFetch, formatDateTime } from "@/lib/api";
import {
  EmptyState,
  ErrorBanner,
  KpiCard,
  LoadingCard,
  PageHeader,
  SuccessBanner,
} from "@/components/ui-primitives";

interface QualityReport {
  dataset_version: string;
  total_records: number;
  total_columns: number;
  duplicate_records: number;
  potential_key_duplicates: number;
  missing_values: Record<string, number>;
  missing_ratio: number;
  fraud_rate: number | null;
  class_distribution: Record<string, number>;
  type_distribution: Record<string, number>;
  feature_distributions: Record<
    string,
    {
      mean: number;
      std: number;
      min: number;
      median: number;
      p95: number;
      max: number;
    }
  >;
  amount_histogram: { bucket: string; count: number }[];
  outliers: Record<string, number>;
  validation: { is_valid: boolean; errors: string[]; warnings: string[] };
}

interface DatasetCenterPayload {
  active_dataset_report: QualityReport | null;
  uploaded_datasets: {
    doc_id: string;
    filename: string;
    version: string;
    record_count: number;
    validation_status: string;
    uploaded_at: string;
  }[];
}

interface AuditEntry {
  id: number;
  actor_email: string;
  action: string;
  resource_type: string;
  resource_id: string | null;
  status: string;
  created_at: string;
}

export default function DatasetsPage() {
  const qc = useQueryClient();
  const [tab, setTab] = useState<"quality" | "audit">("quality");
  const [auditFilter, setAuditFilter] = useState("");
  const [uploadMsg, setUploadMsg] = useState<{ ok: boolean; text: string } | null>(null);

  const dsQuery = useQuery<DatasetCenterPayload>({
    queryKey: ["dataset-quality"],
    queryFn: () => apiFetch<DatasetCenterPayload>("/api/datasets/quality"),
  });

  const auditQuery = useQuery<AuditEntry[]>({
    queryKey: ["audit-logs", auditFilter],
    queryFn: () =>
      apiFetch<AuditEntry[]>(
        `/api/audit-logs?limit=80${
          auditFilter.trim() ? `&action=${encodeURIComponent(auditFilter.trim())}` : ""
        }`
      ),
    enabled: tab === "audit",
  });

  const uploadMutation = useMutation({
    mutationFn: async (file: File) => {
      const fd = new FormData();
      fd.append("file", file);
      return apiFetch<{
        doc_id: string;
        validation_status: string;
        quality_report: QualityReport;
      }>("/api/datasets/upload", { method: "POST", body: fd });
    },
    onSuccess: (res) => {
      setUploadMsg({
        ok: res.validation_status === "valid",
        text:
          res.validation_status === "valid"
            ? `Validated & stored ${res.doc_id} (${res.quality_report.total_records.toLocaleString()} rows).`
            : `Upload rejected schema check: ${res.quality_report.validation.errors.join("; ")}`,
      });
      qc.invalidateQueries({ queryKey: ["dataset-quality"] });
      qc.invalidateQueries({ queryKey: ["audit-logs"] });
    },
    onError: (err) => setUploadMsg({ ok: false, text: (err as Error).message }),
  });

  const rep = dsQuery.data?.active_dataset_report;
  const typeChart = rep
    ? Object.entries(rep.type_distribution).map(([name, count]) => ({ name, count }))
    : [];

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Data Governance & Integrity"
        title="Dataset Quality & Audit Center"
        subtitle="Audit schema integrity, class imbalance, numerical distributions, IQR outliers, validated CSV uploads, and immutable system action logs."
        actions={
          <div className="flex rounded-lg border border-borderline bg-elevated p-0.5 text-xs">
            <button
              onClick={() => setTab("quality")}
              className={`rounded-md px-3 py-1.5 font-medium transition ${
                tab === "quality" ? "bg-accent text-white" : "text-muted hover:text-ink"
              }`}
            >
              Data Quality
            </button>
            <button
              onClick={() => setTab("audit")}
              className={`rounded-md px-3 py-1.5 font-medium transition ${
                tab === "audit" ? "bg-accent text-white" : "text-muted hover:text-ink"
              }`}
            >
              Audit Logs
            </button>
          </div>
        }
      />

      {tab === "quality" ? (
        <>
          {dsQuery.isError && <ErrorBanner message={(dsQuery.error as Error).message} />}
          {dsQuery.isLoading ? (
            <LoadingCard lines={8} />
          ) : (
            <>
              {rep && (
                <>
                  <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
                    <KpiCard
                      label="Total Records"
                      value={rep.total_records.toLocaleString()}
                      hint={`Version: ${rep.dataset_version} (${rep.total_columns} cols)`}
                    />
                    <KpiCard
                      label="Fraud Class Rate"
                      value={rep.fraud_rate != null ? `${(rep.fraud_rate * 100).toFixed(2)}%` : "Unlabeled"}
                      tone="warning"
                      hint={`${rep.class_distribution.fraud ?? 0} fraud / ${rep.class_distribution.legitimate ?? 0} legit`}
                    />
                    <KpiCard
                      label="Duplicate Records"
                      value={String(rep.duplicate_records)}
                      hint={`Potential key dupes: ${rep.potential_key_duplicates}`}
                    />
                    <KpiCard
                      label="Missing Cell Ratio"
                      value={`${(rep.missing_ratio * 100).toFixed(3)}%`}
                      tone={rep.validation.is_valid ? "success" : "danger"}
                      hint={rep.validation.is_valid ? "Schema Validated" : "Schema Issues"}
                      icon={<ShieldCheck className="h-4 w-4" />}
                    />
                  </div>

                  <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
                    <div className="fg-card p-5">
                      <h2 className="mb-3 text-sm font-semibold text-ink">
                        Transaction Type Distribution
                      </h2>
                      <div className="h-60 w-full">
                        <ResponsiveContainer width="100%" height="100%">
                          <BarChart data={typeChart}>
                            <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.15)" />
                            <XAxis dataKey="name" tick={{ fontSize: 11, fill: "#94A3B8" }} />
                            <YAxis tick={{ fontSize: 11, fill: "#94A3B8" }} />
                            <Tooltip contentStyle={{ backgroundColor: "#0B1324", border: "1px solid #1E2D48", fontSize: "12px" }} />
                            <Bar dataKey="count" fill="#3B82F6" radius={[4, 4, 0, 0]} />
                          </BarChart>
                        </ResponsiveContainer>
                      </div>
                    </div>

                    <div className="fg-card p-5">
                      <h2 className="mb-3 text-sm font-semibold text-ink">
                        Amount Distribution Histogram
                      </h2>
                      <div className="h-60 w-full">
                        <ResponsiveContainer width="100%" height="100%">
                          <BarChart data={rep.amount_histogram}>
                            <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.15)" />
                            <XAxis dataKey="bucket" tick={{ fontSize: 10.5, fill: "#94A3B8" }} />
                            <YAxis tick={{ fontSize: 11, fill: "#94A3B8" }} />
                            <Tooltip contentStyle={{ backgroundColor: "#0B1324", border: "1px solid #1E2D48", fontSize: "12px" }} />
                            <Bar dataKey="count" fill="#10B981" radius={[4, 4, 0, 0]} />
                          </BarChart>
                        </ResponsiveContainer>
                      </div>
                    </div>
                  </div>

                  {/* Feature Distribution & Outliers Table */}
                  <div className="fg-card overflow-hidden">
                    <div className="border-b border-borderline px-5 py-3.5">
                      <h2 className="text-sm font-semibold text-ink">
                        Numeric Feature Distributions & IQR Outliers
                      </h2>
                    </div>
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs">
                        <thead className="border-b border-borderline bg-elevated/70 text-[10.5px] uppercase tracking-wider text-muted">
                          <tr>
                            <th className="px-4 py-2.5">Column</th>
                            <th className="px-4 py-2.5 text-right">Mean</th>
                            <th className="px-4 py-2.5 text-right">Std Dev</th>
                            <th className="px-4 py-2.5 text-right">Min</th>
                            <th className="px-4 py-2.5 text-right">Median</th>
                            <th className="px-4 py-2.5 text-right">P95</th>
                            <th className="px-4 py-2.5 text-right">Max</th>
                            <th className="px-4 py-2.5 text-right">IQR Outliers</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-borderline/60">
                          {Object.entries(rep.feature_distributions || {}).map(([col, st]) => (
                            <tr key={col}>
                              <td className="px-4 py-2.5 font-mono text-ink">{col}</td>
                              <td className="px-4 py-2.5 text-right font-mono tabular">{st.mean.toLocaleString()}</td>
                              <td className="px-4 py-2.5 text-right font-mono tabular text-muted">{st.std.toLocaleString()}</td>
                              <td className="px-4 py-2.5 text-right font-mono tabular text-muted">{st.min.toLocaleString()}</td>
                              <td className="px-4 py-2.5 text-right font-mono tabular">{st.median.toLocaleString()}</td>
                              <td className="px-4 py-2.5 text-right font-mono tabular">{st.p95.toLocaleString()}</td>
                              <td className="px-4 py-2.5 text-right font-mono tabular">{st.max.toLocaleString()}</td>
                              <td className="px-4 py-2.5 text-right font-mono tabular text-amber-500">
                                {(rep.outliers?.[col] ?? 0).toLocaleString()}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </>
              )}

              {/* CSV Upload */}
              <div className="fg-card p-5 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h2 className="text-sm font-semibold text-ink">
                      Upload CSV Dataset (PaySim-Compatible Schema)
                    </h2>
                    <p className="text-xs text-muted">
                      Required: step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig, nameDest, oldbalanceDest, newbalanceDest (15 MB limit)
                    </p>
                  </div>
                  <label className="fg-btn-primary cursor-pointer text-xs">
                    <FileUp className="h-4 w-4" />
                    {uploadMutation.isPending ? "Validating…" : "Choose CSV File"}
                    <input
                      type="file"
                      accept=".csv"
                      className="hidden"
                      onChange={(e) => {
                        const f = e.target.files?.[0];
                        if (f) uploadMutation.mutate(f);
                        e.target.value = "";
                      }}
                    />
                  </label>
                </div>

                {uploadMsg &&
                  (uploadMsg.ok ? (
                    <SuccessBanner message={uploadMsg.text} />
                  ) : (
                    <ErrorBanner message={uploadMsg.text} />
                  ))}

                {dsQuery.data?.uploaded_datasets && dsQuery.data.uploaded_datasets.length > 0 && (
                  <div className="pt-2 space-y-1.5 text-xs">
                    <h3 className="text-xs font-semibold uppercase tracking-wider text-muted">
                      Upload History
                    </h3>
                    {dsQuery.data.uploaded_datasets.map((u) => (
                      <div
                        key={u.doc_id}
                        className="flex flex-wrap items-center justify-between rounded-lg border border-borderline bg-elevated/50 px-3 py-2"
                      >
                        <span className="font-mono text-ink">{u.filename}</span>
                        <span className="text-muted">
                          {u.record_count?.toLocaleString()} rows • {u.version} •{" "}
                          <strong
                            className={
                              u.validation_status === "valid"
                                ? "text-emerald-500"
                                : "text-rose-500"
                            }
                          >
                            {u.validation_status}
                          </strong>
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </>
          )}
        </>
      ) : (
        <div className="space-y-4">
          <div className="fg-card p-3 flex items-center gap-3">
            <input
              type="text"
              value={auditFilter}
              onChange={(e) => setAuditFilter(e.target.value)}
              placeholder="Filter by action (e.g. INVESTIGATION, AUTH, PREDICT)…"
              className="fg-input flex-1 py-1.5 text-xs"
            />
          </div>
          <div className="fg-card overflow-hidden">
            {auditQuery.isLoading ? (
              <div className="p-5"><LoadingCard lines={6} /></div>
            ) : auditQuery.isError ? (
              <div className="p-5"><ErrorBanner message={(auditQuery.error as Error).message} /></div>
            ) : !auditQuery.data?.length ? (
              <div className="p-6">
                <EmptyState
                  title="No audit logs found"
                  description="System actions will appear here as users interact with the platform."
                />
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-borderline bg-elevated/70 text-[10.5px] uppercase tracking-wider text-muted">
                    <tr>
                      <th className="px-4 py-3">Timestamp</th>
                      <th className="px-4 py-3">Actor</th>
                      <th className="px-4 py-3">Action</th>
                      <th className="px-4 py-3">Resource</th>
                      <th className="px-4 py-3">Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-borderline/60">
                    {auditQuery.data.map((a) => (
                      <tr key={a.id}>
                        <td className="px-4 py-3 text-muted tabular">{formatDateTime(a.created_at)}</td>
                        <td className="px-4 py-3 font-mono text-ink">{a.actor_email}</td>
                        <td className="px-4 py-3 font-mono text-accent">{a.action}</td>
                        <td className="px-4 py-3 font-mono text-muted">
                          {a.resource_type}:{a.resource_id || "—"}
                        </td>
                        <td className="px-4 py-3 capitalize text-emerald-500">{a.status}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
