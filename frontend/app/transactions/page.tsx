"use client";

import React, { Suspense, useState } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { useQuery } from "@tanstack/react-query";
import {
  ArrowUpDown,
  ChevronLeft,
  ChevronRight,
  Download,
  RotateCcw,
  Search,
  Sparkles,
} from "lucide-react";
import { apiFetch, formatCurrency, formatDateTime, formatPct } from "@/lib/api";
import {
  EmptyState,
  ErrorBanner,
  LoadingCard,
  PageHeader,
  RiskBadge,
  StatusBadge,
} from "@/components/ui-primitives";
import { LiveScorerModal } from "@/components/live-scorer-modal";

interface TxItem {
  transaction_id: string;
  timestamp: string;
  origin_account_id: string;
  merchant_id: string | null;
  dest_account_id: string | null;
  dest_id: string;
  amount: number;
  tx_type: string;
  location: string | null;
  fraud_probability: number | null;
  risk_level: string;
  investigation_status: string;
}

interface TxPageResponse {
  items: TxItem[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
}

function TransactionExplorerInner() {
  const sp = useSearchParams();
  const [search, setSearch] = useState(sp.get("search") || "");
  const [riskLevel, setRiskLevel] = useState(sp.get("risk_level") || "ALL");
  const [txType, setTxType] = useState("ALL");
  const [statusFilter, setStatusFilter] = useState("ALL");
  const [startDate, setStartDate] = useState("");
  const [endDate, setEndDate] = useState("");
  const [sortBy, setSortBy] = useState("timestamp");
  const [sortDir, setSortDir] = useState<"asc" | "desc">("desc");
  const [page, setPage] = useState(1);
  const [scorerOpen, setScorerOpen] = useState(false);

  const hasFilters =
    search !== "" ||
    riskLevel !== "ALL" ||
    txType !== "ALL" ||
    statusFilter !== "ALL" ||
    startDate !== "" ||
    endDate !== "";

  const resetFilters = () => {
    setSearch("");
    setRiskLevel("ALL");
    setTxType("ALL");
    setStatusFilter("ALL");
    setStartDate("");
    setEndDate("");
    setPage(1);
  };

  const queryParams = new URLSearchParams({
    page: String(page),
    page_size: "20",
    sort_by: sortBy,
    sort_dir: sortDir,
  });
  if (search.trim()) queryParams.set("search", search.trim());
  if (riskLevel !== "ALL") queryParams.set("risk_level", riskLevel);
  if (txType !== "ALL") queryParams.set("tx_type", txType);
  if (statusFilter !== "ALL") queryParams.set("status", statusFilter);
  if (startDate) queryParams.set("start_date", `${startDate}T00:00:00Z`);
  if (endDate) queryParams.set("end_date", `${endDate}T23:59:59Z`);

  const { data, isLoading, error } = useQuery<TxPageResponse>({
    queryKey: [
      "transactions",
      search,
      riskLevel,
      txType,
      statusFilter,
      startDate,
      endDate,
      sortBy,
      sortDir,
      page,
    ],
    queryFn: () =>
      apiFetch<TxPageResponse>(`/api/transactions?${queryParams.toString()}`),
  });

  const toggleSort = (field: string) => {
    if (sortBy === field) setSortDir((d) => (d === "desc" ? "asc" : "desc"));
    else {
      setSortBy(field);
      setSortDir("desc");
    }
    setPage(1);
  };

  const safeCsvCell = (val: unknown): string => {
    let s = String(val ?? "");
    if (/^[=+\-@\t\r]/.test(s)) s = `'${s}`;
    return `"${s.replace(/"/g, '""')}"`;
  };

  const exportCsv = () => {
    if (!data?.items?.length) return;
    const cols = [
      "transaction_id",
      "timestamp",
      "origin_account_id",
      "dest_id",
      "amount",
      "tx_type",
      "location",
      "fraud_probability",
      "risk_level",
      "investigation_status",
    ];
    const lines = [
      cols.join(","),
      ...data.items.map((r) =>
        [
          safeCsvCell(r.transaction_id),
          safeCsvCell(r.timestamp),
          safeCsvCell(r.origin_account_id),
          safeCsvCell(r.dest_id),
          r.amount,
          safeCsvCell(r.tx_type),
          safeCsvCell(r.location || ""),
          r.fraud_probability ?? "",
          safeCsvCell(r.risk_level),
          safeCsvCell(r.investigation_status),
        ].join(",")
      ),
    ];
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `finguard_transactions_p${page}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-5">
      <PageHeader
        eyebrow="Explorer & Ad-Hoc Inference"
        title="Transaction Intelligence"
        subtitle="Search, sort, filter, export, and inspect scored transactions or score a custom transaction payload in real time."
        actions={
          <>
            <button
              onClick={exportCsv}
              disabled={!data?.items?.length}
              className="fg-btn-secondary py-1.5 text-xs"
            >
              <Download className="h-3.5 w-3.5" /> Export Page CSV
            </button>
            <button
              onClick={() => setScorerOpen(true)}
              className="fg-btn-primary py-1.5 text-xs"
            >
              <Sparkles className="h-3.5 w-3.5" /> Score Live Payload
            </button>
          </>
        }
      />

      <LiveScorerModal open={scorerOpen} onClose={() => setScorerOpen(false)} />

      {/* Filter Bar */}
      <div className="fg-card p-4 grid grid-cols-1 gap-3 md:grid-cols-7">
        <div className="relative md:col-span-2">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted" />
          <input
            type="text"
            value={search}
            onChange={(e) => {
              setSearch(e.target.value);
              setPage(1);
            }}
            placeholder="Search TXN ID, account, merchant, location…"
            className="fg-input w-full pl-9"
          />
        </div>
        <select
          value={riskLevel}
          onChange={(e) => {
            setRiskLevel(e.target.value);
            setPage(1);
          }}
          className="fg-input"
        >
          <option value="ALL">All Risk Levels</option>
          <option value="HIGH">High Risk</option>
          <option value="MEDIUM">Medium Risk</option>
          <option value="LOW">Low Risk</option>
        </select>
        <select
          value={txType}
          onChange={(e) => {
            setTxType(e.target.value);
            setPage(1);
          }}
          className="fg-input"
        >
          <option value="ALL">All Types</option>
          <option value="TRANSFER">TRANSFER</option>
          <option value="CASH_OUT">CASH_OUT</option>
          <option value="PAYMENT">PAYMENT</option>
          <option value="CASH_IN">CASH_IN</option>
          <option value="DEBIT">DEBIT</option>
        </select>
        <select
          value={statusFilter}
          onChange={(e) => {
            setStatusFilter(e.target.value);
            setPage(1);
          }}
          className="fg-input"
        >
          <option value="ALL">All Statuses</option>
          <option value="NONE">Unreviewed</option>
          <option value="Pending">Pending</option>
          <option value="Under Review">Under Review</option>
          <option value="Escalated">Escalated</option>
          <option value="Resolved">Resolved</option>
          <option value="False Positive">False Positive</option>
        </select>
        <input
          type="date"
          value={startDate}
          onChange={(e) => {
            setStartDate(e.target.value);
            setPage(1);
          }}
          className="fg-input w-full px-2 text-xs"
          aria-label="Start date"
          title="Start date"
        />
        <div className="flex items-center gap-1.5">
          <input
            type="date"
            value={endDate}
            onChange={(e) => {
              setEndDate(e.target.value);
              setPage(1);
            }}
            className="fg-input w-full px-2 text-xs"
            aria-label="End date"
            title="End date"
          />
          {hasFilters && (
            <button
              onClick={resetFilters}
              className="fg-btn-secondary shrink-0 px-2.5 py-2 text-xs"
              title="Reset filters"
              aria-label="Reset filters"
            >
              <RotateCcw className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
      </div>

      {error && <ErrorBanner message={(error as Error).message} />}

      {isLoading || !data ? (
        <LoadingCard lines={8} />
      ) : data.items.length === 0 ? (
        <EmptyState
          title="No transactions match your search"
          description="Try broadening your search text or resetting the active filters."
          action={
            hasFilters ? (
              <button onClick={resetFilters} className="fg-btn-secondary text-xs">
                Reset filters
              </button>
            ) : undefined
          }
        />
      ) : (
        <div className="fg-card overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-borderline bg-elevated/75 text-[11px] uppercase tracking-wider text-muted">
                <tr>
                  <th className="px-4 py-3">
                    <button
                      onClick={() => toggleSort("transaction_id")}
                      className="inline-flex items-center gap-1 hover:text-ink"
                    >
                      ID <ArrowUpDown className="h-3 w-3" />
                    </button>
                  </th>
                  <th className="px-4 py-3">
                    <button
                      onClick={() => toggleSort("timestamp")}
                      className="inline-flex items-center gap-1 hover:text-ink"
                    >
                      Timestamp <ArrowUpDown className="h-3 w-3" />
                    </button>
                  </th>
                  <th className="px-4 py-3">Account ID</th>
                  <th className="px-4 py-3">Counterparty</th>
                  <th className="px-4 py-3 text-right">
                    <button
                      onClick={() => toggleSort("amount")}
                      className="inline-flex items-center gap-1 hover:text-ink"
                    >
                      Amount <ArrowUpDown className="h-3 w-3" />
                    </button>
                  </th>
                  <th className="px-4 py-3">Type</th>
                  <th className="px-4 py-3">Location</th>
                  <th className="px-4 py-3 text-right">
                    <button
                      onClick={() => toggleSort("fraud_probability")}
                      className="inline-flex items-center gap-1 hover:text-ink"
                    >
                      ML Prob <ArrowUpDown className="h-3 w-3" />
                    </button>
                  </th>
                  <th className="px-4 py-3">Risk</th>
                  <th className="px-4 py-3">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-borderline/60">
                {data.items.map((tx) => (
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
                    <td className="px-4 py-3 font-mono text-[11.5px]">
                      {tx.origin_account_id}
                    </td>
                    <td className="px-4 py-3 font-mono text-[11.5px] text-muted">
                      {tx.merchant_id || tx.dest_account_id || "—"}
                    </td>
                    <td className="px-4 py-3 text-right font-mono font-medium tabular">
                      {formatCurrency(tx.amount)}
                    </td>
                    <td className="px-4 py-3 text-muted">{tx.tx_type}</td>
                    <td className="px-4 py-3 text-muted">{tx.location || "—"}</td>
                    <td className="px-4 py-3 text-right font-mono tabular">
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

          <div className="flex items-center justify-between border-t border-borderline px-4 py-3 text-xs text-muted">
            <span>
              Showing {data.items.length} of{" "}
              <strong className="text-ink">{data.total.toLocaleString()}</strong>{" "}
              transactions (page {data.page} / {data.total_pages})
            </span>
            <div className="flex items-center gap-2">
              <button
                disabled={page <= 1}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
                className="fg-btn-secondary py-1 px-2.5 text-xs"
              >
                <ChevronLeft className="h-3.5 w-3.5" /> Prev
              </button>
              <button
                disabled={page >= data.total_pages}
                onClick={() => setPage((p) => Math.min(data.total_pages, p + 1))}
                className="fg-btn-secondary py-1 px-2.5 text-xs"
              >
                Next <ChevronRight className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default function TransactionsPage() {
  return (
    <Suspense fallback={<LoadingCard lines={8} />}>
      <TransactionExplorerInner />
    </Suspense>
  );
}
