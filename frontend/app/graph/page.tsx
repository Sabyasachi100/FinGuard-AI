"use client";

import React, { Suspense, useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { useQuery } from "@tanstack/react-query";
import { AlertTriangle, RefreshCw, RotateCcw, ZoomIn, ZoomOut } from "lucide-react";
import { apiFetch } from "@/lib/api";
import { ErrorBanner, LoadingCard, PageHeader, RiskBadge } from "@/components/ui-primitives";

interface GraphOverview {
  node_count: number;
  edge_count: number;
  node_type_counts: Record<string, number>;
  community_count: number;
  shared_device_count: number;
  shared_ip_count: number;
  suspicious_clusters: {
    community_id: number;
    member_count: number;
    mean_max_risk: number;
    high_risk_members: number;
  }[];
  sample_high_risk_transactions: {
    transaction_id: string;
    amount: number;
    risk_prob: number;
    risk_level: string;
  }[];
  synthetic_enrichment_note: string;
}

interface GraphNode {
  id: string;
  label: string;
  type: string;
  max_risk: number;
  risk_level: string;
  degree: number;
  centrality: number;
  community_id: number | null;
  is_center: boolean;
  is_synthetic_enrichment: boolean;
}

interface GraphEdge {
  source: string;
  target: string;
  rel_type: string;
  is_synthetic_enrichment: boolean;
}

interface GraphPayload {
  found: boolean;
  transaction_id: string;
  graph_risk_score: number;
  nodes: GraphNode[];
  edges: GraphEdge[];
  findings: string[];
  pass_through_paths?: { path: string[]; followup_tx_id: string; followup_amount: number }[];
  caveat: string;
}

const NODE_COLORS: Record<string, string> = {
  transaction: "#3B82F6",
  account: "#10B981",
  merchant: "#8B5CF6",
  device: "#F59E0B",
  ip: "#06B6D4",
};

function computeRadialLayout(nodes: GraphNode[], width: number, height: number) {
  const cx = width / 2;
  const cy = height / 2;
  const positions: Record<string, { x: number; y: number }> = {};

  const center = nodes.find((n) => n.is_center);
  if (center) positions[center.id] = { x: cx, y: cy };

  const others = nodes.filter((n) => !n.is_center);
  const ring1 = others.filter((n) => n.type === "account" || n.type === "merchant").slice(0, 14);
  const ring2 = others.filter((n) => !ring1.includes(n));

  ring1.forEach((n, i) => {
    const angle = (2 * Math.PI * i) / Math.max(1, ring1.length) - Math.PI / 2;
    positions[n.id] = { x: cx + Math.cos(angle) * 145, y: cy + Math.sin(angle) * 118 };
  });
  ring2.forEach((n, i) => {
    const angle = (2 * Math.PI * i) / Math.max(1, ring2.length);
    const rx = n.type === "device" || n.type === "ip" ? 300 : 255;
    const ry = n.type === "device" || n.type === "ip" ? 215 : 185;
    positions[n.id] = { x: cx + Math.cos(angle) * rx, y: cy + Math.sin(angle) * ry };
  });
  return positions;
}

function GraphInner() {
  const sp = useSearchParams();
  const [txId, setTxId] = useState(sp.get("tx") || "");
  const [inputTx, setInputTx] = useState(sp.get("tx") || "");
  const [hops, setHops] = useState(2);
  const [zoom, setZoom] = useState(1);
  const [showSynthetic, setShowSynthetic] = useState(true);
  const [hiddenTypes, setHiddenTypes] = useState<Record<string, boolean>>({});
  const [selectedNode, setSelectedNode] = useState<GraphNode | null>(null);

  const overviewQuery = useQuery<GraphOverview>({
    queryKey: ["graph-overview"],
    queryFn: () => apiFetch<GraphOverview>("/api/graph/overview"),
  });

  useEffect(() => {
    if (!txId && overviewQuery.data?.sample_high_risk_transactions?.length) {
      const first = overviewQuery.data.sample_high_risk_transactions[0].transaction_id;
      setTxId(first);
      setInputTx(first);
    }
  }, [overviewQuery.data, txId]);

  const graphQuery = useQuery<GraphPayload>({
    queryKey: ["graph-tx", txId, hops],
    queryFn: () => apiFetch<GraphPayload>(`/api/graph/${txId}?hops=${hops}&max_nodes=55`),
    enabled: Boolean(txId),
  });

  const visibleNodes = useMemo(() => {
    const list = graphQuery.data?.nodes || [];
    return list.filter(
      (n) => (showSynthetic || !n.is_synthetic_enrichment) && !hiddenTypes[n.type]
    );
  }, [graphQuery.data, showSynthetic, hiddenTypes]);

  const visibleIds = useMemo(() => new Set(visibleNodes.map((n) => n.id)), [visibleNodes]);

  const visibleEdges = useMemo(() => {
    return (graphQuery.data?.edges || []).filter(
      (e) =>
        visibleIds.has(e.source) &&
        visibleIds.has(e.target) &&
        (showSynthetic || !e.is_synthetic_enrichment)
    );
  }, [graphQuery.data, visibleIds, showSynthetic]);

  const W = 760;
  const H = 500;
  const positions = useMemo(() => computeRadialLayout(visibleNodes, W, H), [visibleNodes]);

  const toggleType = (t: string) =>
    setHiddenTypes((prev) => ({ ...prev, [t]: !prev[t] }));

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="NetworkX Graph Intelligence"
        title="Transaction Network Graph"
        subtitle="Explore multi-hop entity relationships, suspicious communities, pass-through chains, and clearly labeled synthetic device/IP demo fields."
        actions={
          <form
            onSubmit={(e) => {
              e.preventDefault();
              if (inputTx.trim()) {
                setTxId(inputTx.trim().toUpperCase());
                setSelectedNode(null);
              }
            }}
            className="flex flex-wrap items-center gap-2"
          >
            <input
              type="text"
              value={inputTx}
              onChange={(e) => setInputTx(e.target.value)}
              placeholder="TXN-..."
              className="fg-input w-36 py-1.5 font-mono text-xs"
            />
            <select
              value={hops}
              onChange={(e) => setHops(Number(e.target.value))}
              className="fg-input py-1.5 text-xs"
            >
              <option value={1}>1 hop</option>
              <option value={2}>2 hops</option>
              <option value={3}>3 hops</option>
            </select>
            <button type="submit" className="fg-btn-primary py-1.5 text-xs">
              <RefreshCw className="h-3.5 w-3.5" /> Explore
            </button>
          </form>
        }
      />

      {overviewQuery.data && (
        <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
          <div className="fg-card p-3.5">
            <p className="text-[11px] text-muted">Total Nodes</p>
            <p className="mt-1 font-mono text-xl font-semibold tabular">{overviewQuery.data.node_count.toLocaleString()}</p>
          </div>
          <div className="fg-card p-3.5">
            <p className="text-[11px] text-muted">Total Edges</p>
            <p className="mt-1 font-mono text-xl font-semibold tabular">{overviewQuery.data.edge_count.toLocaleString()}</p>
          </div>
          <div className="fg-card p-3.5">
            <p className="text-[11px] text-muted">Communities</p>
            <p className="mt-1 font-mono text-xl font-semibold tabular">{overviewQuery.data.community_count}</p>
          </div>
          <div className="fg-card p-3.5">
            <p className="text-[11px] text-muted">Shared Devices (Demo)</p>
            <p className="mt-1 font-mono text-xl font-semibold tabular text-amber-500">{overviewQuery.data.shared_device_count}</p>
          </div>
          <div className="fg-card p-3.5">
            <p className="text-[11px] text-muted">Shared IPs (Demo)</p>
            <p className="mt-1 font-mono text-xl font-semibold tabular text-cyan-400">{overviewQuery.data.shared_ip_count}</p>
          </div>
        </div>
      )}

      <div className="rounded-lg border border-amber-500/25 bg-amber-500/10 px-4 py-2.5 text-xs text-amber-600 dark:text-amber-300 flex items-center gap-2">
        <AlertTriangle className="h-4 w-4 shrink-0" />
        <span>
          Shared device/IP nodes are simulated demonstration fields (absent from raw PaySim) and are never standalone proof of fraud.
        </span>
      </div>

      {graphQuery.isError && <ErrorBanner message={(graphQuery.error as Error).message} />}

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <div className="fg-card xl:col-span-8 p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex flex-wrap items-center gap-1.5">
              {Object.entries(NODE_COLORS).map(([t, col]) => {
                const off = Boolean(hiddenTypes[t]);
                return (
                  <button
                    key={t}
                    onClick={() => toggleType(t)}
                    className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 capitalize transition ${
                      off
                        ? "border-borderline bg-elevated/40 text-muted/50 line-through"
                        : "border-borderline bg-elevated text-ink"
                    }`}
                  >
                    <span className="h-2 w-2 rounded-full" style={{ backgroundColor: col }} />
                    {t}
                  </button>
                );
              })}
            </div>
            <div className="flex items-center gap-1.5">
              <label className="mr-2 inline-flex items-center gap-1.5 cursor-pointer text-muted">
                <input
                  type="checkbox"
                  checked={showSynthetic}
                  onChange={(e) => setShowSynthetic(e.target.checked)}
                  className="accent-blue-500"
                />
                Synthetic demo
              </label>
              <button
                onClick={() => setZoom((z) => Math.max(0.6, +(z - 0.15).toFixed(2)))}
                className="fg-btn-secondary p-1.5"
                title="Zoom out"
              >
                <ZoomOut className="h-3.5 w-3.5" />
              </button>
              <button
                onClick={() => setZoom((z) => Math.min(2.0, +(z + 0.15).toFixed(2)))}
                className="fg-btn-secondary p-1.5"
                title="Zoom in"
              >
                <ZoomIn className="h-3.5 w-3.5" />
              </button>
              <button
                onClick={() => setZoom(1)}
                className="fg-btn-secondary p-1.5"
                title="Reset zoom"
              >
                <RotateCcw className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>

          {graphQuery.isLoading ? (
            <LoadingCard lines={9} />
          ) : (
            <div className="rounded-lg border border-borderline bg-canvas/85 overflow-hidden">
              <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-[460px]">
                <g transform={`translate(${W / 2}, ${H / 2}) scale(${zoom}) translate(${-W / 2}, ${-H / 2})`}>
                  {visibleEdges.map((edge, idx) => {
                    const s = positions[edge.source];
                    const t = positions[edge.target];
                    if (!s || !t) return null;
                    const hi =
                      selectedNode &&
                      (edge.source === selectedNode.id || edge.target === selectedNode.id);
                    return (
                      <g key={idx}>
                        <line
                          x1={s.x}
                          y1={s.y}
                          x2={t.x}
                          y2={t.y}
                          stroke={
                            hi
                              ? "#60A5FA"
                              : edge.is_synthetic_enrichment
                              ? "rgba(245,158,11,0.35)"
                              : "rgba(148,163,184,0.30)"
                          }
                          strokeDasharray={edge.is_synthetic_enrichment ? "4 3" : undefined}
                          strokeWidth={hi ? 2.2 : 1.1}
                        />
                        {hi && (
                          <text
                            x={(s.x + t.x) / 2}
                            y={(s.y + t.y) / 2 - 4}
                            textAnchor="middle"
                            fontSize={8}
                            fill="#93C5FD"
                            className="font-mono select-none"
                          >
                            {edge.rel_type}
                          </text>
                        )}
                      </g>
                    );
                  })}

                  {visibleNodes.map((node) => {
                    const pos = positions[node.id];
                    if (!pos) return null;
                    const isSel = selectedNode?.id === node.id;
                    const radius = node.is_center ? 16 : node.type === "account" || node.type === "merchant" ? 11 : 8;
                    const fill =
                      node.max_risk >= 0.7 && !node.is_center
                        ? "#F43F5E"
                        : NODE_COLORS[node.type] || "#64748B";
                    return (
                      <g
                        key={node.id}
                        onClick={() => setSelectedNode(node)}
                        className="cursor-pointer"
                      >
                        <circle
                          cx={pos.x}
                          cy={pos.y}
                          r={radius + (isSel ? 4 : 0)}
                          fill={fill}
                          opacity={0.92}
                          stroke={isSel || node.is_center ? "#F8FAFC" : "rgba(15,23,42,0.75)"}
                          strokeWidth={node.is_center || isSel ? 2.4 : 1.2}
                        />
                        {(node.is_center || isSel || node.degree >= 4) && (
                          <text
                            x={pos.x}
                            y={pos.y + radius + 12}
                            textAnchor="middle"
                            fontSize={9.5}
                            fill="#CBD5E1"
                            className="font-mono select-none"
                          >
                            {node.label}
                          </text>
                        )}
                      </g>
                    );
                  })}
                </g>
              </svg>
            </div>
          )}
        </div>

        <div className="xl:col-span-4 space-y-4">
          <div className="fg-card p-4 space-y-2.5">
            <h2 className="text-sm font-semibold text-ink">Entity Inspector</h2>
            {selectedNode ? (
              <dl className="space-y-2 text-xs">
                <div className="flex justify-between">
                  <dt className="text-muted">Label</dt>
                  <dd className="font-mono text-ink">{selectedNode.label}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-muted">Type</dt>
                  <dd className="capitalize text-ink">{selectedNode.type}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-muted">Risk Tier</dt>
                  <dd><RiskBadge level={selectedNode.risk_level} /></dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-muted">Degree / Centrality</dt>
                  <dd className="font-mono tabular text-ink">
                    {selectedNode.degree} / {selectedNode.centrality.toFixed(4)}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-muted">Community</dt>
                  <dd className="font-mono text-ink">
                    {selectedNode.community_id != null ? `#${selectedNode.community_id}` : "—"}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-muted">Synthetic Demo?</dt>
                  <dd className="text-ink">{selectedNode.is_synthetic_enrichment ? "Yes" : "No"}</dd>
                </div>
                {selectedNode.type === "transaction" && (
                  <Link
                    href={`/transactions/${selectedNode.id}`}
                    className="mt-2 block text-center fg-btn-secondary py-1.5 text-xs"
                  >
                    Open Transaction Detail →
                  </Link>
                )}
              </dl>
            ) : (
              <p className="text-xs text-muted">
                Click any node in the graph to highlight incident relationships and inspect centrality metrics.
              </p>
            )}
          </div>

          <div className="fg-card p-4 space-y-2">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-ink">Graph Findings</h2>
              {graphQuery.data && (
                <span className="font-mono text-xs text-accent">
                  Score {graphQuery.data.graph_risk_score.toFixed(2)}
                </span>
              )}
            </div>
            <ul className="space-y-1.5 text-xs text-ink">
              {(graphQuery.data?.findings || []).map((f, i) => (
                <li key={i} className="rounded bg-elevated/70 p-2 leading-relaxed">
                  {f}
                </li>
              ))}
            </ul>
          </div>

          {overviewQuery.data?.suspicious_clusters?.length ? (
            <div className="fg-card p-4 space-y-2">
              <h2 className="text-sm font-semibold text-ink">Active High-Risk Clusters</h2>
              <div className="space-y-1.5 text-xs max-h-36 overflow-y-auto">
                {overviewQuery.data.suspicious_clusters.slice(0, 5).map((cl) => (
                  <div
                    key={cl.community_id}
                    className="flex items-center justify-between rounded bg-elevated/60 px-2.5 py-1.5"
                  >
                    <span className="font-mono text-ink">Cluster #{cl.community_id}</span>
                    <span className="text-muted">
                      {cl.member_count} members •{" "}
                      <strong className="text-rose-500">{cl.high_risk_members} high-risk</strong>
                    </span>
                  </div>
                ))}
              </div>
            </div>
          ) : null}

          <div className="fg-card p-4 space-y-2">
            <h2 className="text-sm font-semibold text-ink">Quick Explore High-Risk Nodes</h2>
            <div className="flex flex-wrap gap-1.5">
              {overviewQuery.data?.sample_high_risk_transactions.map((t) => (
                <button
                  key={t.transaction_id}
                  onClick={() => {
                    setTxId(t.transaction_id);
                    setInputTx(t.transaction_id);
                    setSelectedNode(null);
                  }}
                  className={`rounded border px-2 py-1 font-mono text-[11px] transition ${
                    txId === t.transaction_id
                      ? "border-accent bg-accent/15 text-accent"
                      : "border-borderline bg-elevated text-muted hover:text-ink"
                  }`}
                >
                  {t.transaction_id}
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

export default function GraphPage() {
  return (
    <Suspense fallback={<LoadingCard lines={8} />}>
      <GraphInner />
    </Suspense>
  );
}
