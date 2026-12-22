"""Graph-based financial relationship analysis engine using NetworkX.

Builds a heterogeneous relationship graph from actual database transactions:
  Observed PaySim-schema entities: Customer/Account, Merchant, Transaction
  Simulated demo enrichment (clearly tagged): Device, IP Address

Important: Graph proximity (including shared devices/IPs) is NEVER treated as
proof of fraud on its own.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any

import networkx as nx
from sqlalchemy.orm import Session

from app.models.entities import Transaction

logger = logging.getLogger("finguard.graph")


class TransactionGraphEngine:
    """In-memory NetworkX heterogeneous graph built directly from persisted transactions."""

    def __init__(self) -> None:
        self.graph: nx.Graph = nx.Graph()
        self.directed_flow: nx.DiGraph = nx.DiGraph()
        self.tx_map: dict[str, dict[str, Any]] = {}
        self.communities: dict[str, int] = {}
        self.community_stats: dict[int, dict[str, Any]] = {}
        self.shared_device_map: dict[str, list[str]] = defaultdict(list)
        self.shared_ip_map: dict[str, list[str]] = defaultdict(list)
        self.degree_centrality: dict[str, float] = {}
        self.is_built: bool = False
        self.edge_count: int = 0
        self.node_count: int = 0

    def build_from_db(self, db: Session, max_transactions: int = 6000) -> dict[str, Any]:
        """Build relationship graph from latest persisted transactions."""
        rows = (
            db.query(Transaction)
            .order_by(Transaction.step.desc())
            .limit(max_transactions)
            .all()
        )
        return self.build_from_records(rows)

    def build_from_records(self, rows: list[Transaction]) -> dict[str, Any]:
        g = nx.Graph()
        dg = nx.DiGraph()
        tx_map: dict[str, dict[str, Any]] = {}
        dev_to_accts: dict[str, set[str]] = defaultdict(set)
        ip_to_accts: dict[str, set[str]] = defaultdict(set)

        for tx in rows:
            tid = tx.transaction_id
            orig = tx.origin_account_id
            dest = tx.merchant_id or tx.dest_account_id
            dest_type = "merchant" if tx.merchant_id else "account"
            risk_prob = float(tx.latest_fraud_prob) if tx.latest_fraud_prob is not None else 0.0
            risk_lvl = tx.latest_risk_level or "LOW"

            tx_map[tid] = {
                "transaction_id": tid,
                "orig": orig,
                "dest": dest,
                "dest_type": dest_type,
                "amount": float(tx.amount),
                "tx_type": tx.tx_type,
                "step": int(tx.step),
                "timestamp": tx.timestamp.isoformat() if tx.timestamp else None,
                "risk_prob": risk_prob,
                "risk_level": risk_lvl,
                "device_id": tx.device_id,
                "ip_address": tx.ip_address,
                "is_synthetic_enrichment": bool(tx.is_synthetic_enrichment),
                "is_fraud_label": tx.is_fraud_label,
            }

            # Nodes: Account / Merchant / Transaction
            if orig not in g:
                g.add_node(orig, node_type="account", label=orig, is_synthetic_enrichment=False, max_risk=risk_prob, tx_count=0)
            g.nodes[orig]["tx_count"] = g.nodes[orig].get("tx_count", 0) + 1
            g.nodes[orig]["max_risk"] = max(float(g.nodes[orig].get("max_risk", 0.0)), risk_prob)

            g.add_node(
                tid,
                node_type="transaction",
                label=tid,
                amount=float(tx.amount),
                tx_type=tx.tx_type,
                risk_level=risk_lvl,
                max_risk=risk_prob,
                is_synthetic_enrichment=False,
            )

            g.add_edge(orig, tid, rel_type="INITIATES", is_synthetic_enrichment=False, step=int(tx.step))

            if dest:
                if dest not in g:
                    g.add_node(dest, node_type=dest_type, label=dest, is_synthetic_enrichment=False, max_risk=risk_prob, tx_count=0)
                g.nodes[dest]["tx_count"] = g.nodes[dest].get("tx_count", 0) + 1
                g.nodes[dest]["max_risk"] = max(float(g.nodes[dest].get("max_risk", 0.0)), risk_prob)

                edge_rel = "PAYS" if dest_type == "merchant" else "TRANSFERS_TO"
                g.add_edge(tid, dest, rel_type=edge_rel, is_synthetic_enrichment=False, step=int(tx.step))
                dg.add_edge(orig, dest, tx_id=tid, amount=float(tx.amount), step=int(tx.step), risk_prob=risk_prob)

            # Clearly tagged synthetic enrichment entities (Device / IP)
            if tx.device_id:
                d_node = f"DEV::{tx.device_id}"
                if d_node not in g:
                    g.add_node(d_node, node_type="device", label=tx.device_id, is_synthetic_enrichment=True, max_risk=risk_prob)
                else:
                    g.nodes[d_node]["max_risk"] = max(float(g.nodes[d_node].get("max_risk", 0.0)), risk_prob)
                g.add_edge(orig, d_node, rel_type="USES_DEVICE", is_synthetic_enrichment=True)
                dev_to_accts[tx.device_id].add(orig)

            if tx.ip_address:
                i_node = f"IP::{tx.ip_address}"
                if i_node not in g:
                    g.add_node(i_node, node_type="ip", label=tx.ip_address, is_synthetic_enrichment=True, max_risk=risk_prob)
                else:
                    g.nodes[i_node]["max_risk"] = max(float(g.nodes[i_node].get("max_risk", 0.0)), risk_prob)
                g.add_edge(orig, i_node, rel_type="USES_IP", is_synthetic_enrichment=True)
                ip_to_accts[tx.ip_address].add(orig)

        self.graph = g
        self.directed_flow = dg
        self.tx_map = tx_map
        self.shared_device_map = {k: sorted(v) for k, v in dev_to_accts.items() if len(v) > 1}
        self.shared_ip_map = {k: sorted(v) for k, v in ip_to_accts.items() if len(v) > 1}

        # Degree centrality on full undirected graph
        if g.number_of_nodes() > 0:
            self.degree_centrality = nx.degree_centrality(g)
        else:
            self.degree_centrality = {}

        # Community detection on account-to-account directed flow (undirected projection)
        self.communities = {}
        self.community_stats = {}
        flow_undir = dg.to_undirected()
        if flow_undir.number_of_edges() > 0:
            try:
                comms = list(nx.community.greedy_modularity_communities(flow_undir))
            except Exception:
                comms = list(nx.connected_components(flow_undir))
            for cid, nodes in enumerate(comms):
                risks = []
                for n in nodes:
                    self.communities[n] = cid
                    risks.append(float(g.nodes[n].get("max_risk", 0.0)) if n in g else 0.0)
                high_count = sum(1 for r in risks if r >= 0.70)
                self.community_stats[cid] = {
                    "community_id": cid,
                    "member_count": len(nodes),
                    "mean_max_risk": round(sum(risks) / max(1, len(risks)), 4),
                    "high_risk_members": high_count,
                }

        self.node_count = g.number_of_nodes()
        self.edge_count = g.number_of_edges()
        self.is_built = True
        logger.info("Transaction graph built: %d nodes, %d edges, %d communities.", self.node_count, self.edge_count, len(self.community_stats))
        return self.get_overview()

    def get_overview(self) -> dict[str, Any]:
        if not self.is_built:
            return {"built": False, "node_count": 0, "edge_count": 0, "suspicious_clusters": []}

        type_counts: dict[str, int] = defaultdict(int)
        for _, data in self.graph.nodes(data=True):
            type_counts[data.get("node_type", "other")] += 1

        suspicious_clusters = sorted(
            [c for c in self.community_stats.values() if c["member_count"] >= 2 and c["high_risk_members"] > 0],
            key=lambda c: (c["high_risk_members"], c["mean_max_risk"]),
            reverse=True,
        )[:12]

        # Sample high-risk transaction IDs for quick exploration in UI
        top_txs = sorted(
            self.tx_map.values(),
            key=lambda t: t["risk_prob"],
            reverse=True,
        )[:10]

        return {
            "built": True,
            "node_count": self.node_count,
            "edge_count": self.edge_count,
            "node_type_counts": dict(type_counts),
            "community_count": len(self.community_stats),
            "shared_device_count": len(self.shared_device_map),
            "shared_ip_count": len(self.shared_ip_map),
            "suspicious_clusters": suspicious_clusters,
            "sample_high_risk_transactions": [
                {
                    "transaction_id": t["transaction_id"],
                    "amount": t["amount"],
                    "risk_prob": round(t["risk_prob"], 4),
                    "risk_level": t["risk_level"],
                }
                for t in top_txs
            ],
            "synthetic_enrichment_note": (
                "Device and IP nodes/edges are clearly tagged synthetic demonstration "
                "fields (absent in raw PaySim). Shared identifiers alone do NOT prove fraud."
            ),
        }

    def analyze_transaction_neighborhood(
        self,
        transaction_id: str,
        max_hops: int = 2,
        max_nodes: int = 65,
    ) -> dict[str, Any]:
        """Extract ego-subgraph around a transaction and produce structured graph findings."""
        if not self.is_built or transaction_id not in self.graph:
            return {
                "found": False,
                "transaction_id": transaction_id,
                "nodes": [],
                "edges": [],
                "graph_risk_score": 0.0,
                "findings": ["Transaction node not found in current relationship graph snapshot."],
                "metrics": {},
                "shared_entities": {"devices": [], "ips": []},
                "caveat": "Graph proximity is never standalone proof of fraud.",
            }

        hops = max(1, min(3, max_hops))
        tx_info = self.tx_map[transaction_id]
        orig = tx_info["orig"]
        dest = tx_info["dest"]

        # Breadth-first neighborhood bounded to max_nodes for clean UI visualization
        visited = {transaction_id}
        frontier = {transaction_id}
        for _ in range(hops):
            next_frontier = set()
            for u in frontier:
                nbrs = list(self.graph.neighbors(u))
                # Prioritize high-risk & account/device/ip neighbors
                nbrs.sort(key=lambda n: float(self.graph.nodes[n].get("max_risk", 0.0)), reverse=True)
                for v in nbrs:
                    if v not in visited and len(visited) < max_nodes:
                        visited.add(v)
                        next_frontier.add(v)
            frontier = next_frontier
            if len(visited) >= max_nodes:
                break

        sub = self.graph.subgraph(visited)
        nodes_out = []
        for n, data in sub.nodes(data=True):
            nodes_out.append(
                {
                    "id": n,
                    "label": data.get("label", n),
                    "type": data.get("node_type", "account"),
                    "max_risk": round(float(data.get("max_risk", 0.0)), 4),
                    "risk_level": (
                        "HIGH" if data.get("max_risk", 0.0) >= 0.70
                        else "MEDIUM" if data.get("max_risk", 0.0) >= 0.35
                        else "LOW"
                    ),
                    "degree": int(self.graph.degree(n)),
                    "centrality": round(float(self.degree_centrality.get(n, 0.0)), 5),
                    "community_id": self.communities.get(n),
                    "is_center": n == transaction_id,
                    "is_synthetic_enrichment": bool(data.get("is_synthetic_enrichment", False)),
                    "amount": data.get("amount"),
                    "tx_type": data.get("tx_type"),
                }
            )

        edges_out = []
        for u, v, data in sub.edges(data=True):
            edges_out.append(
                {
                    "source": u,
                    "target": v,
                    "rel_type": data.get("rel_type", "CONNECTED_TO"),
                    "is_synthetic_enrichment": bool(data.get("is_synthetic_enrichment", False)),
                    "step": data.get("step"),
                }
            )

        # Shared entity analysis
        dev = tx_info.get("device_id")
        ip = tx_info.get("ip_address")
        shared_dev_accts = [a for a in self.shared_device_map.get(dev, []) if a != orig] if dev else []
        shared_ip_accts = [a for a in self.shared_ip_map.get(ip, []) if a != orig] if ip else []

        # Check multi-hop directed flow chain (e.g., orig -> dest -> next)
        chain_paths = []
        if dest and dest in self.directed_flow:
            for nxt in list(self.directed_flow.successors(dest))[:5]:
                edge_d = self.directed_flow.get_edge_data(dest, nxt) or {}
                if edge_d.get("step", -1) >= tx_info["step"] and edge_d.get("step", 999999) <= tx_info["step"] + 4:
                    chain_paths.append(
                        {
                            "path": [orig, dest, nxt],
                            "followup_tx_id": edge_d.get("tx_id"),
                            "followup_step": edge_d.get("step"),
                            "followup_amount": edge_d.get("amount"),
                        }
                    )

        # Community risk density
        orig_comm = self.communities.get(orig)
        comm_info = self.community_stats.get(orig_comm) if orig_comm is not None else None
        dest_deg = int(self.graph.degree(dest)) if dest and dest in self.graph else 0
        orig_deg = int(self.graph.degree(orig)) if orig in self.graph else 0

        # Related high-risk accounts within neighborhood (excluding center tx)
        related_high_risk = [
            n["id"]
            for n in nodes_out
            if n["type"] == "account" and n["id"] not in (orig, dest) and n["max_risk"] >= 0.70
        ]

        # Transparent heuristic graph indicator [0, 1] (NOT proof of fraud!)
        score = 0.0
        findings: list[str] = []
        if chain_paths:
            score += 0.32
            findings.append(
                f"Detected {len(chain_paths)} rapid pass-through transfer path(s) leaving destination {dest} within 4 hours."
            )
        if shared_dev_accts:
            high_dev_peers = sum(1 for a in shared_dev_accts if self.graph.nodes[a].get("max_risk", 0.0) >= 0.65)
            score += min(0.28, 0.06 * len(shared_dev_accts) + 0.12 * high_dev_peers)
            findings.append(
                f"[Synthetic Demo Field] Device {dev} is shared with {len(shared_dev_accts)} other account(s) "
                f"({high_dev_peers} with elevated risk scores). Requires corroboration; not proof of fraud."
            )
        if shared_ip_accts:
            high_ip_peers = sum(1 for a in shared_ip_accts if self.graph.nodes[a].get("max_risk", 0.0) >= 0.65)
            score += min(0.22, 0.05 * len(shared_ip_accts) + 0.10 * high_ip_peers)
            findings.append(
                f"[Synthetic Demo Field] IP {ip} is shared with {len(shared_ip_accts)} other account(s) "
                f"({high_ip_peers} with elevated risk scores). Offices/households commonly share IPs."
            )
        if comm_info and comm_info["high_risk_members"] >= 2:
            score += min(0.25, 0.08 * comm_info["high_risk_members"])
            findings.append(
                f"Origin account belongs to community #{comm_info['community_id']} "
                f"({comm_info['member_count']} members, {comm_info['high_risk_members']} high-risk nodes, "
                f"mean max risk {comm_info['mean_max_risk']:.2f})."
            )
        if related_high_risk:
            score += min(0.18, 0.06 * len(related_high_risk))
            findings.append(
                f"{len(related_high_risk)} related account(s) in the {hops}-hop neighborhood carry high ML risk."
            )
        if not findings:
            findings.append("No elevated multi-hop, shared-entity, or high-risk cluster patterns detected in the neighborhood.")

        graph_risk_score = round(min(1.0, score), 4)

        return {
            "found": True,
            "transaction_id": transaction_id,
            "max_hops": hops,
            "graph_risk_score": graph_risk_score,
            "nodes": nodes_out,
            "edges": edges_out,
            "findings": findings,
            "metrics": {
                "origin_degree": orig_deg,
                "dest_degree": dest_deg,
                "origin_centrality": round(float(self.degree_centrality.get(orig, 0.0)), 5),
                "dest_centrality": round(float(self.degree_centrality.get(dest, 0.0)), 5) if dest else 0.0,
                "connected_component_size": int(len(nx.node_connected_component(self.graph, orig))) if orig in self.graph else 0,
                "community": comm_info,
                "neighborhood_node_count": len(nodes_out),
                "neighborhood_edge_count": len(edges_out),
            },
            "shared_entities": {
                "device_id": dev,
                "shared_device_accounts": shared_dev_accts[:15],
                "ip_address": ip,
                "shared_ip_accounts": shared_ip_accts[:15],
            },
            "pass_through_paths": chain_paths,
            "related_high_risk_accounts": related_high_risk[:12],
            "caveat": (
                "Graph proximity and shared device/IP attributes are investigative indicators only, "
                "not proof of fraud. Synthetic demo fields are explicitly labeled."
            ),
        }


_graph_singleton: TransactionGraphEngine | None = None


def get_graph_engine() -> TransactionGraphEngine:
    global _graph_singleton
    if _graph_singleton is None:
        _graph_singleton = TransactionGraphEngine()
    return _graph_singleton
