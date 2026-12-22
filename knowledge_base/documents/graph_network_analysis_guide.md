---
doc_id: GRP-006
title: Graph Network Analysis Interpretation Guide
doc_type: guide
category: graph
risk_level: medium
source: FinGuard AI Educational Knowledge Base (Synthetic Example)
version: 1.0.0
---

> **Educational Notice**: Technical guide explaining how FinGuard AI interprets NetworkX graph features in transaction investigations.

# Graph Network Analysis Interpretation Guide

## 1. Observed vs Simulated Graph Entities
- **Observed (PaySim schema)**: `Account` (`nameOrig`, `nameDest`), `Merchant` (`M*` prefixed destinations), and `Transaction` nodes, linked via `INITIATES`, `RECEIVES`, and `PAYS` edges.
- **Simulated Demonstration Fields (Absent in raw PaySim)**: `Device` and `IP` nodes (`USES_DEVICE`, `USES_IP`, `SHARES_DEVICE`, `SHARES_IP`). FinGuard AI tags these edges with `is_synthetic_enrichment: true` so analysts never mistake simulated demo attributes for observed dataset fields.

## 2. Interpreting Graph Metrics
- **Degree Centrality**: High in-degree on a personal account may indicate a funnel or mule hub; high in-degree on a verified merchant node is usually normal commercial activity.
- **Connected Components & Communities**: Modularity-based communities reveal tightly interacting sub-groups. A community with elevated mean fraud probability warrants holistic cluster review rather than isolated single-tx inspection.
- **Multi-Hop Paths**: Exploring 2–3 hops from a flagged transaction uncovers pass-through patterns (`A -> Tx1 -> B -> Tx2 -> C`). Always inspect edge timestamps (`step`) to verify forward temporal direction.

## 3. Crucial False-Association Warning
Graph proximity is **not** proof of fraud. Sharing an IP address, device ID, or merchant counterparty with a flagged account can happen innocently across families, workplaces, campuses, carrier NAT gateways, and popular merchants. Always require independent transaction-level evidence before escalating.
