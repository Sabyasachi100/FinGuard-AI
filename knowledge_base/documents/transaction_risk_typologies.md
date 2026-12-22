---
doc_id: TYP-002
title: Financial Transaction Risk Typologies
doc_type: typology
category: detection
risk_level: high
source: FinGuard AI Educational Knowledge Base (Synthetic Example)
version: 1.0.0
---

> **Educational Notice**: Synthetic research documentation illustrating common mobile-money fraud typologies modeled in educational datasets like PaySim. Not affiliated with any financial institution.

# Financial Transaction Risk Typologies

## 1. Account Takeover Drain (TRANSFER + CASH_OUT)
In mobile-money settings, a frequent adversarial pattern involves an originator account executing a large `TRANSFER` that empties or nearly empties the entire available balance (`balance_drain_ratio >= 0.90`), followed closely by a `CASH_OUT` from the intermediary destination account.
- **Key Indicators**: Unusually high amount relative to account history, full-balance drain, rapid transfer-to-cash-out sequencing, new destination counterparty.
- **Common False Positives**: Legitimate rent payments, property/vehicle down payments, or account closures. Always verify historical balance trends and prior transfer counterparties.

## 2. Rapid Structuring / Smurfing
Actors split a larger value transfer into multiple smaller `TRANSFER` or `CASH_OUT` events just beneath typical monitoring thresholds within a short window.
- **Key Indicators**: Elevated 1h/24h transaction velocity, repetitive amounts with low variance, repeated interaction with the same counterparty cluster.
- **Investigation Step**: Aggregate cumulative outflow over 24 hours and compare against the account's historical weekly average.

## 3. Mule Chain Layering
Funds move sequentially across 2 to 4 newly created or previously dormant intermediary accounts before exiting via `CASH_OUT`.
- **Key Indicators**: High flow-through ratio (incoming balance equals outgoing amount within minutes), connected-component chain topology, synchronized timestamps.
- **Important Caveat**: Legitimate bill-splitting groups, small marketplaces, and remittance agents can produce multi-hop chains. Confirm timing asymmetry and zero residual balances.

## 4. Dormant Account Reactivation
An account with minimal prior activity suddenly transacts at multiples of its historical maximum amount, often outside its normal active hours.
- **Key Indicators**: Long `time_since_prev_tx`, extreme `amount_zscore_account`, abrupt change in transaction type or location.

## 5. Balance Reconciliation Discrepancies
In PaySim-like transaction logs, mismatches between `oldbalanceOrg - amount` and `newbalanceOrig` (or `oldbalanceDest + amount` and `newbalanceDest`) often reflect interrupted processing, reversals, or anomalous system entries. Note that in certain real datasets, balance errors can correlate heavily with fraud labeling artifacts—analysts must interpret them cautiously and inspect models trained both with and without raw balance features to prevent shortcut reliance.
