"""Leak-free Feature Engineering module for fraud detection & anomaly scoring.

Explicitly documents which fields come directly from the PaySim schema, which
are engineered from causal/historical state, and which are synthetic enrichment.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

TX_TYPE_LIST = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]

FEATURE_PROVENANCE: dict[str, dict[str, str]] = {
    "amount": {"origin": "dataset_native", "description": "Raw transaction value"},
    "log_amount": {"origin": "engineered", "description": "log1p(amount) to compress heavy tails"},
    "step_hour_sin": {"origin": "engineered", "description": "Cyclical sine encoding of hour-of-day"},
    "step_hour_cos": {"origin": "engineered", "description": "Cyclical cosine encoding of hour-of-day"},
    "is_night_hour": {"origin": "engineered", "description": "1 if transaction hour is between 00:00 and 05:59"},
    "is_merchant_dest": {"origin": "engineered", "description": "1 if destination ID starts with 'M' (merchant)"},
    "oldbalance_org": {"origin": "dataset_native", "description": "Origin account balance before transaction"},
    "newbalance_orig": {"origin": "dataset_native", "description": "Origin account balance after transaction"},
    "oldbalance_dest": {"origin": "dataset_native", "description": "Destination balance before transaction"},
    "newbalance_dest": {"origin": "dataset_native", "description": "Destination balance after transaction"},
    "balance_drain_ratio": {"origin": "engineered", "description": "amount / (oldbalanceOrg + 1), capped at 2.0"},
    "orig_balance_zero_after": {"origin": "engineered", "description": "1 if newbalanceOrig == 0 and amount > 0"},
    "orig_balance_error": {"origin": "engineered", "description": "Discrepancy between expected and reported origin balance"},
    "dest_balance_error": {"origin": "engineered", "description": "Discrepancy between expected and reported destination balance"},
    "acct_tx_count_prior": {"origin": "engineered", "description": "Causal prior transaction count for origin account"},
    "acct_avg_amount_prior": {"origin": "engineered", "description": "Account historical mean amount (training prior fallback)"},
    "amount_ratio_to_acct_avg": {"origin": "engineered", "description": "amount / (account historical avg + 1)"},
    "amount_zscore_acct": {"origin": "engineered", "description": "Standardized deviation from account spending baseline"},
    "time_since_prev_tx_hours": {"origin": "engineered", "description": "Hours elapsed since origin account's previous transaction"},
    "acct_velocity_1h": {"origin": "engineered", "description": "Prior tx count from same account within 1 hour"},
    "acct_velocity_24h": {"origin": "engineered", "description": "Prior tx count from same account within 24 hours"},
    "dest_tx_count_prior": {"origin": "engineered", "description": "Observed inbound frequency of destination account/merchant"},
    "merchant_avg_amount": {"origin": "engineered", "description": "Destination historical average transaction value"},
    "dest_is_new_for_orig": {"origin": "engineered", "description": "1 if origin has not transacted with this destination before"},
    "type_CASH_IN": {"origin": "dataset_native_onehot", "description": "Transaction type indicator: CASH_IN"},
    "type_CASH_OUT": {"origin": "dataset_native_onehot", "description": "Transaction type indicator: CASH_OUT"},
    "type_DEBIT": {"origin": "dataset_native_onehot", "description": "Transaction type indicator: DEBIT"},
    "type_PAYMENT": {"origin": "dataset_native_onehot", "description": "Transaction type indicator: PAYMENT"},
    "type_TRANSFER": {"origin": "dataset_native_onehot", "description": "Transaction type indicator: TRANSFER"},
}

FEATURE_COLUMNS: list[str] = list(FEATURE_PROVENANCE.keys())

# Subset used for unsupervised Isolation Forest behavioral anomaly detection
ANOMALY_FEATURE_COLUMNS: list[str] = [
    "log_amount",
    "balance_drain_ratio",
    "amount_ratio_to_acct_avg",
    "amount_zscore_acct",
    "time_since_prev_tx_hours",
    "acct_velocity_1h",
    "acct_velocity_24h",
    "is_night_hour",
    "orig_balance_error",
    "dest_tx_count_prior",
]


class FeatureEngineer:
    """Fits baseline statistics strictly on training data to avoid leakage.

    During `transform()`, behavioral history features are computed causally in
    chronological order (never peeking at future transactions or fraud labels).
    """

    def __init__(self) -> None:
        self.global_mean_amount: float = 0.0
        self.global_std_amount: float = 1.0
        self.account_stats: dict[str, dict[str, Any]] = {}
        self.dest_stats: dict[str, dict[str, Any]] = {}
        self.known_pairs: set[tuple[str, str]] = set()
        self.is_fitted: bool = False

    def fit(self, train_df: pd.DataFrame) -> "FeatureEngineer":
        amounts = pd.to_numeric(train_df["amount"], errors="coerce").fillna(0.0)
        self.global_mean_amount = float(amounts.mean()) if len(amounts) else 0.0
        std_val = float(amounts.std(ddof=0)) if len(amounts) > 1 else 1.0
        self.global_std_amount = max(std_val, 1.0)

        self.account_stats = {}
        for acct, grp in train_df.groupby("nameOrig", sort=False):
            a_vals = pd.to_numeric(grp["amount"], errors="coerce").fillna(0.0)
            ts_vals = pd.to_datetime(grp["timestamp"], utc=True, errors="coerce").dropna()
            last_ts = float(ts_vals.max().timestamp()) if len(ts_vals) else 0.0
            recent_ts = sorted(float(t.timestamp()) for t in ts_vals.tail(50))
            self.account_stats[str(acct)] = {
                "count": int(len(a_vals)),
                "sum": float(a_vals.sum()),
                "sum_sq": float((a_vals ** 2).sum()),
                "last_ts": last_ts,
                "recent_ts": recent_ts,
            }

        self.dest_stats = {}
        for dest, grp in train_df.groupby("nameDest", sort=False):
            d_vals = pd.to_numeric(grp["amount"], errors="coerce").fillna(0.0)
            self.dest_stats[str(dest)] = {
                "count": int(len(d_vals)),
                "sum": float(d_vals.sum()),
            }

        self.known_pairs = set(
            zip(train_df["nameOrig"].astype(str), train_df["nameDest"].astype(str))
        )
        self.is_fitted = True
        return self

    def transform(
        self,
        df: pd.DataFrame,
        causal_roll_forward: bool = True,
        update_state: bool = False,
    ) -> pd.DataFrame:
        """Transform transactions into the model feature matrix.

        When `causal_roll_forward=True`, each row only sees transactions that
        occurred strictly before it. When `update_state=False`, the fitted
        baseline snapshot is not mutated (ideal for val/test/single inference).
        """
        if not self.is_fitted:
            raise RuntimeError("FeatureEngineer must be fitted on training data before transform().")

        # Local working copy of stats so val/test transforms remain deterministic
        acct_state: dict[str, dict[str, Any]] = (
            self.account_stats
            if update_state
            else {}
        )
        dest_state: dict[str, dict[str, Any]] = (
            self.dest_stats
            if update_state
            else {}
        )
        pair_state: set[tuple[str, str]] = self.known_pairs if update_state else set()

        def _get_acct(orig: str) -> dict[str, Any]:
            if orig in acct_state:
                return acct_state[orig]
            if not update_state:
                base = self.account_stats.get(orig)
                if base is not None:
                    copied = {
                        "count": base["count"],
                        "sum": base["sum"],
                        "sum_sq": base["sum_sq"],
                        "last_ts": base["last_ts"],
                        "recent_ts": list(base["recent_ts"]),
                    }
                else:
                    copied = {"count": 0, "sum": 0.0, "sum_sq": 0.0, "last_ts": 0.0, "recent_ts": []}
                acct_state[orig] = copied
                return copied
            acct_state[orig] = {"count": 0, "sum": 0.0, "sum_sq": 0.0, "last_ts": 0.0, "recent_ts": []}
            return acct_state[orig]

        def _get_dest(dest: str) -> dict[str, Any]:
            if dest in dest_state:
                return dest_state[dest]
            if not update_state:
                base = self.dest_stats.get(dest)
                copied = {"count": base["count"], "sum": base["sum"]} if base else {"count": 0, "sum": 0.0}
                dest_state[dest] = copied
                return copied
            dest_state[dest] = {"count": 0, "sum": 0.0}
            return dest_state[dest]

        # If transforming the training split itself with causal_roll_forward, start fresh
        if causal_roll_forward and not update_state:
            pass

        n = len(df)
        out = pd.DataFrame(index=df.index)

        amounts = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        steps = pd.to_numeric(df["step"], errors="coerce").fillna(0).to_numpy(dtype=int)
        old_org = pd.to_numeric(df["oldbalanceOrg"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        new_org = pd.to_numeric(df["newbalanceOrig"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        old_dest = pd.to_numeric(df["oldbalanceDest"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        new_dest = pd.to_numeric(df["newbalanceDest"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        tx_types = df["type"].astype(str).str.upper().to_numpy()
        origs = df["nameOrig"].astype(str).to_numpy()
        dests = df["nameDest"].astype(str).to_numpy()
        ts_series = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        ts_epoch = (ts_series.astype("int64") / 1e9).to_numpy()
        ts_epoch = np.where(np.isnan(ts_epoch) | (ts_epoch < 0), steps * 3600.0, ts_epoch)

        hours = steps % 24
        out["amount"] = amounts
        out["log_amount"] = np.log1p(np.maximum(amounts, 0.0))
        out["step_hour_sin"] = np.sin(2.0 * np.pi * hours / 24.0)
        out["step_hour_cos"] = np.cos(2.0 * np.pi * hours / 24.0)
        out["is_night_hour"] = ((hours >= 0) & (hours <= 5)).astype(float)
        out["is_merchant_dest"] = np.array([1.0 if d.startswith("M") else 0.0 for d in dests])
        out["oldbalance_org"] = old_org
        out["newbalance_orig"] = new_org
        out["oldbalance_dest"] = old_dest
        out["newbalance_dest"] = new_dest
        out["balance_drain_ratio"] = np.clip(amounts / (old_org + 1.0), 0.0, 2.0)
        out["orig_balance_zero_after"] = ((new_org == 0.0) & (amounts > 0.0)).astype(float)

        expected_new_org = np.where(tx_types == "CASH_IN", old_org + amounts, old_org - amounts)
        expected_new_dest = np.where(tx_types == "PAYMENT", 0.0, old_dest + amounts)
        out["orig_balance_error"] = np.abs(new_org - np.maximum(0.0, expected_new_org))
        out["dest_balance_error"] = np.where(
            tx_types == "PAYMENT",
            0.0,
            np.abs(new_dest - np.maximum(0.0, expected_new_dest)),
        )

        # Sequential causal history arrays
        acct_cnt = np.zeros(n, dtype=float)
        acct_avg = np.zeros(n, dtype=float)
        amt_ratio = np.zeros(n, dtype=float)
        amt_z = np.zeros(n, dtype=float)
        time_since_prev = np.zeros(n, dtype=float)
        vel_1h = np.zeros(n, dtype=float)
        vel_24h = np.zeros(n, dtype=float)
        dest_cnt = np.zeros(n, dtype=float)
        dest_avg = np.zeros(n, dtype=float)
        dest_new = np.zeros(n, dtype=float)

        for i in range(n):
            o = origs[i]
            d = dests[i]
            a = amounts[i]
            t = float(ts_epoch[i])

            st = _get_acct(o)
            cnt = st["count"]
            if cnt > 0:
                mean_a = st["sum"] / cnt
                var_a = max(0.0, (st["sum_sq"] / cnt) - mean_a * mean_a)
                std_a = max(np.sqrt(var_a), 25.0)
            else:
                mean_a = self.global_mean_amount
                std_a = self.global_std_amount

            acct_cnt[i] = float(cnt)
            acct_avg[i] = mean_a
            amt_ratio[i] = float(np.clip(a / (mean_a + 1.0), 0.0, 25.0))
            amt_z[i] = float(np.clip((a - mean_a) / std_a, -5.0, 12.0))

            if st["last_ts"] > 0 and t >= st["last_ts"]:
                time_since_prev[i] = float(min((t - st["last_ts"]) / 3600.0, 720.0))
            else:
                time_since_prev[i] = 168.0  # 1-week neutral cold-start prior

            # Velocity within trailing 1h / 24h
            r_ts = st["recent_ts"]
            cutoff_1h = t - 3600.0
            cutoff_24h = t - 86400.0
            vel_1h[i] = float(sum(1 for pt in r_ts if cutoff_1h <= pt <= t))
            vel_24h[i] = float(sum(1 for pt in r_ts if cutoff_24h <= pt <= t))

            dst = _get_dest(d)
            dest_cnt[i] = float(dst["count"])
            dest_avg[i] = (dst["sum"] / dst["count"]) if dst["count"] > 0 else self.global_mean_amount
            pair = (o, d)
            is_known = (pair in self.known_pairs) or (pair in pair_state)
            dest_new[i] = 0.0 if is_known else 1.0

            if causal_roll_forward:
                st["count"] += 1
                st["sum"] += a
                st["sum_sq"] += a * a
                st["last_ts"] = max(st["last_ts"], t)
                r_ts.append(t)
                if len(r_ts) > 60:
                    st["recent_ts"] = r_ts[-60:]
                dst["count"] += 1
                dst["sum"] += a
                pair_state.add(pair)

        out["acct_tx_count_prior"] = acct_cnt
        out["acct_avg_amount_prior"] = acct_avg
        out["amount_ratio_to_acct_avg"] = amt_ratio
        out["amount_zscore_acct"] = amt_z
        out["time_since_prev_tx_hours"] = time_since_prev
        out["acct_velocity_1h"] = vel_1h
        out["acct_velocity_24h"] = vel_24h
        out["dest_tx_count_prior"] = dest_cnt
        out["merchant_avg_amount"] = dest_avg
        out["dest_is_new_for_orig"] = dest_new

        for t_name in TX_TYPE_LIST:
            out[f"type_{t_name}"] = (tx_types == t_name).astype(float)

        return out[FEATURE_COLUMNS].replace([np.inf, -np.inf], 0.0).fillna(0.0)

    def transform_train_causal(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """Compute leak-free causal features on the training set from an empty state,
        then fit the final baseline snapshot on the full training split for val/test."""
        # Initialize empty state with only global priors
        temp = FeatureEngineer()
        amounts = pd.to_numeric(train_df["amount"], errors="coerce").fillna(0.0)
        temp.global_mean_amount = float(amounts.mean()) if len(amounts) else 0.0
        temp.global_std_amount = max(float(amounts.std(ddof=0)) if len(amounts) > 1 else 1.0, 1.0)
        temp.is_fitted = True

        x_train = temp.transform(train_df, causal_roll_forward=True, update_state=True)

        # Copy full final training stats into self for downstream val/test inference
        self.global_mean_amount = temp.global_mean_amount
        self.global_std_amount = temp.global_std_amount
        self.account_stats = temp.account_stats
        self.dest_stats = temp.dest_stats
        self.known_pairs = temp.known_pairs
        self.is_fitted = True
        return x_train
