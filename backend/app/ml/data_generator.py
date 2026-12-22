"""Reproducible PaySim-compatible synthetic mobile money dataset generator.

IMPORTANT DISCLAIMER:
    This generator produces purely synthetic educational data modeled on the
    publicly documented PaySim schema. It does NOT contain real PayPal or
    commercial bank customer records.

    Fields `device_id`, `ip_address`, `location`, and `merchant_category` are
    explicitly flagged as synthetic demonstration enrichment fields (absent in
    raw PaySim) solely to support NetworkX graph exploration and filtering.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

TX_TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]
TX_TYPE_PROBS = [0.34, 0.14, 0.30, 0.18, 0.04]

LOCATIONS = [
    "New York, US",
    "San Francisco, US",
    "Chicago, US",
    "Austin, US",
    "Seattle, US",
    "Boston, US",
    "London, UK",
    "Toronto, CA",
    "Singapore, SG",
    "Dublin, IE",
]

MERCHANT_CATEGORIES = [
    "RETAIL_ECOMMERCE",
    "GROCERY",
    "UTILITIES",
    "TRAVEL",
    "CLOUD_SAAS",
    "FOOD_DELIVERY",
    "ELECTRONICS",
    "TELECOM",
]


def _make_ip(rng: np.random.Generator, subnet: int | None = None) -> str:
    s = subnet if subnet is not None else int(rng.integers(1, 250))
    return f"10.{s}.{int(rng.integers(1, 250))}.{int(rng.integers(2, 250))}"


def generate_synthetic_paysim(
    n_transactions: int = 12000,
    n_accounts: int = 900,
    n_merchants: int = 120,
    n_hours: int = 720,  # 30 days
    seed: int = 42,
    fraud_ratio_target: float = 0.036,
    base_timestamp: datetime | None = None,
) -> pd.DataFrame:
    """Generate a chronologically ordered, realistic synthetic PaySim-style dataset.

    Includes 4 realistic fraud typologies + realistic benign noise (large valid
    payments, shared corporate/office IPs, occasional balance discrepancies) so
    model evaluation is genuinely non-trivial and informative.
    """
    rng = np.random.default_rng(seed)
    start_ts = base_timestamp or datetime(2026, 10, 1, 0, 0, 0, tzinfo=timezone.utc)

    account_ids = [f"C{100000 + i}" for i in range(n_accounts)]
    merchant_ids = [f"M{500000 + i}" for i in range(n_merchants)]
    merchant_cats = {m: str(rng.choice(MERCHANT_CATEGORIES)) for m in merchant_ids}
    merchant_locs = {m: str(rng.choice(LOCATIONS)) for m in merchant_ids}

    # Per-account baseline attributes
    account_home_loc = {a: str(rng.choice(LOCATIONS)) for a in account_ids}
    account_balance = {
        a: float(np.clip(rng.lognormal(mean=8.8, sigma=1.1), 250.0, 450_000.0))
        for a in account_ids
    }
    account_spend_scale = {
        a: float(np.clip(rng.lognormal(mean=5.6, sigma=0.75), 25.0, 9_500.0))
        for a in account_ids
    }
    # Assign primary device & IP (with realistic shared office/household hubs)
    shared_ips = [_make_ip(rng, subnet=200 + i) for i in range(25)]
    shared_devices = [f"DEV-{1000 + i}" for i in range(20)]
    account_device = {}
    account_ip = {}
    for a in account_ids:
        if rng.random() < 0.14:
            account_device[a] = str(rng.choice(shared_devices))
            account_ip[a] = str(rng.choice(shared_ips))
        else:
            account_device[a] = f"DEV-{int(rng.integers(2000, 99999))}"
            account_ip[a] = _make_ip(rng, subnet=int(rng.integers(10, 190)))

    rows: list[dict] = []

    # Reserve ~fraud_ratio_target of transactions for patterned fraud scenarios
    n_fraud_target = max(80, int(n_transactions * fraud_ratio_target))
    n_benign = max(500, n_transactions - n_fraud_target)

    # 1. Generate benign baseline activity
    benign_steps = np.sort(rng.integers(1, n_hours + 1, size=n_benign))
    # Bias benign activity slightly toward daytime hours (8..21)
    for idx in range(n_benign):
        step = int(benign_steps[idx])
        hour_of_day = step % 24
        if hour_of_day in (1, 2, 3, 4) and rng.random() < 0.55:
            step = min(n_hours, step + int(rng.integers(6, 12)))

        tx_type = str(rng.choice(TX_TYPES, p=TX_TYPE_PROBS))
        orig = str(rng.choice(account_ids))
        old_org = round(account_balance[orig], 2)

        # Occasional legitimate high-value / full-balance transfers (rent, savings sweep, bill bursts)
        is_large_legit = rng.random() < 0.055
        is_legit_zero_dest = rng.random() < 0.14
        base_amt = account_spend_scale[orig] * float(rng.lognormal(mean=0.0, sigma=0.85))
        if is_large_legit and tx_type in ("TRANSFER", "PAYMENT", "CASH_OUT"):
            amount = round(float(np.clip(old_org * rng.uniform(0.65, 1.0), 1200.0, 180_000.0)), 2)
        else:
            amount = round(float(np.clip(base_amt, 5.0, max(50.0, old_org * 0.90))), 2)

        if tx_type == "PAYMENT":
            dest = str(rng.choice(merchant_ids))
            old_dest = 0.0
            new_dest = 0.0
            m_cat = merchant_cats[dest]
            loc = merchant_locs[dest] if rng.random() < 0.4 else account_home_loc[orig]
        else:
            dest = str(rng.choice(account_ids))
            while dest == orig:
                dest = str(rng.choice(account_ids))
            old_dest = round(float(rng.uniform(0.0, 250.0)) if is_legit_zero_dest else account_balance[dest], 2)
            new_dest = round(old_dest + (amount if tx_type != "CASH_IN" else -min(amount, old_dest)), 2)
            account_balance[dest] = max(0.0, new_dest)
            m_cat = None
            loc = account_home_loc[orig] if rng.random() < 0.85 else str(rng.choice(LOCATIONS))

        if tx_type == "CASH_IN":
            new_org = round(old_org + amount, 2)
        else:
            new_org = round(max(0.0, old_org - amount), 2)
        account_balance[orig] = max(150.0, new_org) if new_org < 150.0 and rng.random() < 0.6 else new_org

        # Small realistic reconciliation noise in ~4% of benign logs
        if rng.random() < 0.04:
            new_org = round(max(0.0, new_org + float(rng.uniform(-120.0, 120.0))), 2)

        minute = int(rng.integers(0, 60))
        second = int(rng.integers(0, 60))
        ts = start_ts + timedelta(hours=step - 1, minutes=minute, seconds=second)

        rows.append(
            {
                "step": step,
                "timestamp": ts.isoformat(),
                "type": tx_type,
                "amount": amount,
                "nameOrig": orig,
                "oldbalanceOrg": old_org,
                "newbalanceOrig": new_org,
                "nameDest": dest,
                "oldbalanceDest": old_dest,
                "newbalanceDest": new_dest,
                "isFraud": 0,
                "isFlaggedFraud": int(tx_type == "TRANSFER" and amount > 200_000),
                "location": loc,
                "device_id": account_device[orig],
                "ip_address": account_ip[orig],
                "merchant_category": m_cat,
                "fraud_pattern": None,
                "is_synthetic_enrichment": True,
            }
        )

    # 1b. Add realistic benign bill-splitting / savings sweep bursts (creates genuine velocity overlap)
    n_benign_bursts = max(25, n_benign // 260)
    for _ in range(n_benign_bursts):
        b_actor = str(rng.choice(account_ids[:-45]))
        b_dest = str(rng.choice(account_ids[:-45]))
        while b_dest == b_actor:
            b_dest = str(rng.choice(account_ids[:-45]))
        b_step = int(rng.integers(3, n_hours - 3))
        b_ts = start_ts + timedelta(hours=b_step - 1, minutes=int(rng.integers(0, 20)))
        b_bal = float(np.clip(rng.lognormal(mean=8.6, sigma=0.7), 1500.0, 35_000.0))
        b_unit = round(b_bal * float(rng.uniform(0.18, 0.28)), 2)
        for k in range(int(rng.integers(2, 4))):
            new_b = round(max(0.0, b_bal - b_unit), 2)
            old_d = round(float(rng.uniform(0.0, 1800.0)), 2)
            rows.append(
                {
                    "step": b_step,
                    "timestamp": b_ts.isoformat(),
                    "type": "TRANSFER" if k < 2 else "CASH_OUT",
                    "amount": b_unit,
                    "nameOrig": b_actor,
                    "oldbalanceOrg": round(b_bal, 2),
                    "newbalanceOrig": new_b,
                    "nameDest": b_dest,
                    "oldbalanceDest": old_d,
                    "newbalanceDest": round(old_d + b_unit, 2),
                    "isFraud": 0,
                    "isFlaggedFraud": 0,
                    "location": account_home_loc[b_actor],
                    "device_id": account_device[b_actor],
                    "ip_address": account_ip[b_actor],
                    "merchant_category": None,
                    "fraud_pattern": None,
                    "is_synthetic_enrichment": True,
                }
            )
            b_bal = new_b
            b_ts = b_ts + timedelta(minutes=int(rng.integers(6, 28)))

    # 2. Inject 4 realistic fraud typologies across timeline (including realistic overlap with benign)
    fraud_rows: list[dict] = []
    mule_pool = account_ids[-45:]
    fraud_devices = [f"DEV-F{100 + i}" for i in range(14)]
    fraud_ips = [_make_ip(rng, subnet=240 + i) for i in range(10)]

    def _next_step_late_night_biased() -> int:
        s = int(rng.integers(5, n_hours - 3))
        if rng.random() < 0.34:
            day_base = (s // 24) * 24
            s = min(n_hours - 3, max(1, day_base + int(rng.integers(0, 6))))
        return s

    while len(fraud_rows) < n_fraud_target:
        pattern = str(
            rng.choice(
                ["account_takeover_drain", "mule_chain_layering", "rapid_structuring", "dormant_reactivation"],
                p=[0.34, 0.26, 0.24, 0.16],
            )
        )
        base_step = _next_step_late_night_biased()
        f_dev = str(rng.choice(fraud_devices)) if rng.random() < 0.7 else None
        f_ip = str(rng.choice(fraud_ips)) if rng.random() < 0.72 else None

        if pattern == "account_takeover_drain":
            victim = str(rng.choice(account_ids[:-45]))
            # Realistic overlap: some fraud routes through normal peer accounts, not only mule pool
            target_pool = mule_pool if rng.random() < 0.60 else account_ids[:-45]
            mule = str(rng.choice(target_pool))
            bal = max(account_balance[victim], float(rng.uniform(2_200.0, 55_000.0)))
            drain_ratio = float(rng.uniform(0.62, 1.0))
            amt = round(bal * drain_ratio, 2)
            err_offset = float(rng.uniform(0, amt * 0.08)) if rng.random() < 0.30 else 0.0
            new_org = round(max(0.0, bal - amt + err_offset), 2)
            old_dest = round(float(rng.uniform(0.0, 4500.0)), 2)
            new_dest = round(old_dest + amt, 2)
            ts1 = start_ts + timedelta(hours=base_step - 1, minutes=int(rng.integers(0, 35)))
            fraud_loc = str(rng.choice([l for l in LOCATIONS if l != account_home_loc[victim]]))

            fraud_rows.append(
                {
                    "step": base_step,
                    "timestamp": ts1.isoformat(),
                    "type": "TRANSFER",
                    "amount": amt,
                    "nameOrig": victim,
                    "oldbalanceOrg": round(bal, 2),
                    "newbalanceOrig": new_org,
                    "nameDest": mule,
                    "oldbalanceDest": old_dest,
                    "newbalanceDest": new_dest,
                    "isFraud": 1,
                    "isFlaggedFraud": int(amt > 200_000),
                    "location": fraud_loc,
                    "device_id": f_dev or account_device[victim],
                    "ip_address": f_ip or account_ip[victim],
                    "merchant_category": None,
                    "fraud_pattern": "account_takeover_drain",
                    "is_synthetic_enrichment": True,
                }
            )
            # Companion CASH_OUT step
            if len(fraud_rows) < n_fraud_target and rng.random() < 0.85:
                step2 = min(n_hours, base_step + int(rng.choice([0, 1, 1, 2])))
                cashout_amt = round(amt * float(rng.uniform(0.88, 1.0)), 2)
                ts2 = ts1 + timedelta(minutes=int(rng.integers(12, 75)))
                fraud_rows.append(
                    {
                        "step": step2,
                        "timestamp": ts2.isoformat(),
                        "type": "CASH_OUT",
                        "amount": cashout_amt,
                        "nameOrig": mule,
                        "oldbalanceOrg": new_dest,
                        "newbalanceOrig": round(max(0.0, new_dest - cashout_amt), 2),
                        "nameDest": str(rng.choice(mule_pool)),
                        "oldbalanceDest": 0.0,
                        "newbalanceDest": round(cashout_amt * float(rng.uniform(0.0, 1.0)), 2),
                        "isFraud": 1,
                        "isFlaggedFraud": 0,
                        "location": fraud_loc,
                        "device_id": f_dev or account_device[mule],
                        "ip_address": f_ip or account_ip[mule],
                        "merchant_category": None,
                        "fraud_pattern": "account_takeover_drain",
                        "is_synthetic_enrichment": True,
                    }
                )

        elif pattern == "mule_chain_layering":
            target_pool = mule_pool if rng.random() < 0.65 else account_ids[:-45]
            chain = list(rng.choice(target_pool, size=3, replace=False))
            start_acc = str(rng.choice(account_ids[:-45]))
            chain_amt = round(float(rng.uniform(1_800.0, 32_000.0)), 2)
            cur_step = base_step
            cur_ts = start_ts + timedelta(hours=cur_step - 1, minutes=int(rng.integers(0, 20)))
            hops = [start_acc, str(chain[0]), str(chain[1]), str(chain[2])]
            for h in range(3):
                if len(fraud_rows) >= n_fraud_target:
                    break
                hop_type = "CASH_OUT" if h == 2 else "TRANSFER"
                hop_amt = round(chain_amt * (1.0 - h * 0.03), 2)
                old_o = round(hop_amt * float(rng.uniform(1.0, 1.35)), 2)
                new_o = round(max(0.0, old_o - hop_amt), 2)
                old_d_hop = round(float(rng.uniform(0.0, 3500.0)), 2)
                fraud_rows.append(
                    {
                        "step": min(n_hours, cur_step),
                        "timestamp": cur_ts.isoformat(),
                        "type": hop_type,
                        "amount": hop_amt,
                        "nameOrig": hops[h],
                        "oldbalanceOrg": old_o,
                        "newbalanceOrig": new_o,
                        "nameDest": hops[h + 1],
                        "oldbalanceDest": old_d_hop,
                        "newbalanceDest": round(old_d_hop + hop_amt * float(rng.uniform(0.85, 1.0)), 2),
                        "isFraud": 1,
                        "isFlaggedFraud": 0,
                        "location": str(rng.choice(LOCATIONS)),
                        "device_id": f_dev or account_device[hops[h]],
                        "ip_address": f_ip or account_ip[hops[h]],
                        "merchant_category": None,
                        "fraud_pattern": "mule_chain_layering",
                        "is_synthetic_enrichment": True,
                    }
                )
                cur_ts = cur_ts + timedelta(minutes=int(rng.integers(8, 40)))
                cur_step = min(n_hours, base_step + int((cur_ts - start_ts).total_seconds() // 3600))

        elif pattern == "rapid_structuring":
            actor = str(rng.choice(account_ids[:-45]))
            target = str(rng.choice(mule_pool if rng.random() < 0.65 else account_ids[:-45]))
            burst_count = int(rng.integers(2, 5))
            unit_amt = round(float(rng.uniform(800.0, 4_200.0)), 2)
            cur_bal = round(unit_amt * burst_count * float(rng.uniform(1.12, 1.55)), 2)
            cur_ts = start_ts + timedelta(hours=base_step - 1, minutes=int(rng.integers(0, 15)))
            for b in range(burst_count):
                if len(fraud_rows) >= n_fraud_target:
                    break
                amt = round(unit_amt * float(rng.uniform(0.88, 1.12)), 2)
                new_b = round(max(0.0, cur_bal - amt), 2)
                old_d_rs = round(float(rng.uniform(0.0, 3200.0)) + unit_amt * b, 2)
                fraud_rows.append(
                    {
                        "step": min(n_hours, base_step + (b // 2)),
                        "timestamp": cur_ts.isoformat(),
                        "type": "TRANSFER" if b < burst_count - 1 else "CASH_OUT",
                        "amount": amt,
                        "nameOrig": actor,
                        "oldbalanceOrg": cur_bal,
                        "newbalanceOrig": new_b,
                        "nameDest": target,
                        "oldbalanceDest": old_d_rs,
                        "newbalanceDest": round(old_d_rs + amt, 2),
                        "isFraud": 1,
                        "isFlaggedFraud": 0,
                        "location": account_home_loc[actor] if rng.random() < 0.4 else str(rng.choice(LOCATIONS)),
                        "device_id": f_dev or account_device[actor],
                        "ip_address": f_ip or account_ip[actor],
                        "merchant_category": None,
                        "fraud_pattern": "rapid_structuring",
                        "is_synthetic_enrichment": True,
                    }
                )
                cur_bal = new_b
                cur_ts = cur_ts + timedelta(minutes=int(rng.integers(4, 18)))

        else:  # dormant_reactivation
            victim = str(rng.choice(account_ids[:-45]))
            target = str(rng.choice(mule_pool))
            amt = round(max(account_spend_scale[victim] * float(rng.uniform(6.0, 14.0)), 2_800.0), 2)
            old_o = round(amt * float(rng.uniform(1.0, 1.35)), 2)
            new_o = round(max(0.0, old_o - amt), 2)
            ts = start_ts + timedelta(hours=base_step - 1, minutes=int(rng.integers(0, 59)))
            fraud_rows.append(
                {
                    "step": base_step,
                    "timestamp": ts.isoformat(),
                    "type": str(rng.choice(["TRANSFER", "CASH_OUT"])),
                    "amount": amt,
                    "nameOrig": victim,
                    "oldbalanceOrg": old_o,
                    "newbalanceOrig": new_o,
                    "nameDest": target,
                    "oldbalanceDest": round(float(rng.uniform(0.0, 100.0)), 2),
                    "newbalanceDest": round(amt, 2),
                    "isFraud": 1,
                    "isFlaggedFraud": 0,
                    "location": str(rng.choice([l for l in LOCATIONS if l != account_home_loc[victim]])),
                    "device_id": f_dev or account_device[victim],
                    "ip_address": f_ip or account_ip[victim],
                    "merchant_category": None,
                    "fraud_pattern": "dormant_reactivation",
                    "is_synthetic_enrichment": True,
                }
            )

    # 3. Inject subtle real-world label ambiguity (~0.4% gray-zone dispute flips)
    # Ensures evaluation metrics reflect realistic uncertainty rather than artificial 1.0000.
    n_flip_benign = max(12, int(n_benign * 0.0025))
    flip_idx = rng.choice(len(rows), size=n_flip_benign, replace=False)
    for i in flip_idx:
        if rows[int(i)]["type"] in ("TRANSFER", "CASH_OUT"):
            rows[int(i)]["isFraud"] = 1
            rows[int(i)]["fraud_pattern"] = "disputed_unclassified"

    df = pd.DataFrame(rows + fraud_rows)
    df["timestamp_dt"] = pd.to_datetime(df["timestamp"], utc=True)
    # Keep step strictly aligned and monotonic with timestamp
    df["step"] = ((df["timestamp_dt"] - start_ts).dt.total_seconds() // 3600).astype(int) + 1
    df["step"] = df["step"].clip(lower=1, upper=n_hours)
    df = df.sort_values(["step", "timestamp_dt"]).reset_index(drop=True)
    df["transaction_id"] = [f"TXN-{100001 + i}" for i in range(len(df))]
    df = df.drop(columns=["timestamp_dt"])

    ordered_cols = [
        "transaction_id",
        "step",
        "timestamp",
        "type",
        "amount",
        "nameOrig",
        "oldbalanceOrg",
        "newbalanceOrig",
        "nameDest",
        "oldbalanceDest",
        "newbalanceDest",
        "isFraud",
        "isFlaggedFraud",
        "location",
        "device_id",
        "ip_address",
        "merchant_category",
        "fraud_pattern",
        "is_synthetic_enrichment",
    ]
    return df[ordered_cols]


def save_synthetic_dataset(
    output_path: Path,
    n_transactions: int = 12000,
    seed: int = 42,
) -> Tuple[Path, dict]:
    """Generate and persist the sample synthetic CSV with metadata summary."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_paysim(n_transactions=n_transactions, seed=seed)
    df.to_csv(output_path, index=False)
    meta = {
        "path": str(output_path),
        "rows": int(len(df)),
        "fraud_count": int(df["isFraud"].sum()),
        "fraud_rate": round(float(df["isFraud"].mean()), 5),
        "seed": seed,
        "is_synthetic_demo": True,
        "patterns": df["fraud_pattern"].dropna().value_counts().to_dict(),
    }
    return output_path, meta
