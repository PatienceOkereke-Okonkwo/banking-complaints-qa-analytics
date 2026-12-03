"""Generate SYNTHETIC digital-banking complaint tickets.

Modelled on the kind of records a bank contact centre keeps in a complaint
management system. No real customer data is used.

Usage:
    python src/generate_data.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

CHANNELS = {  # channel: share of tickets
    "Mobile App": 0.34, "Internet Banking": 0.18, "ATM": 0.17,
    "POS Terminal": 0.14, "Web Pay": 0.09, "USSD": 0.08,
}
CATEGORIES = {
    "Failed transfer - debited not credited": (0.24, 2),
    "Card blocked / declined": (0.16, 1),
    "ATM dispense error": (0.14, 5),
    "Login / OTP issue": (0.14, 1),
    "Unauthorised transaction (possible fraud)": (0.08, 7),
    "Charges dispute": (0.10, 3),
    "Account update / KYC": (0.08, 3),
    "Reversal delay": (0.06, 4),
}  # category: (share, SLA in working days)
CONTACT = {"Phone": 0.42, "Live Chat": 0.22, "Email": 0.16, "Social Media": 0.12, "Branch": 0.08}
AGENTS = [f"AGT{n:03d}" for n in range(1, 41)]


def generate(n: int = 12000, seed: int = 11, start="2023-01-01", end="2023-12-31") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cats = list(CATEGORIES)
    cat = rng.choice(cats, n, p=[CATEGORIES[c][0] for c in cats])
    sla = np.array([CATEGORIES[c][1] for c in cat])
    channel = rng.choice(list(CHANNELS), n, p=list(CHANNELS.values()))
    contact = rng.choice(list(CONTACT), n, p=list(CONTACT.values()))
    agent = rng.choice(AGENTS, n)

    days = pd.date_range(start, end, freq="D")
    opened = pd.to_datetime(rng.choice(days, n)) + pd.to_timedelta(rng.integers(8 * 60, 20 * 60, n), unit="m")

    # Resolution time: mostly within SLA, with harder categories, some channels
    # and a few weak agents running late. Month-end volume spikes slow things down.
    late_bias = (np.isin(channel, ["ATM", "Web Pay"]) * 0.8
                 + np.isin(agent, AGENTS[:5]) * 1.2
                 + (opened.day >= 25) * 0.6)
    first_contact = (sla <= 2) & (rng.random(n) < 0.35)  # fixed on the first call
    res_days = rng.gamma(2.0, sla / 6.0 + late_bias * 0.35)
    res_days = np.where(first_contact, rng.uniform(0.01, 0.15, n), res_days)
    resolved = opened + pd.to_timedelta(np.round(res_days * 24), unit="h")
    still_open = rng.random(n) < 0.03
    resolved = pd.Series(pd.to_datetime(resolved)).where(~still_open, pd.NaT)

    qa_score = np.clip(rng.normal(82, 8, n) - np.isin(agent, AGENTS[:5]) * 9, 30, 100).round()

    df = pd.DataFrame({
        "ticket_id": [f"CMP{i:06d}" for i in range(1, n + 1)],
        "opened_at": opened,
        "resolved_at": resolved,
        "channel": channel,
        "category": cat,
        "contact_method": contact,
        "agent_id": agent,
        "sla_days": sla,
        "first_contact_resolution": first_contact.astype(int),
        "qa_score": qa_score.astype(int),
    })
    # A few deliberate data-quality problems for the QA checks to find.
    bad = rng.choice(n, 25, replace=False)
    df.loc[bad[:10], "channel"] = None
    df.loc[bad[10:20], "resolved_at"] = df.loc[bad[10:20], "opened_at"] - np.timedelta64(3, "h")
    df = pd.concat([df, df.iloc[bad[20:]]], ignore_index=True)  # duplicate tickets
    return df.sort_values("opened_at").reset_index(drop=True)


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    df = generate()
    out = DATA_DIR / "complaints_synthetic.csv"
    df.to_csv(out, index=False)
    print(f"Wrote {len(df):,} synthetic tickets to {out}")
