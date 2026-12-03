import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from generate_data import generate  # noqa: E402
from qa_analysis import (add_sla_fields, audit_sample, business_days_between,  # noqa: E402
                         clean, data_quality_audit, pareto)


def test_business_days_skips_weekend():
    start = pd.Series(pd.to_datetime(["2023-06-02"]))  # Friday
    end = pd.Series(pd.to_datetime(["2023-06-05"]))    # Monday
    assert business_days_between(start, end).iloc[0] == 1


def test_dq_audit_finds_planted_problems():
    dq = data_quality_audit(generate(n=2000)).set_index("Check")
    assert dq.loc["Duplicate ticket IDs", "Records"] == 5
    assert dq.loc["Missing channel", "Records"] == 10
    assert dq.loc["Resolved before opened", "Records"] == 10


def test_clean_removes_bad_rows():
    df = clean(generate(n=2000))
    assert df["ticket_id"].is_unique
    assert df["channel"].notna().all()
    assert not (df["resolved_at"] < df["opened_at"]).any()


def test_sla_breach_logic():
    df = pd.DataFrame({
        "ticket_id": ["A", "B"],
        "opened_at": pd.to_datetime(["2023-06-05", "2023-06-05"]),   # Monday
        "resolved_at": pd.to_datetime(["2023-06-06", "2023-06-09"]),  # +1 and +4 working days
        "sla_days": [2, 2],
    })
    assert add_sla_fields(df)["sla_breached"].tolist() == [0, 1]


def test_pareto_ends_at_100():
    df = add_sla_fields(clean(generate(n=2000)))
    assert pareto(df)["cumulative_pct"].iloc[-1] == 100.0


def test_audit_sample_covers_every_channel():
    df = add_sla_fields(clean(generate(n=3000)))
    sample = audit_sample(df, per_channel=6)
    assert set(sample["channel"]) == set(df["channel"])
