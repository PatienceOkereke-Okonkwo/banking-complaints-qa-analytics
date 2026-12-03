"""Quality assurance and SLA compliance analysis for complaint tickets.

1. Data-quality audit (missing values, duplicates, impossible dates)
2. SLA compliance by channel, category, month and agent
3. Pareto (80/20) of breach causes
4. Stratified QA audit sample for the quality team
5. One HTML report: outputs/qa_report.html

Usage:
    python src/qa_analysis.py
"""
from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "complaints_synthetic.csv"
OUT = ROOT / "outputs"


# ------------------------------------------------------------ data quality
def data_quality_audit(df: pd.DataFrame) -> pd.DataFrame:
    checks = [
        ("Duplicate ticket IDs", int(df["ticket_id"].duplicated().sum())),
        ("Missing channel", int(df["channel"].isna().sum())),
        ("Resolved before opened", int((df["resolved_at"] < df["opened_at"]).sum())),
        ("Still open (no resolution date)", int(df["resolved_at"].isna().sum())),
        ("QA score out of range 0-100", int((~df["qa_score"].between(0, 100)).sum())),
    ]
    out = pd.DataFrame(checks, columns=["Check", "Records"])
    out["Status"] = np.where(out["Records"] == 0, "PASS", "FLAG")
    return out


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates("ticket_id")
    df = df[~(df["resolved_at"] < df["opened_at"])]
    return df.assign(channel=df["channel"].fillna("Unknown"))


# ------------------------------------------------------------ SLA
def business_days_between(start: pd.Series, end: pd.Series) -> pd.Series:
    """Working days (Mon-Fri) between two timestamps; NaN if still open."""
    mask = end.notna()
    result = pd.Series(np.nan, index=start.index)
    result[mask] = np.busday_count(start[mask].values.astype("datetime64[D]"),
                                   end[mask].values.astype("datetime64[D]"))
    return result


def add_sla_fields(df: pd.DataFrame, as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    df = df.copy()
    df["working_days_to_resolve"] = business_days_between(df["opened_at"], df["resolved_at"])
    as_of = as_of or df["opened_at"].max()
    open_age = business_days_between(df["opened_at"], pd.Series(as_of, index=df.index))
    age = df["working_days_to_resolve"].fillna(open_age)
    df["sla_breached"] = (age > df["sla_days"]).astype(int)
    df["month"] = df["opened_at"].dt.to_period("M").astype(str)
    return df


def sla_table(df: pd.DataFrame, by: str) -> pd.DataFrame:
    t = df.groupby(by).agg(tickets=("ticket_id", "count"), breaches=("sla_breached", "sum"),
                           avg_qa_score=("qa_score", "mean")).reset_index()
    t["compliance_pct"] = (100 * (1 - t["breaches"] / t["tickets"])).round(1)
    t["avg_qa_score"] = t["avg_qa_score"].round(1)
    return t.sort_values("compliance_pct")


def pareto(df: pd.DataFrame) -> pd.DataFrame:
    p = df[df["sla_breached"] == 1]["category"].value_counts().rename_axis("category").reset_index(name="breaches")
    p["cumulative_pct"] = (100 * p["breaches"].cumsum() / p["breaches"].sum()).round(1)
    return p


def audit_sample(df: pd.DataFrame, per_channel: int = 10, seed: int = 1) -> pd.DataFrame:
    """Stratified random sample: same number of tickets from every channel,
    with breached tickets over-sampled (half the sample) so QA reviews the risky ones."""
    parts = []
    for _, grp in df.groupby("channel"):
        breached, ok = grp[grp["sla_breached"] == 1], grp[grp["sla_breached"] == 0]
        k = per_channel // 2
        parts.append(breached.sample(min(k, len(breached)), random_state=seed))
        parts.append(ok.sample(min(per_channel - k, len(ok)), random_state=seed))
    return pd.concat(parts)[["ticket_id", "channel", "category", "agent_id", "sla_breached", "qa_score"]]


# ------------------------------------------------------------ charts
def _img(fig) -> str:
    buf = BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def chart_monthly(df: pd.DataFrame, path: Path) -> str:
    m = sla_table(df, "month").sort_values("month")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(m["month"], m["compliance_pct"], marker="o", color="#00695c")
    ax.axhline(90, color="red", ls="--", lw=1, label="90% SLA target")
    ax.set_ylabel("% resolved within SLA")
    ax.set_title("Monthly SLA compliance (synthetic data)")
    ax.tick_params(axis="x", rotation=45)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return _img(fig)


def chart_pareto(p: pd.DataFrame, path: Path) -> str:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(p["category"], p["breaches"], color="#ef6c00")
    ax.set_ylabel("SLA breaches")
    ax.tick_params(axis="x", rotation=30)
    plt.setp(ax.get_xticklabels(), ha="right")
    ax2 = ax.twinx()
    ax2.plot(p["category"], p["cumulative_pct"], color="black", marker="o")
    ax2.axhline(80, color="grey", ls=":")
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Cumulative %")
    ax.set_title("Pareto of SLA breaches by complaint category")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return _img(fig)


# ------------------------------------------------------------ report
def run() -> dict:
    OUT.mkdir(exist_ok=True)
    raw = pd.read_csv(DATA, parse_dates=["opened_at", "resolved_at"])
    dq = data_quality_audit(raw)
    df = add_sla_fields(clean(raw))

    by_channel = sla_table(df, "channel")
    by_category = sla_table(df, "category")
    by_agent = sla_table(df, "agent_id")
    watchlist = by_agent[(by_agent["compliance_pct"] < 85) | (by_agent["avg_qa_score"] < 75)]
    p = pareto(df)
    sample = audit_sample(df)

    for name, t in {"dq_audit": dq, "sla_by_channel": by_channel, "sla_by_category": by_category,
                    "agent_watchlist": watchlist, "pareto": p, "qa_audit_sample": sample}.items():
        t.to_csv(OUT / f"{name}.csv", index=False)

    overall = 100 * (1 - df["sla_breached"].mean())
    fcr = 100 * df["first_contact_resolution"].mean()
    img_month = chart_monthly(df, OUT / "monthly_sla.png")
    img_pareto = chart_pareto(p, OUT / "pareto_breaches.png")

    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Complaints QA Report</title>
<style>body{{font-family:Arial,sans-serif;max-width:1000px;margin:auto;padding:20px;color:#222}}
table{{border-collapse:collapse;margin:10px 0}}td,th{{border:1px solid #ccc;padding:4px 8px;font-size:13px}}
th{{background:#eee}}.kpi{{display:inline-block;margin:8px 16px 8px 0;padding:12px 18px;background:#f3f3f3;border-radius:6px}}
.kpi b{{display:block;font-size:24px}}</style></head><body>
<h1>Digital Banking Complaints: QA &amp; SLA Report</h1>
<p><i>Synthetic data for demonstration. {len(df):,} tickets analysed.</i></p>
<div class="kpi">SLA compliance<b>{overall:.1f}%</b></div>
<div class="kpi">First-contact resolution<b>{fcr:.1f}%</b></div>
<div class="kpi">Agents on watchlist<b>{len(watchlist)}</b></div>
<h2>1. Data-quality audit</h2>{dq.to_html(index=False)}
<h2>2. Monthly SLA compliance</h2><img src="data:image/png;base64,{img_month}" width="100%">
<h2>3. SLA by channel</h2>{by_channel.to_html(index=False)}
<h2>4. Where breaches come from (Pareto)</h2><img src="data:image/png;base64,{img_pareto}" width="100%">
{p.to_html(index=False)}
<h2>5. Agent watchlist (compliance &lt; 85% or QA score &lt; 75)</h2>{watchlist.to_html(index=False)}
<h2>6. QA audit sample</h2><p>{len(sample)} tickets, stratified by channel, breached tickets over-sampled.
Full list in <code>qa_audit_sample.csv</code>.</p>
</body></html>"""
    (OUT / "qa_report.html").write_text(html, encoding="utf-8")
    print(f"SLA compliance {overall:.1f}% | FCR {fcr:.1f}% | watchlist agents: {len(watchlist)}")
    print(dq.to_string(index=False))
    print(f"Report: {OUT / 'qa_report.html'}")
    return {"overall": overall, "dq": dq, "watchlist": watchlist}


if __name__ == "__main__":
    run()
