"""Supplementary analysis 7 helper: render the supplementary output CSVs as compact Markdown tables (printed to stdout, UTF-8).
usage: python -I supplementary/s7_tables_md.py > tables.md
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

from r1_common import OUT

sys.stdout.reconfigure(encoding="utf-8")


def fmt_p(p):
    if pd.isna(p):
        return "—"
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"


def md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


t1 = pd.read_csv(OUT + "/r1_t1_wcb_within_runner.csv")
print("## T1 within-runner slopes with wild cluster bootstrap\n")
print(md(pd.DataFrame({
    "model": t1["model"], "N rows": t1["n_rows"].map("{:,}".format), "G": t1["n_cities"],
    "estimate": t1["estimate"].map("{:+.4f}".format),
    "paper 95% CI (CR1+DoF, t(G-1))": [f"{a:+.3f} to {b:+.3f}" for a, b in zip(t1["ci_paper_low"], t1["ci_paper_high"])],
    "WCR Rademacher p": t1["wcr_rademacher_p"].map(fmt_p),
    "WCR Rademacher 95% CI": [f"{a:+.3f} to {b:+.3f}" for a, b in zip(t1["wcr_rademacher_ci_low"], t1["wcr_rademacher_ci_high"])],
    "WCR Webb p": t1["wcr_webb_p"].map(fmt_p),
    "WCR Webb 95% CI": [f"{a:+.3f} to {b:+.3f}" for a, b in zip(t1["wcr_webb_ci_low"], t1["wcr_webb_ci_high"])],
})))

t2 = pd.read_csv(OUT + "/r1_t2_threshold_sweep.csv")
print("\n## T2 threshold sweep (within-runner, same model)\n")
print(md(pd.DataFrame({
    "outcome": t2["model"], "prevalence %": t2["prevalence_pct"].map("{:.2f}".format),
    "cool (<12 degC) baseline %": t2["cool_lt12_prevalence_pct"].map("{:.2f}".format),
    "slope per degC": t2["estimate"].map("{:+.3f}".format),
    "WCR Rademacher 95% CI": [f"{a:+.3f} to {b:+.3f}" for a, b in zip(t2["wcr_rademacher_ci_low"], t2["wcr_rademacher_ci_high"])],
    "WCR Webb p": t2["wcr_webb_p"].map(fmt_p),
    "relative slope (% of cool baseline per degC)": t2["relative_slope_pct_of_cool_baseline_per_degC"].map(
        lambda v: "—" if pd.isna(v) else f"{v:+.2f}"),
})))

for name, title in (("r1_t3_subgroup_wcb.csv", "T3 subgroup interactions"), ("r1_t4_fe_vs_clogit.csv", "T4 FE vs clogit"),
                    ("r1_t5_dnf_tipping.csv", "T5 DNF tipping point"),
                    ("r1_t6b_heat_cold_calendar_summary.csv", "T6 heat-cold calendar (28 lowland cities, equal weight)"),
                    ("r1_t7_natural_experiment.csv", "T7 natural experiment")):
    p = OUT + "/" + name
    if os.path.exists(p):
        d = pd.read_csv(p)
        for c in d.columns:
            if d[c].dtype.kind == "f":
                d[c] = d[c].map(lambda v: "—" if pd.isna(v) else (f"{v:.4f}" if abs(v) < 10 else f"{v:,.2f}"))
        print(f"\n## {title}\n")
        print(md(d))
