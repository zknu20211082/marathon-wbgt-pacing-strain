"""
Step 6: Generate the five main-text analysis figures and two supplementary figures
(600-DPI PNG + Type-42 TrueType vector PDF) from the archived tables and processed files.

Output files (outputs/figures/) and their figure numbers in the submitted manuscript:
  - fig01_cohort_dynamic_wbgt                -> Fig. 2 (cohort map, diurnal WBGT escalation, METAR validation)
  - fig03_risk_curves_quantiles_breakpoints  -> Fig. 3 (dose-response curves and within-runner replication)
  - fig05_flag_calibration_reclassification  -> Fig. 4 (five-tier ladder, Green-flag escalation, decision curves)
  - fig06_policy_counterfactuals             -> Fig. 5 (start-time and wave counterfactuals)
  - fig07_cmip6_climate_playability_2050     -> Fig. 6 (CMIP6 mid-century projections)
  - fig02_medical_criterion_validation       -> ESM Fig. S1 (exploratory medical series)
  - fig04_subgroup_vulnerability             -> ESM Fig. S2 (subgroup curves)

Decimals are drawn with a raised middle dot; figures/make_journal_figures.py re-renders the
same figures with standard decimal points and lower-case panel tags for journal submission.
Natural Earth 110m land polygons are used for the cohort map; math subscripts use mathtext
(e.g. $e_a$, $G_{\\mathrm{ident}}$, $r_s$, $r_{\\mathrm{FWL}}$).
"""

import json
import os
import sys
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from matplotlib.collections import PatchCollection
from matplotlib.ticker import FuncFormatter
from scipy import stats

BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STYLE_PATH = os.path.join(BASE_DIR, "assets", "pub_stat_style.mplstyle")
if os.path.isfile(STYLE_PATH):
    plt.style.use(STYLE_PATH)

mpl.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 7.3,
    "legend.fontsize": 6.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

PROC_DIR  = os.path.join(BASE_DIR, "data", "processed")
WEATH_DIR = os.path.join(BASE_DIR, "data", "weather")
TAB_DIR   = os.path.join(BASE_DIR, "outputs", "tables")
FIG_DIR   = os.path.join(BASE_DIR, "outputs", "figures")
LAND_GEO  = os.path.join(BASE_DIR, "assets", "ne_110m_land.geojson")
os.makedirs(FIG_DIR, exist_ok=True)

PAL = {
    "focal": "#1D4ED8",
    "teal":  "#005267",
    "comp1": "#B45309",
    "comp2": "#0F766E",
    "comp3": "#6D28D9",
    "alert": "#BE123C",
    "slate": "#4B5563",
    "muted": "#9CA3AF",
    "green": "#15803D",
}

CLIMATE_COLORS = {
    "Nordic / Cool Temperate": "#0369A1",
    "Temperate Oceanic":       "#1D4ED8",
    "Humid Continental":       "#6D28D9",
    "Humid Subtropical":       "#0F766E",
    "Mediterranean / Warm":    "#B45309",
    "Highland Subtropical":    "#9333EA",
    "Tropical / Hot Arid":     "#BE123C",
}


def format_middot_number(value, decimals=2, signed=False):
    value = float(value)
    if round(value, decimals) == 0:
        value = 0.0
    spec = f"+.{decimals}f" if signed and value != 0 else f".{decimals}f"
    return format(value, spec).replace("-", "−").replace(".", "·")


def format_manuscript_count(value):
    value = int(value)
    return f"{value:,}" if abs(value) >= 10000 else str(value)


def display_pace_tier(value):
    labels = {
        "Fast (<4:45/km)": "Fast (<4:45/km)",
        "Moderate (4:45–5:30)": "Moderate (4:45 to <5:30/km)",
        "Mid-Pack (5:30–6:15)": "Mid-Pack (5:30 to <6:15/km)",
        "Slow (>6:15/km)": "Slow (≥6:15/km)",
    }
    return labels.get(value, value)


def middot_axis_tick(x, pos):
    if abs(x) < 1e-12:
        x = 0.0
    return f"{x:g}".replace("-", "−").replace(".", "·")


def apply_middot_ticks(ax, axis="both"):
    if axis in ("x", "both"):
        ax.xaxis.set_major_formatter(FuncFormatter(middot_axis_tick))
    if axis in ("y", "both"):
        ax.yaxis.set_major_formatter(FuncFormatter(middot_axis_tick))


def style_ax(ax, grid_axis="both"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#4B5563")
    ax.spines["bottom"].set_color("#4B5563")
    ax.spines["left"].set_linewidth(0.75)
    ax.spines["bottom"].set_linewidth(0.75)
    ax.set_axisbelow(True)
    ax.grid(False)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, color="#E5E7EB", linewidth=0.45, linestyle="-")


def phead(ax, tag, title, subtitle=None, y_title=1.10, y_sub=1.025):
    if subtitle:
        ax.text(0.0, y_title, f"{tag}  {title}", transform=ax.transAxes, ha="left", va="bottom",
                fontsize=8.6, fontweight="bold", color="#0F172A")
        ax.text(0.0, y_sub, subtitle, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=7.0, color="#475569")
    else:
        ax.text(0.0, 1.04, f"{tag}  {title}", transform=ax.transAxes, ha="left", va="bottom",
                fontsize=8.6, fontweight="bold", color="#0F172A")


def save_fig(fig, name):
    pdf_p = os.path.join(FIG_DIR, f"{name}.pdf")
    png_p = os.path.join(FIG_DIR, f"{name}.png")
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(png_p, dpi=600, facecolor="white", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"  Saved {name}.pdf & 600-DPI .png")


def draw_world_land(ax):
    if not os.path.exists(LAND_GEO):
        return
    geo = json.load(open(LAND_GEO, encoding="utf-8"))
    patches = []
    for feat in geo["features"]:
        geom = feat["geometry"]
        if geom["type"] == "Polygon":
            polys = [geom["coordinates"]]
        elif geom["type"] == "MultiPolygon":
            polys = geom["coordinates"]
        else:
            continue
        for poly in polys:
            ring = np.asarray(poly[0], dtype=float)
            if ring.ndim == 2 and len(ring) >= 3:
                patches.append(Polygon(ring, closed=True))
    pc = PatchCollection(patches, facecolor="#EBF0F5", edgecolor="#CBD5E1", linewidths=0.45, zorder=0.5)
    ax.add_collection(pc)
    ax.set_facecolor("#FAFCFE")


# ===========================================================================
# MAIN FIGURE 1: International Cohort Map, Dynamic vs Start WBGT & METAR
# ===========================================================================
def make_fig01():
    ed = pd.read_parquet(os.path.join(PROC_DIR, "edition_summary.parquet"))
    val = pd.read_parquet(os.path.join(WEATH_DIR, "station_validation_pairs.parquet"))
    val_tab = pd.read_csv(os.path.join(TAB_DIR, "table_weather_station_validation.csv"))
    indep_row = val_tab[val_tab["variable"].str.contains("PRIMARY Liljegren WBGT \\(100% Indep METAR-Cloud", regex=True)].iloc[0]
    tw_row    = val_tab[val_tab["variable"].str.contains("Stull Tw")].iloc[0]
    intra_row = val_tab[val_tab["variable"].str.contains("PRIMARY Intraday dWBGT .*100% Indep", regex=True)].iloc[0]

    fig = plt.figure(figsize=(7.25, 5.80))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.10, 1.0], hspace=0.46, wspace=0.40)

    # Panel A: Natural Earth 110m map of 32 international marathon cities
    axA = fig.add_subplot(gs[0, :])
    style_ax(axA, "both")
    draw_world_land(axA)
    cities = ed.groupby(["city", "climate_zone"]).agg(
        lat=("course_lat", "first"), lon=("course_lon", "first"),
        n_run=("n_recreational", "sum"), n_ed=("edition_id", "count"),
    ).reset_index()

    axA.axhline(0, color="#94A3B8", lw=0.55, ls=":", zorder=1)
    axA.axhline(23.5, color="#CBD5E1", lw=0.5, ls="--", zorder=1)
    axA.axhline(-23.5, color="#CBD5E1", lw=0.5, ls="--", zorder=1)

    markers = ["o", "s", "^", "D", "v", "P", "X"]
    for idx, (cz, col) in enumerate(CLIMATE_COLORS.items()):
        sub = cities[cities["climate_zone"] == cz]
        if len(sub) == 0:
            continue
        sizes = 20 + 145 * np.sqrt(sub["n_run"] / cities["n_run"].max())
        axA.scatter(sub["lon"], sub["lat"], s=sizes, color=col, marker=markers[idx % len(markers)],
                    alpha=0.88, edgecolors="white", linewidths=0.65, zorder=3.5, label=cz)

    label_offsets = {
        "Honolulu": (7, 4), "Mexico City": (7, -10), "Chicago": (-34, 8),
        "New York": (9, -8), "London": (-36, 7), "Berlin": (14, -10),
        "Madrid": (-30, -10), "Athens": (7, -8), "Stockholm": (8, 6),
        "Dubai": (7, 4), "Singapore": (7, 4),
        "Gold Coast": (-46, 6), "Sydney": (-34, -8), "Auckland": (-34, -10),
    }
    for _, r in cities.iterrows():
        if r["city"] in label_offsets:
            dx, dy = label_offsets[r["city"]]
            axA.annotate(
                r["city"], (r["lon"], r["lat"]), xytext=(dx, dy), textcoords="offset points",
                fontsize=6.7, color="#0F172A", fontweight="medium",
                bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.72),
                arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.45) if abs(dx) > 10 or abs(dy) > 6 else None,
                zorder=4.5,
            )

    axA.set_xlim(-170, 185)
    axA.set_ylim(-50, 72)
    apply_middot_ticks(axA, "both")
    axA.set_xlabel("Longitude (°E)")
    axA.set_ylabel("Latitude (°N)")
    axA.legend(loc="lower left", ncol=4, frameon=True, facecolor="white", framealpha=0.95,
               edgecolor="#CBD5E1", fontsize=6.5, markerscale=0.72, handletextpad=0.3, columnspacing=0.75)
    phead(axA, "A", "International Marathon Cohort Across 7 Climate Strata",
          f"{ed['city'].nunique()} cities (31 high-income, 1 upper-middle-income) · {len(ed)} editions (2005–2026) · {format_manuscript_count(ed['n_recreational'].sum())} recreational finishes",
          y_title=1.10, y_sub=1.02)

    # Panel B: Dynamic Peak WBGT vs Static Wave-1 Start WBGT
    axB = fig.add_subplot(gs[1, 0])
    style_ax(axB, "both")
    lo_w, hi_w = -2, 33
    xgrid = np.linspace(lo_w, hi_w, 50)
    axB.plot(xgrid, xgrid, color="#334155", ls="--", lw=0.95, zorder=1.5, label="Parity (Peak = Start)")
    axB.plot(xgrid, xgrid + 5.0, color="#B45309", ls=":", lw=0.9, zorder=1.5, label="+5 °C mid-race rise")
    axB.axvline(18.0, color="#BE123C", ls="-.", lw=0.85, alpha=0.72, zorder=1.2)
    axB.axhline(18.0, color="#BE123C", ls="-.", lw=0.85, alpha=0.72, zorder=1.2)
    axB.axhline(23.0, color="#991B1B", ls=":", lw=0.70, alpha=0.55, zorder=1.1)

    axB.fill_between([lo_w, 18.0], 18.0, hi_w, facecolor="#FEF2F2", alpha=0.70, zorder=0.4)
    axB.text(-0.8, 31.8, "Hidden escalation\nStart <18 °C,\nPeak ≥18 °C",
             fontsize=6.6, color="#991B1B", fontweight="bold", va="top", ha="left", zorder=4)
    axB.text(-0.8, 23.4, "23 °C", fontsize=6.6, color="#991B1B", ha="left", va="bottom", zorder=4)

    sc = axB.scatter(ed["wbgt_start_c"], ed["wbgt_dyn_peak_c"],
                     c=ed["collapse_25_rate_pct"], cmap="cividis", vmin=5, vmax=45,
                     s=21, alpha=0.88, edgecolors="#0F172A", linewidths=0.35, zorder=3)
    cb = fig.colorbar(sc, ax=axB, fraction=0.044, pad=0.02)
    cb.set_label("Edition LRPD25 (%)", fontsize=6.9)
    cb.ax.yaxis.set_major_formatter(FuncFormatter(middot_axis_tick))
    cb.ax.tick_params(labelsize=6.7)

    mean_rise = float((ed["wbgt_dyn_peak_c"] - ed["wbgt_start_c"]).mean())
    p90_rise  = float((ed["wbgt_dyn_peak_c"] - ed["wbgt_start_c"]).quantile(0.9))
    axB.text(
        0.97, 0.27,
        f"Edition mean {format_middot_number(mean_rise, 2, signed=True)} °C\n"
        f"Runner-weighted +4·96 °C\n"
        f"Edition P90 {format_middot_number(p90_rise, 2, signed=True)} °C",
        transform=axB.transAxes, ha="right", va="bottom", fontsize=6.5,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CBD5E1", alpha=0.94),
    )
    axB.set_xlim(lo_w, hi_w)
    axB.set_ylim(lo_w, hi_w)
    apply_middot_ticks(axB, "both")
    axB.set_xlabel("Static Wave-1 Start WBGT (°C)")
    axB.set_ylabel("Mean Runner Dynamic Peak WBGT (°C)")
    axB.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E1", fontsize=6.6)
    phead(axB, "B", "On-Course Warming vs. Gun-Time WBGT", "263 editions · start-flag boundaries at 18 and 23 °C")

    # Panel C: 100% Radiation-Independent Hourly METAR Validation
    axC = fig.add_subplot(gs[1, 1])
    style_ax(axC, "both")
    vsub = val[["wbgt_c_obs_indep_rad_prim", "wbgt_c"]].dropna()
    axC.plot([-2, 34], [-2, 34], color="#334155", ls="--", lw=0.95, zorder=2)
    axC.scatter(vsub["wbgt_c_obs_indep_rad_prim"], vsub["wbgt_c"], s=13, color=PAL["focal"], alpha=0.42, linewidths=0, zorder=3)
    axC.text(
        0.03, 0.97,
        f"METAR ±15 min · {int(indep_row['n_pairs'])} h · 32 cities\n"
        f"r={format_middot_number(indep_row['pearson_r'], 3)} · bias {format_middot_number(indep_row['bias_era5_minus_obs'], 2, signed=True)} °C · MAE {format_middot_number(indep_row['mae'], 2)} °C\n"
        f"Weighted κ=0·881 · Stull Tw r={format_middot_number(tw_row['pearson_r'], 3)}\n"
        f"Intraday ΔWBGT r={format_middot_number(intra_row['pearson_r'], 3)} · 111 windows",
        transform=axC.transAxes, ha="left", va="top", fontsize=6.4,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#CBD5E1", alpha=0.95),
        zorder=5,
    )
    axC.set_xlim(-2, 34)
    axC.set_ylim(-2, 34)
    apply_middot_ticks(axC, "both")
    axC.set_xlabel("Independent METAR-Cloud WBGT (°C)")
    axC.set_ylabel("ERA5 Primary Liljegren WBGT (°C)")
    phead(axC, "C", "Radiation-Independent METAR Validation", "Primary Liljegren WBGT · zero ERA5 solar sharing")

    save_fig(fig, "fig01_cohort_dynamic_wbgt")


# ===========================================================================
# APPENDIX FIGURE S1 (fig02): Exploratory Medical Series (Hypothesis-Generating Only)
# ===========================================================================
def make_fig02():
    m = pd.read_csv(os.path.join(PROC_DIR, "medical_validation_matched.csv"))
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.20, 3.65))
    fig.subplots_adjust(wspace=0.28)

    # Panel A: Full-Race EMS Hospital Transports (n=11) — MOVED TO PANEL A TO MATCH TEXT & LEGEND!
    style_ax(axA, "both")
    tr = m[(m["scope"] != "course_tents_only") & m["transports_per_1000"].notna()].copy()
    heat_tr = tr[tr["thermal_regime"] != "cold_anomaly"]
    cold_tr = tr[tr["thermal_regime"] == "cold_anomaly"]

    y_log = np.log(np.maximum(heat_tr["transports_per_1000"], 0.05))
    sl, ic, _, _, _ = stats.linregress(heat_tr["wbgt_dyn_mean_c"], y_log)
    xg = np.linspace(heat_tr["wbgt_dyn_mean_c"].min() - 0.5, heat_tr["wbgt_dyn_mean_c"].max() + 0.5, 60)
    axA.plot(xg, np.exp(ic + sl * xg), color=PAL["alert"], lw=1.4, ls="--", alpha=0.75, zorder=2)

    axA.text(
        0.03, 0.97,
        "EXPLORATORY / HYPOTHESIS-GENERATING (n=11)\n"
        r"Dynamic vs static unseparated ($\Delta r_s$=−0·209, ΔAIC +5·53)" + "\n"
        "Chi '07* Cook's D 3·83–4·17; excl. Chi '07 NS",
        transform=axA.transAxes, ha="left", va="top", fontsize=6.5, color="#7F1D1D",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#FEF2F2", edgecolor="#FECACA", alpha=0.95),
        zorder=5,
    )

    c_map = {"Boston": (PAL["focal"], "o"), "Chicago": (PAL["comp1"], "s"), "Berlin": (PAL["comp2"], "^")}
    lpos = {
        ("Chicago", 2007): (-68, 1),   ("Chicago", 2008): (-38, -11), ("Chicago", 2010): (9, 1),
        ("Chicago", 2011): (7, -6),    ("Chicago", 2012): (7, 7),     ("Chicago", 2014): (7, -8),
        ("Boston",  2019): (-36, 7),   ("Boston",  2021): (7, -2),    ("Boston",  2024): (-40, 2),
        ("Berlin",  2023): (-35, 5),   ("Berlin",  2025): (7, -3),
    }
    for c, grp in heat_tr.groupby("city"):
        col, mk = c_map.get(c, (PAL["slate"], "o"))
        for _, r in grp.iterrows():
            yr = int(r["year"])
            is_chi07 = (r["city"] == "Chicago" and yr == 2007)
            if is_chi07:
                axA.scatter([r["wbgt_dyn_mean_c"]], [r["transports_per_1000"]],
                            facecolors="#FEF3C7", edgecolors="#B45309", marker="s", s=58, linewidths=1.4, zorder=4.5)
            else:
                axA.scatter([r["wbgt_dyn_mean_c"]], [r["transports_per_1000"]],
                            color=col, marker=mk, s=44, edgecolors="white", linewidths=0.7, zorder=4)
            tag = "Chi '07* (halted)" if is_chi07 else f"{r['city'][:3]} '{str(yr)[2:]}"
            dx, dy = lpos.get((r["city"], yr), (5, 4))
            axA.annotate(tag, (r["wbgt_dyn_mean_c"], r["transports_per_1000"]),
                         xytext=(dx, dy), textcoords="offset points", fontsize=6.6,
                         color="#92400E" if is_chi07 else "#1E293B",
                         fontweight="bold" if is_chi07 else "normal", zorder=4.8)

    if len(cold_tr) > 0:
        axA.scatter(cold_tr["wbgt_dyn_mean_c"], cold_tr["transports_per_1000"],
                    facecolors="white", edgecolors=PAL["focal"], marker="D", s=46, linewidths=1.3, zorder=4)
        for _, r in cold_tr.iterrows():
            axA.annotate("Bos '18\n(cold ctrl)", (r["wbgt_dyn_mean_c"], r["transports_per_1000"]),
                         xytext=(7, -10), textcoords="offset points", fontsize=6.6, color=PAL["focal"])

    leg_a = [
        Line2D([0], [0], color="none", marker="o", markerfacecolor=PAL["focal"], markeredgecolor="white", markersize=6, label="Boston"),
        Line2D([0], [0], color="none", marker="s", markerfacecolor=PAL["comp1"], markeredgecolor="white", markersize=6, label="Chicago"),
        Line2D([0], [0], color="none", marker="^", markerfacecolor=PAL["comp2"], markeredgecolor="white", markersize=6, label="Berlin"),
        Line2D([0], [0], color="none", marker="D", markerfacecolor="white", markeredgecolor=PAL["focal"], markersize=5.5, label="Bos '18 (freeze)"),
    ]
    axA.axvline(18.0, color="#64748B", ls=":", lw=0.85, zorder=1.2)
    axA.set_xlim(4.5, 29.8)
    axA.set_ylim(-0.3, 7.0)
    apply_middot_ticks(axA, "both")
    axA.set_xlabel("Edition Dynamic Mean WBGT (°C)")
    axA.set_ylabel("Full-Race EMS Transports (per 1000 participants)")
    axA.legend(handles=leg_a, loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.6)
    phead(axA, "A", "Exploratory Full-Race EMS Transports", "Scope-harmonised (n=11); course-only Chicago '15–'18 excluded")

    # Panel B: Strictly Descriptive All-Tents Encounters (n=7) — NO POOLED REGRESSION LINE!
    style_ax(axB, "both")
    at = m[(m["scope"] == "all_tents") & m["encounters_per_1000"].notna()].copy()
    heat_at = at[at["thermal_regime"] != "cold_anomaly"]
    cold_at = at[at["thermal_regime"] == "cold_anomaly"]

    axB.axhspan(70, 118, facecolor="#EFF6FF", alpha=0.55, zorder=0.5)
    axB.axhspan(10, 30, facecolor="#F0FDFA", alpha=0.65, zorder=0.5)
    axB.text(10.2, 126.5, "Boston broad tent interactions (77–112 / 1000)", fontsize=6.6, color="#1E3A8A", fontweight="bold", va="top")
    axB.text(10.2, 32.5, "Berlin / Chicago formal (16–25 / 1000)", fontsize=6.6, color="#115E59", fontweight="bold", va="bottom")

    axB.text(
        0.97, 0.45,
        "Strictly descriptive (n=7)\nUnharmonised definitions\nCity-FE null (p=0·08–0·32)\nNo pooled regression fitted",
        transform=axB.transAxes, ha="right", va="center", fontsize=6.6, color="#334155",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#CBD5E1", alpha=0.95),
        zorder=5,
    )

    city_styles = {"Boston": (PAL["focal"], "o"), "Berlin": (PAL["comp2"], "^"), "Chicago": (PAL["comp1"], "s")}
    offs_b = {
        ("Boston", 2024): (-36, -6), ("Boston", 2019): (6, -6), ("Boston", 2021): (-28, 6),
        ("Berlin", 2023): (5, -9), ("Berlin", 2024): (5, -4), ("Berlin", 2025): (-12, -13),
        ("Chicago", 2014): (6, -3),
    }
    for c, grp in heat_at.groupby("city"):
        col, mk = city_styles.get(c, (PAL["comp3"], "D"))
        axB.scatter(grp["collapse_25_rate_pct"], grp["encounters_per_1000"], color=col, marker=mk,
                    s=46, edgecolors="white", linewidths=0.7, zorder=4, label=c)
        for _, r in grp.iterrows():
            yr = int(r["year"])
            axB.annotate(f"{r['city'][:3]} '{str(yr)[2:]}", (r["collapse_25_rate_pct"], r["encounters_per_1000"]),
                         xytext=offs_b.get((r["city"], yr), (5, 4)), textcoords="offset points", fontsize=6.6, color="#1E293B")
    if len(cold_at) > 0:
        axB.scatter(cold_at["collapse_25_rate_pct"], cold_at["encounters_per_1000"],
                    facecolors="white", edgecolors=PAL["focal"], marker="D", s=46, linewidths=1.3, zorder=4,
                    label="Bos '18 (freeze)")
        for _, r in cold_at.iterrows():
            axB.annotate("Bos '18\n(hypothermia)", (r["collapse_25_rate_pct"], r["encounters_per_1000"]),
                         xytext=(7, 2), textcoords="offset points", fontsize=6.6, color=PAL["focal"])

    axB.set_ylim(0, 130)
    axB.set_xlim(9.5, 30.5)
    apply_middot_ticks(axB, "both")
    axB.set_xlabel("Edition LRPD25 Rate (>25% pace drop, %)")
    axB.set_ylabel("All-Tent Encounters (per 1000 participants)")
    phead(axB, "B", "Descriptive All-Tent Encounters", "Unharmonised cross-city scope (n=7); no pooled trend")

    save_fig(fig, "fig02_medical_criterion_validation")


# ===========================================================================
# MAIN FIGURE 2 (fig03): Dose-Response, Tail Dispersion & Within-Runner FE
# ===========================================================================
def make_fig03():
    crv = pd.read_parquet(os.path.join(PROC_DIR, "risk_curves_for_plotting.parquet"))
    bp  = pd.read_csv(os.path.join(TAB_DIR, "table4_breakpoints_and_subgroups.csv"))
    fe  = pd.read_csv(os.path.join(TAB_DIR, "table4b_within_runner_fe.csv"))
    ed  = pd.read_parquet(os.path.join(PROC_DIR, "edition_summary.parquet"))

    fe_sc = fe[(fe["model"] == "Runner x City FE Linear (Same Course)") & (fe["outcome"] == "lrpd25_pct")].iloc[0]
    fe_nh = fe[(fe["model"] == "Runner x City FE Linear (Excl. Halted)") & (fe["outcome"] == "lrpd25_pct")].iloc[0]
    fe_cl = fe[fe["model"].str.startswith("Conditional Logit FE Linear (All")].iloc[0]
    bp_o  = bp[bp["stratum"].str.contains("RE-Weighted")].iloc[0]

    fig, axes = plt.subplots(1, 3, figsize=(7.55, 3.28))
    fig.subplots_adjust(wspace=0.41)

    # Panel A: Marginal-Standardised Pacing-Strain Risk + Sparse Tail + Rug + Hinge CI
    ax = axes[0]
    style_ax(ax, "both")
    ax.axvspan(24.0, 27.5, facecolor="#F1F5F9", alpha=0.85, zorder=0.4)
    ax.axvline(14.0, color=PAL["comp2"], ls=":", lw=0.85, zorder=1.2)
    ax.axvline(18.0, color="#B45309", ls="--", lw=0.85, zorder=1.2)
    ax.axvline(23.0, color=PAL["alert"], ls="--", lw=0.85, zorder=1.2)
    ax.scatter(ed["wbgt_dyn_mean_c"], ed["collapse_25_rate_pct"], s=8, color="#94A3B8", alpha=0.35, linewidths=0, zorder=1.8)

    # Edition exposure rug at bottom
    ax.plot(ed["wbgt_dyn_mean_c"], np.full(len(ed), 0.8), "|", color="#64748B", markersize=3.2, alpha=0.45, zorder=2.0)

    ax.fill_between(crv["wbgt_c"], crv["collapse25_ci_low"], crv["collapse25_ci_high"], color=PAL["focal"], alpha=0.18, zorder=2.5)
    ax.plot(crv["wbgt_c"], crv["collapse25_pct"], color=PAL["focal"], lw=1.8, ls="-", zorder=3.5, label="LRPD25 (>25%)")
    ax.fill_between(crv["wbgt_c"], crv["collapse35_ci_low"], crv["collapse35_ci_high"], color=PAL["alert"], alpha=0.15, zorder=2.5)
    ax.plot(crv["wbgt_c"], crv["collapse35_pct"], color=PAL["alert"], lw=1.5, ls="--", zorder=3.5, label="LRPD35 (>35%)")

    # Wide hinge 95% CI bar showing no single threshold discontinuity
    ax.hlines(4.6, 8.92, 22.36, color="#475569", lw=1.3, zorder=3.6)
    ax.plot([16.04], [4.6], marker="o", markersize=3.2, color="#0F172A", zorder=3.7)

    ax.text(
        0.03, 0.77,
        "Graded rise\n"
        f"sup-F p={format_middot_number(bp_o['sup_f_p_vs_linear'], 3)}\n"
        "Hinge 95% CI 8·9–22·4 °C",
        transform=ax.transAxes, ha="left", va="top", fontsize=6.5, color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CBD5E1", alpha=0.94), zorder=5,
    )
    ax.text(24.1, 52.8, "Sparse\n≥24 °C", fontsize=6.5, color="#64748B", ha="left", va="top")
    ax.text(14.2, 6.5, "14°", fontsize=6.6, color=PAL["comp2"])
    ax.text(18.2, 6.5, "18°", fontsize=6.6, color="#B45309")
    ax.text(23.1, 6.5, "23°", fontsize=6.6, color=PAL["alert"])
    ax.set_xlim(4.5, 27.5)
    ax.set_ylim(0, 54)
    apply_middot_ticks(ax, "both")
    ax.set_xlabel("Dynamic Mean WBGT (°C)")
    ax.set_ylabel("Late-Race Pace Decline (%)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=6.6)
    phead(ax, "A", "Standardised LRPD25 & LRPD35", "32-city clustered 95% CIs · 263 editions")

    # Panel B: City-FE Tail Quantiles + Individual Variance Callout
    ax = axes[1]
    style_ax(ax, "both")
    ax.axhline(0, color="#334155", ls="--", lw=0.8, zorder=1.2)
    ax.axvline(18.0, color="#B45309", ls="--", lw=0.8, alpha=0.72, zorder=1.2)
    ax.fill_between(crv["wbgt_c"], crv["excess_fade_q50_pct"], crv["excess_fade_q90_pct"],
                    color="#FEF3C7", alpha=0.45, zorder=1.6)
    ax.plot(crv["wbgt_c"], crv["excess_fade_q95_pct"], color=PAL["alert"], lw=1.6, ls="-.", zorder=3.5, label="95th pct (Tail)")
    ax.plot(crv["wbgt_c"], crv["excess_fade_q90_pct"], color=PAL["comp1"], lw=1.55, ls="--", zorder=3.5, label="90th pct (Tail)")
    ax.fill_between(crv["wbgt_c"], crv["excess_fade_ci_low"], crv["excess_fade_ci_high"], color=PAL["focal"], alpha=0.20, zorder=2.5)
    ax.plot(crv["wbgt_c"], crv["excess_fade_mean_pct"], color=PAL["focal"], lw=1.7, ls="-", zorder=3.5, label="Mean (OLS)")
    ax.plot(crv["wbgt_c"], crv["excess_fade_q50_pct"], color=PAL["comp2"], lw=1.35, ls=":", zorder=3.5, label="50th pct (Med)")

    ax.text(
        0.97, 0.04,
        "Individual slowdown R²\n"
        "External 0·028 · internal 0·049\n"
        "Late-race decline P10–P90\n"
        "span 33–52 pp",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=6.4, color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CBD5E1", alpha=0.95), zorder=5,
    )
    ax.set_xlim(4.5, 27.5)
    ax.set_ylim(-4.5, 39)
    apply_middot_ticks(ax, "both")
    ax.set_xlabel("Dynamic Mean WBGT (°C)")
    ax.set_ylabel("City-adjusted excess slowdown (pp)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.93, edgecolor="#CBD5E1", fontsize=6.6)
    phead(ax, "B", "Tail Slowdown & Dispersion", "24 cool-reference cities (P50 / P90 / P95)")

    # Panel C: Within-Runner Longitudinal Replication (zero 'Causal')
    ax = axes[2]
    style_ax(ax, "both")
    ax.axhline(0, color="#334155", ls="--", lw=0.8, zorder=1.2)
    ax.axvline(18.0, color="#B45309", ls="--", lw=0.8, alpha=0.72, zorder=1.2)
    ax.fill_between(crv["wbgt_c"], crv["within_runner_fade_low"], crv["within_runner_fade_high"], color=PAL["comp3"], alpha=0.18, zorder=2.5)
    ax.plot(crv["wbgt_c"], crv["within_runner_fade_pct"], color=PAL["comp3"], lw=1.75, ls="-", zorder=3.5, label="2nd-half fade (%)")
    ax.fill_between(crv["wbgt_c"], crv["within_runner_time_low"], crv["within_runner_time_high"], color=PAL["comp2"], alpha=0.18, zorder=2.5)
    ax.plot(crv["wbgt_c"], crv["within_runner_time_pct"], color=PAL["comp2"], lw=1.6, ls="--", zorder=3.5, label="Total time (%)")
    ax.text(
        0.97, 0.03,
        f"Same-city FE {format_middot_number(fe_sc['estimate'], 2, signed=True)} pp/°C\n"
        f"Excluding halted {format_middot_number(fe_nh['estimate'], 2, signed=True)}\n"
        f"Fixed 4 h +1·56\n"
        f"Conditional logit OR {format_middot_number(fe_cl['estimate'], 2)}/°C",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=6.4, color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CBD5E1", alpha=0.95), zorder=5,
    )
    ax.set_xlim(4.5, 27.5)
    ax.set_ylim(-5.5, 23.0)
    apply_middot_ticks(ax, "both")
    ax.set_xlabel("Dynamic Mean WBGT (°C)")
    ax.set_ylabel("Strict LOO Change vs. Cool (%)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.93, edgecolor="#CBD5E1", fontsize=6.6)
    phead(ax, "C", "Within-Runner Replication", "481,002 runner × city groups · LOO reference")

    save_fig(fig, "fig03_risk_curves_quantiles_breakpoints")


# ===========================================================================
# APPENDIX FIGURE S2 (fig04): Subgroup Vulnerability & Descriptive RRs
# ===========================================================================
def make_fig04():
    sc = pd.read_parquet(os.path.join(PROC_DIR, "subgroup_curves_for_plotting.parquet"))
    bp = pd.read_csv(os.path.join(TAB_DIR, "table4_breakpoints_and_subgroups.csv"))

    fig = plt.figure(figsize=(7.25, 4.50))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.0, 1.32], wspace=0.58)

    # Panel A: Ability Tier Escalation + Sparse Tier 5 Shading
    axA = fig.add_subplot(gs[0, 0])
    style_ax(axA, "both")
    axA.axvspan(24.0, 27.5, facecolor="#F1F5F9", alpha=0.88, zorder=0.4)
    axA.axvline(18.0, color="#B45309", ls="--", lw=0.85, alpha=0.75, zorder=1.2)
    tiers = [
        ("Fast (<4:45/km)",       PAL["comp2"], "-",  "o"),
        ("Moderate (4:45–5:30)",  PAL["focal"], "--", "s"),
        ("Mid-Pack (5:30–6:15)",  PAL["comp1"], "-.", "^"),
        ("Slow (>6:15/km)",       PAL["alert"], ":",  "D"),
    ]
    sub_ab = sc[sc["stratum_group"] == "Ability Tier"]
    for t_name, col, ls, mk in tiers:
        g = sub_ab[sub_ab["stratum"] == t_name].sort_values("wbgt_mid")
        if len(g) == 0:
            continue
        axA.plot(g["wbgt_mid"], g["collapse25_pct"], color=col, ls=ls, lw=1.65, marker=mk,
                 markersize=3.8, markeredgecolor="white", markeredgewidth=0.4, zorder=3.5, label=display_pace_tier(t_name))

    axA.text(24.15, 11.5, "Sparse\nTier 5\n(4 cities)", fontsize=6.6, color="#64748B", ha="left", va="bottom", zorder=4)
    axA.set_xlim(4.5, 27.8)
    axA.set_ylim(8, 70)
    apply_middot_ticks(axA, "both")
    axA.set_xlabel("Dynamic Mean WBGT (°C)")
    axA.set_ylabel("Late-Race Pace Decline >25% (LRPD25, %)")
    axA.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.4)
    phead(axA, "A", "LRPD25 Across Pace Groups", "Slower recreational groups carry highest absolute burden")

    # Panel B: Descriptive Unadjusted Subgroup RRs (with rendered italic $e_a$ and FWL callout)
    axB = fig.add_subplot(gs[0, 1])
    sub_bp = bp[(bp["stratum_group"] != "Overall") & bp["rr_warm_vs_cool"].notna() & (bp["stratum"] != "Unknown")].copy()
    grp_order = ["Ability Tier", "Sex", "Age Band", "Vapor Pressure Stratum", "Climate Zone"]
    ordered_rows = []
    for g in grp_order:
        for _, r in sub_bp[sub_bp["stratum_group"] == g].iterrows():
            ordered_rows.append(r)
    f_df = pd.DataFrame(ordered_rows).reset_index(drop=True)
    y_pos = np.arange(len(f_df))[::-1]

    style_ax(axB, "x")
    for i, yp in enumerate(y_pos):
        if i % 2 == 0:
            axB.axhspan(yp - 0.45, yp + 0.45, facecolor="#F8FAFC", edgecolor="none", zorder=0)
    axB.axvline(1.0, color="#334155", ls="--", lw=0.95, zorder=1.2)
    grp_colors = {
        "Ability Tier": PAL["focal"], "Sex": PAL["comp3"], "Age Band": PAL["comp2"],
        "Vapor Pressure Stratum": PAL["comp1"], "Climate Zone": PAL["alert"],
    }
    grp_markers = {"Ability Tier": "o", "Sex": "s", "Age Band": "^", "Vapor Pressure Stratum": "D", "Climate Zone": "P"}

    warm_col = "lrpd25_warm_ge18_pct" if "lrpd25_warm_ge18_pct" in f_df.columns else "collapse_warm_ge18_pct"
    for yp, (_, r) in zip(y_pos, f_df.iterrows()):
        g = r["stratum_group"]
        rr = float(r["rr_warm_vs_cool"])
        col, mk = grp_colors.get(g, PAL["slate"]), grp_markers.get(g, "o")
        axB.plot([1.0, rr], [yp, yp], color=col, lw=1.35, alpha=0.65, zorder=2.5)
        axB.scatter([rr], [yp], color=col, marker=mk, s=30, edgecolors="white", linewidths=0.5, zorder=4)
        axB.text(rr + 0.06, yp, f"{format_middot_number(rr, 2)}×  ({format_middot_number(r[warm_col], 1)}%)",
                 va="center", ha="left", fontsize=6.6, color="#0F172A")

    prev_g = None
    for yp, (_, r) in zip(y_pos, f_df.iterrows()):
        if prev_g is not None and r["stratum_group"] != prev_g:
            axB.axhline(yp + 0.5, color="#CBD5E1", lw=0.6, ls="-", zorder=1)
        prev_g = r["stratum_group"]

    def clean_lbl(s):
        s = display_pace_tier(s)
        return (
            s.replace("Lower e_a (<1.6 kPa, Td<14°C)", "Lower vapour pressure (<1·6 kPa)")
             .replace("High e_a (≥1.6 kPa, Td≥14°C)", "Higher vapour pressure (≥1·6 kPa)")
        )

    axB.set_yticks(y_pos)
    axB.set_yticklabels([clean_lbl(s) for s in f_df["stratum"].tolist()], fontsize=6.7)
    xmax = max(3.95, float(f_df["rr_warm_vs_cool"].max()) + 1.15)
    axB.set_xlim(0.85, xmax)
    axB.set_ylim(-0.6, len(f_df) - 0.4)
    apply_middot_ticks(axB, "x")
    axB.text(0.985, 0.54, "FWL collinearity\nr=0·868 overall\nr=0·836 excluding halted",
             transform=axB.transAxes, ha="right", va="center", fontsize=6.4, color="#334155",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CBD5E1", alpha=0.95), zorder=5)
    axB.set_xlabel("Unadjusted LRPD25 Relative Risk: Warm (≥18 °C) vs. Cool (<12 °C)")
    phead(axB, "B", "Descriptive Subgroup Relative Risk", "Crude relative risks and warm-stratum rates · interactions in table S14")

    save_fig(fig, "fig04_subgroup_vulnerability")


# ===========================================================================
# MAIN FIGURE 3 (fig05): 5-Tier Ladder, Hidden Escalation & Edition-Level DCA
# ===========================================================================
def make_fig05():
    fl  = pd.read_csv(os.path.join(TAB_DIR, "table5_flag_calibration_reclassification.csv"))
    t5d = pd.read_csv(os.path.join(TAB_DIR, "table5d_city_adjusted_tiers.csv"))
    rc  = pd.read_csv(os.path.join(TAB_DIR, "table5b_hidden_flag_escalation.csv"))
    nri = pd.read_csv(os.path.join(TAB_DIR, "table5c_flag_nri_and_decision_curve.csv"))
    dca = pd.read_csv(os.path.join(TAB_DIR, "table5f_edition_level_dca.csv"))

    fig = plt.figure(figsize=(7.25, 5.75))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.15, 0.92], width_ratios=[1.22, 1.0], hspace=0.48, wspace=0.33)

    # Panel A: ACSM Start vs 5-Tier Dynamic Pacing-Strain Ladder
    axA = fig.add_subplot(gs[0, 0])
    style_ax(axA, "x")
    cur = fl[fl["scheme"] == "Current ACSM (Static Wave-1 Start WBGT)"].copy()
    prp = fl[fl["scheme"].str.startswith("Proposed 5-Tier Dynamic Mean WBGT (Raw Pooled")].copy()
    adj = t5d[t5d["scheme"].str.startswith("Proposed 5-Tier Dynamic Mean WBGT")].set_index("tier")
    comb = pd.concat([cur, prp], ignore_index=True)
    y_pos = np.arange(len(comb))[::-1]

    for i, yp in enumerate(y_pos):
        if i % 2 == 0:
            axA.axhspan(yp - 0.45, yp + 0.45, facecolor="#F8FAFC", edgecolor="none", zorder=0)
    axA.axhline(len(prp) - 0.5, color="#94A3B8", lw=0.85, ls="--", zorder=1.2)

    t3_idx = comb.index[(comb["scheme"].str.startswith("Proposed")) & (comb["category"].str.contains("Tier 3"))].tolist()
    t4_idx = comb.index[(comb["scheme"].str.startswith("Proposed")) & (comb["category"].str.contains("Tier 4"))].tolist()
    if t3_idx and t4_idx:
        y_t3, y_t4 = y_pos[t3_idx[0]], y_pos[t4_idx[0]]
        axA.axhspan(min(y_t3, y_t4) - 0.44, max(y_t3, y_t4) + 0.44, facecolor="#FFFBEB", edgecolor="#F59E0B",
                    linewidth=0.70, linestyle=":", alpha=0.88, zorder=0.5)

    # Ratio to the lowest category of the same scheme, computed from the stored percentages rather than from the
    # 3-dp rr_vs_lowest column, so that the 2-dp label is not double-rounded (e.g. 1.2558 -> 1.26, not 1.255 -> 1.25).
    base_lrpd = comb[comb["rr_vs_lowest"] == 1.0].set_index("scheme")["lrpd25_pct"].astype(float)
    for yp, (_, r) in zip(y_pos, comb.iterrows()):
        is_prop = r["scheme"].startswith("Proposed")
        col = PAL["focal"] if is_prop else PAL["comp1"]
        mk  = "o" if is_prop else "s"
        val = float(r["lrpd25_pct"])
        rr_label = val / base_lrpd[r["scheme"]]
        axA.plot([0, val], [yp, yp], color=col, lw=2.2, alpha=0.55, zorder=2.5)
        axA.scatter([val], [yp], color=col, marker=mk, s=34, edgecolors="white", linewidths=0.6, zorder=4)
        if is_prop and r["category"] in adj.index and pd.notna(adj.loc[r["category"], "model_extrap_marg_lrpd25_pct"]):
            val_adj = float(adj.loc[r["category"], "model_extrap_marg_lrpd25_pct"])
            axA.scatter([val_adj], [yp], facecolors="white", edgecolors=PAL["comp2"], marker="D", s=24, linewidths=1.0, zorder=4.5)
            txt_x = max(val, val_adj) + 2.0
        else:
            txt_x = val + 2.0
        axA.text(txt_x, yp, f"{format_middot_number(val, 1)}% ({format_middot_number(rr_label, 2)}× | {format_middot_number(r['share_pct'], 1)}%)",
                 va="center", ha="left", fontsize=6.5, color="#0F172A")

    if t3_idx and t4_idx:
        p34_col = "wald_p_geff_cons" if "wald_p_geff_cons" in adj.columns else "wald_p_vs_prev_tier"
        p34 = float(adj.loc["Tier 4 High Risk (21–24°C)", p34_col]) if "Tier 4 High Risk (21–24°C)" in adj.index else 0.700
        xmax_a = float(comb["lrpd25_pct"].max()) + 56.0
        axA.text(xmax_a - 1.2, 0.5 * (y_t3 + y_t4), f"18 to <24 °C\nTier 4 vs 3\np={format_middot_number(p34, 3)}",
                 va="center", ha="right", fontsize=6.5, color="#92400E", fontweight="bold")
    else:
        xmax_a = float(comb["lrpd25_pct"].max()) + 44.0

    def clean_tier_lbl(c):
        tier_map = {
            "Green (<18°C)": "Green (<18 °C)",
            "Yellow (18–23°C)": "Yellow (18 to <23 °C)",
            "Red (23–28°C)": "Red (23 to <28 °C)",
            "Black (>28°C)": "Black (≥28 °C)",
            "Tier 1 Green (<14°C)": "Tier 1 (<14 °C)",
            "Tier 1 (<14°C)": "Tier 1 (<14 °C)",
            "Tier 2 Caution (14–18°C)": "Tier 2 (14 to <18 °C)",
            "Tier 2 (14–18°C)": "Tier 2 (14 to <18 °C)",
            "Tier 3 Warning (18–21°C)": "Tier 3 (18 to <21 °C)",
            "Tier 3 (18–21°C)": "Tier 3 (18 to <21 °C)",
            "Tier 4 High Risk (21–24°C)": "Tier 4 (21 to <24 °C)",
            "Tier 4 (21–24°C)": "Tier 4 (21 to <24 °C)",
            "Tier 5 Extreme (≥24°C)": "Tier 5* (≥24 °C)",
            "Tier 5 (≥24°C)": "Tier 5* (≥24 °C)",
        }
        return tier_map.get(c, c.replace("°C", " °C").replace("  °C", " °C"))

    axA.set_yticks(y_pos)
    axA.set_yticklabels([clean_tier_lbl(c) for c in comb["category"]], fontsize=6.7)
    axA.set_xlim(0, xmax_a)
    axA.set_ylim(-0.6, len(comb) + 0.52)
    apply_middot_ticks(axA, "x")
    axA.set_xlabel("Late-Race Pace Decline >25% (LRPD25, %)")
    leg_handles = [
        Line2D([0], [0], color=PAL["comp1"], marker="s", lw=2.0, markersize=4.5, label="Start Flag"),
        Line2D([0], [0], color=PAL["focal"], marker="o", lw=2.0, markersize=4.5, label="Dynamic (Raw)"),
        Line2D([0], [0], color="none", marker="D", markerfacecolor="white", markeredgecolor=PAL["comp2"], markersize=4.3, label="City-FE Std."),
    ]
    axA.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.48, 1.04),
               ncol=3, frameon=False, fontsize=6.6, handletextpad=0.25, columnspacing=0.55)
    phead(axA, "A", "5-Tier Dynamic Pacing-Strain Ladder",
          r"*Tier 5 exploratory · 7 editions · $G_{\mathrm{ident}}=4/3$")

    # Panel B: Hidden Mid-Race Escalation & Headline Matched-Rate 30.6% NRI
    axB = fig.add_subplot(gs[0, 1])
    style_ax(axB, "y")
    rc_w1 = rc[(rc["start_basis"].str.startswith("Wave-1")) & (rc["flag_start"] == "Green (<18°C)") & (rc["n_runners"] >= 100)].copy()
    order_f = ["Green (<18°C)", "Yellow (18–23°C)", "Red (23–28°C)"]
    rc_w1["flag_dyn_peak"] = pd.Categorical(rc_w1["flag_dyn_peak"], categories=order_f, ordered=True)
    rc_w1 = rc_w1.sort_values("flag_dyn_peak").dropna(subset=["flag_dyn_peak"])

    x = np.arange(len(rc_w1))
    cols = [PAL["green"], "#D97706", PAL["alert"]][:len(rc_w1)]
    axB.bar(x, rc_w1["lrpd25_pct"], width=0.50, color=cols, alpha=0.88, edgecolor="#0F172A", linewidth=0.65, zorder=3)
    for xi, (_, r) in zip(x, rc_w1.iterrows()):
        axB.text(xi, r["lrpd25_pct"] + 0.9,
                 f"{format_middot_number(r['lrpd25_pct'], 2)}%\n"
                 f"({format_middot_number(r['pct_within_start_flag'], 2)}% of\n"
                 "Green starts)",
                 ha="center", va="bottom", fontsize=6.4, color="#0F172A", fontweight="medium")

    axB.text(
        0.03, 0.97,
        "Matched alert rate 30·6% · full cohort\n"
        "Dynamic mean ≥16·8 °C vs start ≥12·9 °C\n"
        "NRI +5·69% [2·26, 9·02] · Holm p=0·022\n"
        "Fixed 4 h escalation 29·56%",
        transform=axB.transAxes, ha="left", va="top", fontsize=6.3, color="#1E3A8A",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#EFF6FF", edgecolor="#BFDBFE", lw=0.7),
        zorder=5,
    )
    axB.set_xticks(x)
    axB.set_xticklabels(["Green\n(<18 °C)", "Yellow\n(18 to <23 °C)", "Red\n(23 to <28 °C)"], fontsize=6.6)
    axB.set_ylim(0, 69)
    apply_middot_ticks(axB, "y")
    axB.set_xlabel("Projected on-course peak WBGT category")
    axB.set_ylabel("LRPD25 among Green-flag starts (%)")
    phead(axB, "B", "Hidden Escalation & Matched NRI", "30·3% of 4,672,000 Green-flag finishes escalated")

    # Panel C: Fold-Calibrated External LCO Edition-Level Decision Curve Analysis
    axC = fig.add_subplot(gs[1, :])
    style_ax(axC, "both")
    dsub = dca[dca["threshold_pt"] <= 0.40].copy()
    pt = dsub["threshold_pt"]
    axC.axhline(0.0, color="#64748B", ls=":", lw=0.85, zorder=1.2, label="Alert none")
    axC.plot(pt, dsub["nb_treat_all"], color="#94A3B8", ls="--", lw=1.25, zorder=2.0, label="Alert all editions")
    axC.plot(pt, dsub["nb_cal_oof_static_lgb_at_pt"], color=PAL["comp1"], ls="-.", lw=1.55, marker="s", markersize=3.8, zorder=3.0, label="Static-start LightGBM")
    axC.plot(pt, dsub["nb_cal_oof_prerace_lgb_at_pt"], color=PAL["comp2"], ls="-", lw=2.0, marker="D", markersize=4.0, zorder=3.8, label="Four-feature static suite")
    axC.plot(pt, dsub["nb_cal_oof_dyn_lgb_at_pt"], color=PAL["focal"], ls=":", lw=1.8, marker="o", markersize=4.0, zorder=4.0, label="Dynamic WBGT LightGBM")
    axC.fill_between(pt, dsub["nb_cal_oof_static_lgb_at_pt"], dsub["nb_cal_oof_dyn_lgb_at_pt"],
                     where=(dsub["nb_cal_oof_dyn_lgb_at_pt"] >= dsub["nb_cal_oof_static_lgb_at_pt"]),
                     color=PAL["focal"], alpha=0.11, zorder=1.5)

    axC.text(
        0.985, 0.93,
        "Dynamic minus static suite ΔR² −0·010 (raw p=0·430, Holm p=0·860)\n"
        r"At $p_t$=0·20, dynamic minus static-start ΔNB +0·071 [0·022, 0·126]",
        transform=axC.transAxes, ha="right", va="top", fontsize=6.5, color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#CBD5E1", alpha=0.95), zorder=5,
    )
    axC.set_xlim(0.04, 0.41)
    axC.set_ylim(-0.06, 0.23)
    apply_middot_ticks(axC, "both")
    axC.set_xlabel("Edition Alert Threshold Probability (High-Strain Edition Defined as LRPD25 ≥30%)")
    axC.set_ylabel("Fold-Calibrated Net Benefit")
    axC.legend(loc="lower left", ncol=3, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.6, columnspacing=0.9)
    phead(axC, "C", "External leave-city-out edition-level decision curves",
          "High-strain edition defined as LRPD25 ≥30% · retrospective validation")

    save_fig(fig, "fig05_flag_calibration_reclassification")


# ===========================================================================
# MAIN FIGURE 4 (fig06): Conditional Counterfactual Policy Simulations
# ===========================================================================
def make_fig06():
    psum_all = pd.read_csv(os.path.join(TAB_DIR, "table6_policy_counterfactual_summary.csv"))
    psum = psum_all[~psum_all["scenario"].str.startswith("Behavioral Sensitivity:")].reset_index(drop=True)
    pwav = pd.read_csv(os.path.join(TAB_DIR, "table6c_policy_by_ability_wave.csv"))
    pben = pd.read_csv(os.path.join(TAB_DIR, "table6b_policy_by_benchmark_editions.csv"))

    fig = plt.figure(figsize=(7.25, 5.65))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.15, 1.02], hspace=0.48, wspace=0.33)

    # Panel A: High-Heat Exposure + Model-Predicted LRPD25 Reductions per 10k
    axA = fig.add_subplot(gs[0, 0])
    style_ax(axA, "x")
    def shorten(s):
        if "Status Quo" in s: return "Status Quo"
        if "Pure Wave" in s and "Fast-First" in s: return "Pure Wave (Fast-1st)"
        if "Wave Compression" in s and "Slow-First" in s: return "Wave + Inv. (Slow-1st)"
        if "(-30 min)" in s: return "Start −30 min"
        if "(-60 min)" in s: return "Start −60 min"
        if "(-90 min)" in s: return "Start −90 min"
        if "06:00 Start" in s: return "06:00 Start Cap"
        if "Daylight-Safe" in s: return "Daylight-Safe Cap*"
        if "Combined" in s and "Fast-First" in s: return "Comb. (−60m+Fast-1st)"
        if "Combined" in s and "Slow-First" in s: return "Comb. (−60m+Slow-1st)"
        return s[:22]

    y = np.arange(len(psum))[::-1]
    for i, yp in enumerate(y):
        if i % 2 == 0:
            axA.axhspan(yp - 0.45, yp + 0.45, facecolor="#F8FAFC", edgecolor="none", zorder=0)

    axA.scatter(psum["pct_exposed_peak_ge21"], y + 0.14, color=PAL["comp1"], marker="o", s=28, zorder=4, label="Peak ≥21 °C")
    axA.scatter(psum["pct_exposed_peak_ge23"], y - 0.14, color=PAL["alert"], marker="s", s=28, zorder=4, label="Peak ≥23 °C")
    for yp, (_, r) in zip(y, psum.iterrows()):
        axA.plot([0, r["pct_exposed_peak_ge21"]], [yp + 0.14, yp + 0.14], color=PAL["comp1"], lw=1.35, alpha=0.55, zorder=2.5)
        axA.plot([0, r["pct_exposed_peak_ge23"]], [yp - 0.14, yp - 0.14], color=PAL["alert"], lw=1.35, alpha=0.55, zorder=2.5)
        axA.text(r["pct_exposed_peak_ge21"] + 1.4, yp + 0.14, f"{format_middot_number(r['pct_exposed_peak_ge21'], 1)}%", va="center", fontsize=6.4, color="#92400E")
        axA.text(r["pct_exposed_peak_ge23"] + 1.4, yp - 0.14, f"{format_middot_number(r['pct_exposed_peak_ge23'], 1)}%", va="center", fontsize=6.4, color="#9F1239")
        red = float(r["avoided_lrpd25_per_10k_finishers"])
        if red >= 150.0:
            axA.text(89.5, yp, f"−{format_middot_number(red, 1)}/10k", va="center", ha="right", fontsize=6.4,
                     fontweight="bold" if red >= 180 else "normal", color="#0F172A")

    axA.text(89.5, len(psum) - 0.15, "ΔLRPD25", va="bottom", ha="right", fontsize=6.5, fontweight="bold", color="#475569")
    axA.set_yticks(y)
    axA.set_yticklabels([shorten(s) for s in psum["scenario"]], fontsize=6.6)
    axA.set_xlim(0, 91.5)
    axA.set_ylim(-0.6, len(psum) + 0.48)
    apply_middot_ticks(axA, "x")
    axA.set_xlabel("Warm-edition finishes exposed (%)")
    axA.legend(loc="upper left", bbox_to_anchor=(-0.03, 1.04), ncol=2, frameon=False, fontsize=6.5, handletextpad=0.22, columnspacing=0.55)
    phead(axA, "A", "Exposure & Modelled LRPD25 Relief",
          "98 warm editions · 1,712,672 finishes · *no additional pre-dawn starts")

    # Panel B: Protection Equity Across Pace Tiers
    axB = fig.add_subplot(gs[0, 1])
    style_ax(axB, "both")
    tiers = ["Fast (<4:45/km)", "Moderate (4:45–5:30)", "Mid-Pack (5:30–6:15)", "Slow (>6:15/km)"]
    x_t = np.arange(len(tiers))
    sel_scens = [
        ("Status Quo (Model-Reconstructed Observed Start & Waves)",       "Status Quo",            PAL["alert"], "-",  "o"),
        ("Combined (-60 min + 50% Waves, Fast-First)",                    "Comb. (−60m+Fast-1st)", PAL["comp1"], "--", "s"),
        ("Combined Adaptation (-60 min + 50% Waves, Slow-First)",         "Comb. (−60m+Slow-1st)", PAL["comp2"], ":",  "D"),
        ("Daylight-Safe Cap (max(06:00, Civil Dawn), Unchanged Waves)",   "Daylight-Safe Cap",     PAL["focal"], "-.", "^"),
        ("06:00 Start Cap (<=06:00 Local, Unchanged Waves)",              "06:00 Start Cap",       PAL["comp3"], "-",  "P"),
    ]
    for full_s, lbl, col, ls, mk in sel_scens:
        sub = pwav[pwav["scenario"] == full_s].set_index("ability_tier").reindex(tiers)
        axB.plot(x_t, sub["pct_exposed_peak_ge21"], color=col, ls=ls, lw=1.6, marker=mk, markersize=4.2,
                 markeredgecolor="white", markeredgewidth=0.5, zorder=3.5, label=lbl)

    axB.text(
        0.97, 0.03,
        "Slow–Fast gap 37·95 vs 47·23 pp\n"
        "Daylight-Safe gap 56·19 pp\n"
        "Slow exposure 60·4%",
        transform=axB.transAxes, ha="right", va="bottom", fontsize=6.3, color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#CBD5E1", alpha=0.95), zorder=5,
    )
    axB.set_xticks(x_t)
    axB.set_xticklabels(
        [
            "Fast\n(<4:45)",
            "Moderate\n(4:45 to <5:30)",
            "Mid-Pack\n(5:30 to <6:15)",
            "Slow\n(≥6:15)",
        ],
        fontsize=6.3,
    )
    axB.set_ylim(0, 84)
    apply_middot_ticks(axB, "y")
    axB.set_xlabel("Projected first-half pace (min/km)")
    axB.set_ylabel("Finishes exposed to peak ≥21 °C (%)")
    axB.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.4, ncol=1)
    phead(axB, "B", "Protection Equity Across Pace Groups", "Fast-First vs. Slow-First efficiency–equity crossover")

    # Panel C: Case-Study Counterfactual Gains Across 8 Benchmark Hot Marathons
    axC = fig.add_subplot(gs[1, :])
    style_ax(axC, "x")
    sq_b = pben[pben["scenario"].str.startswith("Status Quo")].copy()
    e9_b = pben[pben["scenario"].str.contains("-90 min")].copy()
    cb_b = pben[pben["scenario"].str.contains("Combined") & pben["scenario"].str.contains("Fast-First")].copy()
    bm = sq_b.merge(e9_b[["edition_id", "mean_peak_wbgt_c", "pred_lrpd25_pct", "eff_shift_min"]], on="edition_id", suffixes=("_sq", "_90"))
    bm = bm.merge(cb_b[["edition_id", "mean_peak_wbgt_c"]].rename(columns={"mean_peak_wbgt_c": "mean_peak_wbgt_c_cb"}), on="edition_id")
    bm = bm.sort_values("mean_peak_wbgt_c_sq", ascending=True).reset_index(drop=True)
    yb = np.arange(len(bm))
    for i, yp in enumerate(yb):
        if i % 2 == 0:
            axC.axhspan(yp - 0.45, yp + 0.45, facecolor="#F8FAFC", edgecolor="none", zorder=0)

    axC.axvline(21.0, color="#B45309", ls="--", lw=0.85, zorder=1.2)
    axC.axvline(23.0, color=PAL["alert"], ls="--", lw=0.85, zorder=1.2)
    for yp, (_, r) in zip(yb, bm.iterrows()):
        x_lo = min(r["mean_peak_wbgt_c_90"], r["mean_peak_wbgt_c_sq"], r["mean_peak_wbgt_c_cb"])
        x_hi = max(r["mean_peak_wbgt_c_90"], r["mean_peak_wbgt_c_sq"], r["mean_peak_wbgt_c_cb"])
        axC.plot([x_lo, x_hi], [yp, yp], color="#64748B", lw=1.6, zorder=2.5)
        axC.scatter([r["mean_peak_wbgt_c_sq"]], [yp], color=PAL["alert"], marker="o", s=38, zorder=4, label="Status Quo" if yp == 0 else "")
        axC.scatter([r["mean_peak_wbgt_c_cb"]], [yp], color=PAL["comp2"], marker="s", s=32, zorder=4, label="Combined (−60m+Fast-First)" if yp == 0 else "")
        axC.scatter([r["mean_peak_wbgt_c_90"]], [yp], color=PAL["focal"], marker="^", s=38, zorder=4, label="Earlier Start (−90m)" if yp == 0 else "")
        delta_w = r["mean_peak_wbgt_c_90"] - r["mean_peak_wbgt_c_sq"]
        delta_c = r["pred_lrpd25_pct_90"] - r["pred_lrpd25_pct_sq"]
        eff_m = int(round(r["eff_shift_min_90"]))
        if eff_m == 0:
            sh_lbl = " · Effective advance 0 min"
        elif abs(r["eff_shift_min_90"] + 90) > 5:
            sh_lbl = f" · eff {str(eff_m).replace('-', '−')} min"
        else:
            sh_lbl = ""
        axC.text(
            x_hi + 0.25, yp,
            f"−90 min · ΔWBGT {format_middot_number(delta_w, 1, signed=True)} °C · ΔLRPD25 {format_middot_number(delta_c, 1, signed=True)} pp{sh_lbl}",
            va="center", ha="left", fontsize=6.3, color="#0F172A",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.84, pad=0.5), zorder=5,
        )

    labels_b = [f"{r['city']} {int(r['year'])}{'*' if r['is_halted'] else ''} ({r['orig_start']})" for _, r in bm.iterrows()]
    axC.set_yticks(yb)
    axC.set_yticklabels(labels_b, fontsize=6.8)
    all_min = float(bm[["mean_peak_wbgt_c_90", "mean_peak_wbgt_c_sq", "mean_peak_wbgt_c_cb"]].min().min())
    all_max = float(bm[["mean_peak_wbgt_c_90", "mean_peak_wbgt_c_sq", "mean_peak_wbgt_c_cb"]].max().max())
    axC.set_xlim(all_min - 0.9, all_max + 9.4)
    apply_middot_ticks(axC, "x")
    axC.set_xlabel("Mean Runner Dynamic Peak WBGT (°C)")
    axC.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.5)
    phead(axC, "C", "Benchmark Counterfactuals Across 8 Historical Hot Marathons",
          "Dashed lines: 21 °C elevated strain and 23 °C Red flag · *halted edition")

    save_fig(fig, "fig06_policy_counterfactuals")


# ===========================================================================
# MAIN FIGURE 5 (fig07): CMIP6 Mid-Century Thermal Exceedance Projections
# ===========================================================================
def make_fig07():
    vuln = pd.read_csv(os.path.join(TAB_DIR, "table7b_cmip6_city_vulnerability.csv"))
    proj = pd.read_csv(os.path.join(TAB_DIR, "table7_cmip6_playability_2050.csv"))

    fig = plt.figure(figsize=(7.25, 5.05))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.34, 1.05], wspace=0.33)

    # Panel A: Top 16 Non-Tropical Cities by 2041-2060 SSP5-8.5 Exceedance Surge
    axA = fig.add_subplot(gs[0, 0])
    style_ax(axA, "x")
    non_trop = vuln[~vuln["is_tropical_arid"]].head(16).iloc[::-1].reset_index(drop=True)
    y = np.arange(len(non_trop))
    for i, yp in enumerate(y):
        if i % 2 == 0:
            axA.axhspan(yp - 0.45, yp + 0.45, facecolor="#F8FAFC", edgecolor="none", zorder=0)

    cal_labeled = False
    for yp, (_, r) in zip(y, non_trop.iterrows()):
        axA.plot([r["prob_ge21_min_gcm"], r["prob_ge21_max_gcm"]], [yp, yp],
                 color=PAL["alert"], lw=3.8, alpha=0.22, solid_capstyle="round", zorder=2)
        axA.plot([r["base_p21"], r["fut_p21"]], [yp, yp], color="#64748B", lw=1.15, zorder=2.5)
        axA.scatter([r["base_p21"]], [yp], color=PAL["slate"], marker="o", s=25, zorder=4,
                    label="1995–2014 Baseline" if yp == 0 else "")
        axA.scatter([r["ssp245_p21"]], [yp], color=PAL["comp1"], marker="P", s=26, zorder=4.2,
                    label="2041–2060 SSP2-4.5" if yp == 0 else "")
        axA.scatter([r["fut_p21"]], [yp], color=PAL["alert"], marker="D", s=29, zorder=4.5,
                    label="2041–2060 SSP5-8.5 (5-GCM)" if yp == 0 else "")
        axA.scatter([r["fut_e90_p21"]], [yp], color=PAL["focal"], marker="^", s=27, zorder=4,
                    label="SSP5-8.5 + Start −90 min" if yp == 0 else "")
        if pd.notna(r["fut_cal_p21"]):
            axA.scatter([r["fut_cal_p21"]], [yp], color=PAL["comp2"], marker="s", s=23, zorder=4,
                        label=("SSP5-8.5 + 4-wk Cooler Shift" if not cal_labeled else ""))
            cal_labeled = True

    xmax_a = max(78.0, float(non_trop["prob_ge21_max_gcm"].max()) + 10.0)
    axA.set_yticks(y)
    axA.set_yticklabels(non_trop["city"].tolist(), fontsize=6.8)
    axA.set_xlim(-2.0, min(105.0, xmax_a))
    axA.set_ylim(-0.7, len(non_trop) - 0.3)
    apply_middot_ticks(axA, "x")
    axA.set_xlabel("Annual probability of peak WBGT ≥21 °C (%)")
    axA.legend(loc="lower right", bbox_to_anchor=(0.99, 0.38), frameon=True,
               facecolor="white", framealpha=0.95, edgecolor="#CBD5E1", fontsize=6.4,
               handletextpad=0.3, borderpad=0.30)

    sg_r  = vuln[vuln["city"] == "Singapore"].iloc[0]
    hon_r = vuln[vuln["city"] == "Honolulu"].iloc[0]
    dub_r = vuln[vuln["city"] == "Dubai"].iloc[0]
    axA.text(
        0.99, 0.18,
        "32 cities, participation-weighted\n"
        "9·53 → 14·83 / 16·58%\n"
        "32 cities, equal-weighted\n"
        "12·38 → 18·46 / 20·45%",
        transform=axA.transAxes, ha="right", va="bottom", fontsize=6.2, color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.7),
    )
    axA.text(
        0.99, 0.015,
        "SSP5-8.5 · traditional schedule\n"
        f"Singapore {format_middot_number(sg_r['fut_p21'], 1)}% · Honolulu {format_middot_number(hon_r['fut_p21'], 1)}%\n"
        f"Dubai {format_middot_number(dub_r['fut_p21'], 1)}%",
        transform=axA.transAxes, ha="right", va="bottom", fontsize=6.2, color="#7F1D1D",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#FEF2F2", edgecolor="#FECACA", lw=0.7),
    )
    phead(axA, "A", "2041–2060 Thermal Exceedance Surge",
          "Top 16 non-tropical cities · crimson bars = 5-GCM SSP5-8.5 spread")

    # Panel B: Climate-Zone Trajectory + Cold-Start Adaptation Trade-Off
    axB = fig.add_subplot(gs[0, 1])
    style_ax(axB, "both")
    proj_585 = proj[proj["scenario"].isin(["Historical", "SSP5-8.5"])].copy()
    cz_sum = proj_585.groupby(["climate_zone", "period", "policy"]).agg(p18=("prob_ge18_pct", "mean")).reset_index()

    stages = [
        ("Baseline (1995–2014)",     "Traditional Date & Start",      "'95–'14\nBase"),
        ("Near-Term (2021–2040)",    "Traditional Date & Start",      "'21–'40\nTrad"),
        ("Mid-Century (2041–2060)",  "Traditional Date & Start",      "'41–'60\nTrad"),
        ("Mid-Century (2041–2060)",  "Earlier Start (-90 min)",       "'41–'60\n−90m"),
        ("Mid-Century (2041–2060)",  "Calendar Shift (4 wks cooler)", "'41–'60\n4-wk*"),
    ]
    xs = np.arange(len(stages))
    show_czs = [
        ("Tropical / Hot Arid",     "Tropical / Arid",  PAL["alert"], "-",  "D"),
        ("Highland Subtropical",    "Highland",         "#9333EA",    "-.", "X"),
        ("Nordic / Cool Temperate", "Nordic",           "#0369A1",    "--", "P"),
        ("Humid Continental",       "Continental",      PAL["comp3"], ":",  "o"),
        ("Humid Subtropical",       "Subtropical",      PAL["comp2"], "-.", "^"),
        ("Temperate Oceanic",       "Temp. Oceanic",    PAL["focal"], "-",  "v"),
        ("Mediterranean / Warm",    "Mediterranean",    PAL["comp1"], "--", "s"),
    ]
    for cz, short_lbl, col, ls, mk in show_czs:
        ys = []
        for per, pol, _ in stages:
            row = cz_sum[(cz_sum["climate_zone"] == cz) & (cz_sum["period"] == per) & (cz_sum["policy"] == pol)]
            ys.append(float(row["p18"].iloc[0]) if len(row) else np.nan)
        axB.plot(xs, ys, color=col, ls=ls, lw=1.6, marker=mk, markersize=4.1,
                 markeredgecolor="white", markeredgewidth=0.45, zorder=3.5, label=short_lbl)

    axB.axvline(2.5, color="#475569", ls=":", lw=0.95, zorder=1.5)
    axB.text(1.0, 114.0, "20-Yr Warming", ha="center", va="top", fontsize=6.6, color="#991B1B", fontweight="bold")
    axB.text(3.5, 114.0, "Adaptation", ha="center", va="top", fontsize=6.6, color=PAL["comp2"], fontweight="bold")
    axB.text(
        0.03, 0.75,
        "Lowland 28 · SSP5-8.5\n"
        "Traditional → 4-week shift\n"
        "Peak ≥21 °C 11·82→1·66%\n"
        "Start T <4 °C 4·01→15·34%",
        transform=axB.transAxes, ha="left", va="top", fontsize=6.2, color="#1E3A8A",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#EFF6FF", edgecolor="#BFDBFE", alpha=0.95), zorder=5,
    )
    axB.set_xticks(xs)
    axB.set_xticklabels([s[2] for s in stages], fontsize=6.6)
    axB.set_xlim(-0.25, 4.25)
    axB.set_ylim(-3, 120)
    axB.set_yticks([0, 20, 40, 60, 80, 100])
    apply_middot_ticks(axB, "y")
    axB.set_ylabel("Annual probability of peak WBGT ≥18 °C (%)")
    axB.legend(loc="center left", bbox_to_anchor=(0.02, 0.56), ncol=2, frameon=True, facecolor="white",
               framealpha=0.95, edgecolor="#CBD5E1", fontsize=6.4,
               handlelength=1.4, handletextpad=0.25, columnspacing=0.45, borderpad=0.26)
    phead(axB, "B", "Warming & Adaptation by Climate Zone", "5-GCM SSP5-8.5 (*4-wk cooler shift where feasible)")

    save_fig(fig, "fig07_cmip6_climate_playability_2050")


def main():
    print("=== Step 06 (Publication Polish): Generating 5 Main + 2 Appendix Figures (600 DPI + Vector PDF) ===")
    make_fig01()
    make_fig02()
    make_fig03()
    make_fig04()
    make_fig05()
    make_fig06()
    make_fig07()
    print("All 7 publication figures generated successfully.")


if __name__ == "__main__":
    main()
