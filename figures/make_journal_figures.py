"""Render Figs. 2-6 and ESM Figs. S1-S2 in the style used for journal submission.

Runs src/06_generate_figures.py on a temporary copy with four presentational changes:
standard decimal points instead of raised middle dots, "Table S14" capitalised, and
lower-case bold panel tags (a, b, c). Data, models and plotted values are unchanged.

Inputs : the files read by src/06_generate_figures.py (outputs/tables, data/processed, data/weather, assets)
Outputs: outputs/figures_journal/Fig2-Fig6.{pdf,png}, FigS1-FigS2.{pdf,png}
         (intermediate renders under outputs/figures_journal/raw/)
usage  : python -I -B -X utf8 figures/make_journal_figures.py
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
SRC_FIG_PY = os.path.join(PROJECT_DIR, "src", "06_generate_figures.py")
OUT_DIR = PROJECT_DIR / "outputs" / "figures_journal"
RAW_FIG_DIR = os.path.join(OUT_DIR, "raw")

for d in [OUT_DIR, RAW_FIG_DIR]:
    os.makedirs(d, exist_ok=True)

# Source stem written by src/06 -> figure number in the manuscript / ESM
FIGURE_MAP = [
    ("fig01_cohort_dynamic_wbgt", "Fig2"),
    ("fig03_risk_curves_quantiles_breakpoints", "Fig3"),
    ("fig05_flag_calibration_reclassification", "Fig4"),
    ("fig06_policy_counterfactuals", "Fig5"),
    ("fig07_cmip6_climate_playability_2050", "Fig6"),
    ("fig02_medical_criterion_validation", "FigS1"),
    ("fig04_subgroup_vulnerability", "FigS2"),
]


def build_journal_figures():
    code = open(SRC_FIG_PY, encoding="utf-8").read()
    fig_line = 'FIG_DIR   = os.path.join(BASE_DIR, "outputs", "figures")'
    base_line = "BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))"
    assert fig_line in code and base_line in code, "src/06_generate_figures.py path lines not found"
    # Redirect FIG_DIR without touching outputs/figures
    code = code.replace(fig_line, f'FIG_DIR   = r"{RAW_FIG_DIR}"')
    # Replace __file__ reference for BASE_DIR (the temporary copy lives outside the repository)
    code = code.replace(base_line, f'BASE_DIR  = r"{PROJECT_DIR}"')
    # Remove the decimal middle-dot conversion in the helper formatters
    code = code.replace('.replace(".", "·")', "")
    # Convert all hard-coded decimal middle dots (digit·digit) to standard decimal points (digit.digit)
    code = re.sub(r"(\d)·(\d)", r"\1.\2", code)
    # Capitalise 'table S14' -> 'Table S14'
    code = code.replace("table S14", "Table S14")
    # Convert single-letter upper-case panel tags (A, B, C) in phead() to lower-case bold (a, b, c)
    code = code.replace(
        "def phead(ax, tag, title, subtitle=None, y_title=1.10, y_sub=1.025):",
        "def phead(ax, tag, title, subtitle=None, y_title=1.10, y_sub=1.025):\n    tag = tag.lower() if isinstance(tag, str) and len(tag) == 1 else tag",
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_script = Path(tmp) / "render.py"
        tmp_script.write_text(code, encoding="utf-8")
        proc = subprocess.run([sys.executable, "-B", "-X", "utf8", str(tmp_script)],
                              capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"Figure generation failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    print(proc.stdout.strip())

    for raw_stem, journal_stem in FIGURE_MAP:
        for ext in ("pdf", "png"):
            shutil.copy2(os.path.join(RAW_FIG_DIR, f"{raw_stem}.{ext}"), os.path.join(OUT_DIR, f"{journal_stem}.{ext}"))
        print(f"Copied {raw_stem} -> {journal_stem}.pdf & {journal_stem}.png")


if __name__ == "__main__":
    build_journal_figures()
    print(f"Journal figures written to {OUT_DIR}")
