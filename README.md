# Diurnal WBGT escalation, within-runner pacing strain, and limits to schedule-based adaptation in marathons

Code and derived data for the study *"Diurnal wet-bulb globe temperature escalation, within-runner pacing
strain, and limits to schedule-based adaptation across 4.96 million marathon finishes in 32 cities"*
(submitted to the *International Journal of Biometeorology*).

## Overview

The study links 4,971,852 cleaned marathon finishes (4,961,112 recreational and 10,740 elite) from
263 editions in 32 cities (2005–2026), taken from the public Pace Notes CORE results corpus, to hourly
ERA5 weather. Each runner's on-course wet-bulb globe temperature (WBGT) is reconstructed with the
Liljegren model along a projected course clock and validated against airport METAR observations.
Late-race pace decline (LRPD25: mean pace over 30-42.2 km more than 25% slower than the projected
first-half pace)
is related to dynamic WBGT with within-runner fixed-effects models, leave-city-out predictive models
(monotone LightGBM), a five-tier WBGT ladder, start-time and wave-structure counterfactuals, and
CMIP6 mid-century projections. The repository contains the analysis code, the small inputs needed
to rerun the downstream steps, the fitted models and all archived result tables. The outputs describe
population-level patterns and are not intended for individual safety decisions.

## Repository layout

```text
marathon-wbgt-pacing-strain/
├── README.md
├── LICENSE
├── requirements.txt
├── src/                                   main pipeline (steps 01-06) and calculator
│   ├── 01_ingest_and_select_races.py      cohort construction, timing QA, age parsing, runner linkage
│   ├── 02_wbgt_physics.py                 ERA5 retrieval, Liljegren WBGT, METAR validation
│   ├── 03_dynamic_exposure_outcomes.py    runner-level dynamic exposure, pacing-strain outcomes, medical audit
│   ├── 04_risk_modeling_thresholds.py     predictive validation, within-runner FE, dose-response, WBGT tiers, sensitivity analyses
│   ├── 05_policy_and_climate_sim.py       start-time and wave counterfactuals, behavioural compensation
│   ├── 05b_cmip6_climate_projections.py   CMIP6 projections and leave-one-edition-out downscaler validation
│   ├── 06_generate_figures.py             analysis figures from the archived tables
│   └── risk_calculator.py                 population-level race-planning calculator (command line)
├── supplementary/                         supplementary analyses (ESM Tables S12-S18)
│   ├── r1_common.py                       shared helpers: paths, cluster-robust OLS, wild bootstrap
│   ├── s2a_wcb_within_runner.py           wild cluster bootstrap for within-runner slopes; LRPD threshold sweep
│   ├── s2b_wcb_subgroups.py               few-cluster inference for subgroup x WBGT interactions
│   ├── s3_logit_reconcile.py              conditional logit versus linear within-runner slope
│   ├── s4_dnf_tipping.py                  pattern-mixture tipping-point analysis for non-finishers
│   ├── s5_heat_cold_calendar.py           combined heat-cold calendar burden of later or earlier race dates
│   ├── s6_natural_experiment.py           natural-experiment check of modelled start-time effects
│   ├── s7_tables_md.py                    Markdown summary of the supplementary outputs
│   └── t_selftest.py                      self-test of the bootstrap and regression routines
├── figures/
│   ├── make_journal_figures.py            Figs. 2-6 and ESM Figs. S1-S2 in submission style
│   └── build_fig1_flowchart.py            Fig. 1 schematic (PDF, PNG, SVG and PowerPoint)
├── assets/
│   ├── pub_stat_style.mplstyle            Matplotlib style
│   ├── ne_110m_land.geojson               Natural Earth 1:110m land polygons
│   ├── fig1_icons/                        Fig. 1 icons (PNG, used for the PowerPoint version)
│   └── fig1_icons_vec/                    Fig. 1 icons (SVG paths, used for PDF/PNG/SVG)
├── data/
│   ├── raw/README_RAW_DATA.md             how to download the Pace Notes CORE corpus
│   ├── weather/                           cached ERA5, METAR, NASA POWER and CMIP6 inputs (14 files)
│   ├── medical/                           published race medical-encounter counts with sources
│   └── processed/                         edition-level derived files used by steps 04-06
│       └── models/                        13 LightGBM models and model_metadata.json
└── outputs/
    ├── tables/                            51 result tables (CSV) written by steps 01-05b
    └── supplementary/                     supplementary analysis tables (r1_*.csv, r1_all_tables.md)
```

Two large record-level files written by steps 01 and 03 are not stored in the repository because of
their size (`data/processed/marathon_splits_clean.parquet`, about 180 MB, and
`data/processed/runner_exposure_outcomes.parquet`, about 560 MB; 4,971,852 rows each). They are
regenerated from the public raw corpus by steps 01-03. `data/processed/dnf_records_clean.parquet`
(step 01) is also excluded because it contains runner names from the results lists; no later step
reads it.

## Requirements and installation

The reference environment is Python 3.11.7 on a CPU-only machine:

```sh
python -m pip install -r requirements.txt
```

The pinned versions target Python 3.11. On newer Python versions, install current releases of the same
packages; the quick checks below were also run on Python 3.13.5 (numpy 2.1.3, pandas 2.2.3, scipy 1.15.3,
statsmodels 0.14.4, scikit-learn 1.6.1, lightgbm 4.6.0, lwbgt 1.3.0, matplotlib 3.10.0).

All commands are run from the repository root as `python -I -B -X utf8 ...`. The `-I` flag ignores the
user site-packages directory, so install the requirements into the active (virtual or conda)
environment rather than with `pip install --user`. Figures use Arial (falling back to DejaVu Sans);
Fig. 1 uses Comic Sans MS. LaTeX is not required.

## Data sources

| Source | Used for | Access in this repository | Licence / terms |
|---|---|---|---|
| Pace Notes CORE, *marathon and half marathon race results*, Figshare v4, DOI [10.6084/m9.figshare.34858428.v4](https://doi.org/10.6084/m9.figshare.34858428.v4); snapshot of 30 November 2026 (`pace-notes-CORE-20261130-0925.tar.gz`) | race records, splits, edition and course metadata, QA flags | download, see [data/raw/README_RAW_DATA.md](data/raw/README_RAW_DATA.md) | CC BY 4.0 |
| ERA5 hourly reanalysis (Copernicus Climate Change Service, ECMWF) via the [Open-Meteo historical weather API](https://open-meteo.com/en/docs/historical-weather-api) (`models=era5`) | course and airport weather, WBGT | cached in `data/weather/` | Open-Meteo data CC BY 4.0; ERA5 under the Copernicus licence |
| METAR airport observations via the [Iowa Environmental Mesonet ASOS/METAR service](https://mesonet.agron.iastate.edu/request/download.phtml) | independent WBGT validation | cached in `data/weather/metar_raw_v3.parquet` | freely available; acknowledge IEM |
| [NASA POWER](https://power.larc.nasa.gov/) daily point data (1995-2014 baseline; 2015-2025 validation) | CMIP6 downscaling baseline and validation | cached in `data/weather/nasa_power_*.parquet` | free NASA data; acknowledge NASA POWER |
| CMIP6 (WCRP), distributed through ESGF; monthly `tasmax`, `tasmin`, `hurs` and fixed `sftlf`/`orog` for ACCESS-CM2, GFDL-ESM4, INM-CM5-0, MPI-ESM1-2-LR and MRI-ESM2-0 (`r1i1p1f1`; historical, SSP2-4.5, SSP5-8.5), read from the Google Cloud public CMIP6 mirror | mid-century climate deltas | cached 20-year summaries in `data/weather/cmip6_*_v5.parquet`; grid audit in `outputs/tables/table7e_cmip6_grid_landmask_audit.csv` | CMIP6 terms of use of each modelling centre (CC BY 4.0 for these models) |
| Published race medical-encounter reports | exploratory medical criterion validation | `data/medical/published_race_medical_encounters.csv` (source of each row in `source_citation`) | compiled from the cited publications |
| [Natural Earth](https://www.naturalearthdata.com/) 1:110m land | map in Fig. 2 | `assets/ne_110m_land.geojson` | public domain |

Derived data in this repository that originate from Pace Notes CORE (tables and edition-level files)
remain subject to CC BY 4.0 and require attribution of the original corpus.

## Reproducing the results

### 1. Quick checks (bundled files only, no network)

```sh
python -I -B -X utf8 supplementary/t_selftest.py
python -I -B -X utf8 src/risk_calculator.py --help
python -I -B -X utf8 src/risk_calculator.py --city Boston --date 2026-04-20 --start 10:00
```

The self-test compares the cluster-robust regression with statsmodels, checks that an all-ones bootstrap
weight row reproduces the observed statistic, verifies the restricted-model gradient and reports
null rejection rates (about 2 s). The calculator example uses the archived models and example weather
values to show a population-level scenario analysis for one race; its output must not be used for
individual safety decisions.

The figures and the supplementary summary can also be rebuilt from bundled files (about 10-30 s each):

```sh
python -I -B -X utf8 src/06_generate_figures.py          # outputs/figures/
python -I -B -X utf8 figures/make_journal_figures.py     # outputs/figures_journal/Fig2-Fig6, FigS1-FigS2
python -I -B -X utf8 figures/build_fig1_flowchart.py     # outputs/figures_journal/Fig1.*
python -I -B -X utf8 supplementary/s7_tables_md.py       # Markdown summary of outputs/supplementary
```

### 2. Full pipeline from the raw corpus

Download and extract the corpus as described in [data/raw/README_RAW_DATA.md](data/raw/README_RAW_DATA.md),
then run the steps in order. Rerunning a step overwrites the bundled tables and caches it writes, so work
in a fresh clone if you want to compare against the archived results.

```sh
python -I -B -X utf8 src/01_ingest_and_select_races.py
python -I -B -X utf8 src/02_wbgt_physics.py
python -I -B -X utf8 src/03_dynamic_exposure_outcomes.py
python -I -B -X utf8 src/04_risk_modeling_thresholds.py
python -I -B -X utf8 src/05_policy_and_climate_sim.py
python -I -B -X utf8 src/05b_cmip6_climate_projections.py
python -I -B -X utf8 src/06_generate_figures.py
```

| Step | Main inputs | Network | Main outputs |
|---|---|---|---|
| 01 | raw CORE corpus (`data/raw/`) | no | `data/processed/editions_catalog.parquet`, `marathon_splits_clean.parquet`; `table0`, `table0b`, `table0c`, `table0d`, `table0f`, `table0g` |
| 02 | `editions_catalog.parquet`; ERA5 and METAR caches in `data/weather/` | only for records missing from the caches (Open-Meteo, IEM) | `data/weather/era5_hourly_all_editions.parquet`, validation files; `table_wbgt_solver_benchmark`, `table_weather_*` |
| 03 | `marathon_splits_clean.parquet`, ERA5 hourly file, `data/medical/` | no | `runner_exposure_outcomes.parquet`, `edition_summary.parquet`, `medical_validation_matched.csv`; `table1`, `table1b`, `table0e`, `table2`-`table2d` |
| 04 | `runner_exposure_outcomes.parquet`, `edition_summary.parquet`, `editions_catalog.parquet` | no | `data/processed/models/`, `calibration_reliability.csv`, plotting curves; `table3`-`table5g`, `table_feature_importance`, `table_sensitivity_*` |
| 05 | runner table, models, `table4b` | no | `table6`-`table6f` |
| 05b | runner table, `edition_summary.parquet`, NASA POWER and CMIP6 caches, `table7e`, `table0c` | only if caches are missing; the CMIP6 land-mask audit is refreshed from Google Cloud only when `table7e` is missing or `FORCE_GCS_LANDMASK=1` | `table7`-`table7f` |
| 06 | archived tables and edition-level files | no | `outputs/figures/` |

Keep the bundled NASA POWER files: `nasa_power_1995_2014_34cities.parquet` has no download routine
(its name reflects the download range; the 32 study cities are selected on loading). For offline runs of
05b keep `table7e_cmip6_grid_landmask_audit.csv` and leave `FORCE_GCS_LANDMASK` unset.

### 3. Supplementary analyses

Scripts s2a-s6 read `data/processed/runner_exposure_outcomes.parquet` (step 03); s5 also uses
`src/05b_cmip6_climate_projections.py` and the CMIP6 caches, and s6 uses the leave-city-out models.
Outputs are written to `outputs/supplementary/`; the `r1_` file prefix is kept from the archived results.
In PowerShell:

```powershell
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
python -I -B -X utf8 supplementary/s2a_wcb_within_runner.py
python -I -B -X utf8 supplementary/s2b_wcb_subgroups.py
python -I -B -X utf8 supplementary/s3_logit_reconcile.py
python -I -B -X utf8 supplementary/s4_dnf_tipping.py
python -I -B -X utf8 supplementary/s5_heat_cold_calendar.py
python -I -B -X utf8 supplementary/s6_natural_experiment.py
python -I -B -X utf8 supplementary/s7_tables_md.py | Set-Content -Encoding UTF8 outputs/supplementary/r1_all_tables.md
```

On macOS or Linux, replace the last line with
`python -I -B -X utf8 supplementary/s7_tables_md.py > outputs/supplementary/r1_all_tables.md`.

## Scripts and manuscript outputs

Numbering follows the submitted manuscript and Electronic Supplementary Material (ESM). Table files are
in `outputs/tables/` unless stated otherwise.

| Manuscript item | Content | Script | Source files |
|---|---|---|---|
| Table 1 | cohort, exposure and outcomes by climate stratum | 03 | `table1_cohort_by_climate.csv` |
| Table 2 | within-runner fixed-effects estimates | 04 | `table4b_within_runner_fe.csv` |
| Table 3 | leave-city-out and edition-grouped predictive performance | 04 | `table3_model_exposure_comparison.csv`, `table3c_paired_delta_bootstrap_ci.csv` |
| Table 4 | start-time, civil-dawn, wave and compensation counterfactuals | 05 | `table6_policy_counterfactual_summary.csv`, `table6e_policy_harm_and_paired_ci.csv`, `table6d_behavioral_compensation_fe.csv` |
| Fig. 1 | study design and principal findings (schematic) | `figures/build_fig1_flowchart.py` | values transcribed from the archived tables (e.g. `table0b`, `table4b`, `table5b`, `table3`, `table6`, `table7d`) |
| Fig. 2 | cohort map, diurnal WBGT escalation, METAR validation | 06 (`fig01_cohort_dynamic_wbgt`) | `edition_summary.parquet`, `station_validation_pairs.parquet`, `table_weather_station_validation.csv` |
| Fig. 3 | dose-response curves and within-runner replication | 06 (`fig03_risk_curves_quantiles_breakpoints`) | `risk_curves_for_plotting.parquet`, `table4`, `table4b` |
| Fig. 4 | five-tier ladder, Green-flag escalation, decision curves | 06 (`fig05_flag_calibration_reclassification`) | `table5`, `table5b`, `table5c`, `table5d`, `table5f` |
| Fig. 5 | scheduling counterfactuals | 06 (`fig06_policy_counterfactuals`) | `table6`, `table6b`, `table6c` |
| Fig. 6 | CMIP6 mid-century exceedance and adaptation | 06 (`fig07_cmip6_climate_playability_2050`) | `table7`, `table7b` |
| ESM Fig. S1 | exploratory medical series | 06 (`fig02_medical_criterion_validation`) | `medical_validation_matched.csv` |
| ESM Fig. S2 | subgroup curves | 06 (`fig04_subgroup_vulnerability`) | `subgroup_curves_for_plotting.parquet`, `table4` |
| ESM Table S1 | cohort selection flow | 01 | `table0b_strobe_flow.csv` |
| ESM Table S1b | city composition and 2026 race dates | 01 | `table0_data_audit.csv`, `table0c_edition_catalog_audit.csv` (income groups from the World Bank FY2026 classification, not computed) |
| ESM Table S2 | METAR validation | 02 | `table_weather_station_validation.csv`, `table_weather_validation_by_city.csv`, `table_weather_tier_validation.csv` |
| ESM Tables S3a-S3c | medical encounter audit, ecological associations, strict DNF reconciliation | 03 | `data/medical/`, `table2`, `table2b`, `table2d`, `table2c` |
| ESM Table S4 | five-tier ladder versus start flags | 04 | `table5_flag_calibration_reclassification.csv`, `table5d_city_adjusted_tiers.csv` |
| ESM Table S5 | discrimination of continuous exposures | 04 | `table5g_continuous_exposure_auc.csv` |
| ESM Table S5b | Green-flag escalation by start definition | 04 | `table5b_hidden_flag_escalation.csv`, `table4b_within_runner_fe.csv` |
| ESM Table S6 | primary and sensitivity specifications | 04 | `table_sensitivity_analyses.csv`, `table_sensitivity_extra.csv`, `table_sensitivity_microclimate_decomp.csv` |
| ESM Table S6b | model specification, calibration, regime and decision-curve intervals | 04 | `models/model_metadata.json`, `table_feature_importance.csv`, `calibration_reliability.csv`, `table3b`, `table3c`, `table5e`, `table5f` |
| ESM Table S7 | CMIP6 exceedance, bias calibration, lapse-rate and cold-start audit | 05b | `table7c`, `table7c_downscaler_validation_by_city`, `table7d`, `table7f` |
| ESM Table S8 | race-planning calculator rules | `src/risk_calculator.py` | `models/` |
| ESM Table S8b | counterfactual policy definitions and coverage | 05 | `table6`, `table6c`, `table6e` |
| ESM Table S9b | minors, complete-age subset, ultra-slow tail, linkage audit | 01, 04 | `table0f_age_parsing_audit.csv`, `table0d_runner_linkage_audit.csv`, `table_sensitivity_analyses.csv` |
| ESM Table S11 | index of the 51 archived tables | 01-05b | `outputs/tables/` |
| ESM Tables S12-S13 | few-cluster within-runner slopes; LRPD threshold sweep | `supplementary/s2a_wcb_within_runner.py` | `outputs/supplementary/r1_t1_*`, `r1_t2_*` |
| ESM Table S14 | subgroup interactions under few-cluster inference | `supplementary/s2b_wcb_subgroups.py` | `r1_t3_subgroup_wcb.csv` |
| ESM Table S15 | conditional logit versus linear slope | `supplementary/s3_logit_reconcile.py` | `r1_t4_fe_vs_clogit.csv` |
| ESM Table S16 | non-finisher tipping-point analysis | `supplementary/s4_dnf_tipping.py` | `r1_t5_dnf_tipping.csv`, `r1_t5b_*` |
| ESM Table S17 | heat-cold calendar burden | `supplementary/s5_heat_cold_calendar.py` | `r1_t6b_heat_cold_calendar_summary.csv`, `r1_t6_*`, `r1_t6c_*` |
| ESM Table S18 | natural-experiment calibration | `supplementary/s6_natural_experiment.py` | `r1_t7_natural_experiment.csv`, `r1_t7b_*` |

`figures/make_journal_figures.py` renders the six step-06 figures used in the manuscript with standard
decimal points and lower-case panel labels and saves them as `Fig2`-`Fig6`, `FigS1` and `FigS2`.
ESM Table S10 (reporting checklist) is not produced by code.

## Hardware and runtime

Steps 01-05b process the record-level data
(8.13 million raw marathon records in step 01; 4,971,852 rows in the runner table). Step 04 is the most
demanding: it loads the full runner table (87 columns, several GB in memory), fits monotone LightGBM
models on training subsamples of up to 1 million records per fold, and runs city-cluster bootstraps
(B = 999), so it needs substantially more memory than the quick checks; a workstation with 32 GB of RAM
or more is recommended. The supplementary scripts use wild bootstraps with B = 9,999. Random seeds are
fixed in the code; LightGBM results can differ slightly across library versions and platforms.

## Citation

[citation to be added upon publication]

## Licence

The code is released under the MIT License (see [LICENSE](LICENSE)). Data from third-party sources keep
their original licences listed above.
