"""
Step 1: Ingest, QA-filter, anonymize, and structure the global marathon
split dataset from Pace Notes CORE (CC BY 4.0) with strict forensic QA:
  - Explicit 1-to-1 edition join assertion on (city, year, race) vs race_conditions catalog
  - Per-edition QA & pending_review provenance breakdown + global reconciliation table0g
  - Pre-row-QA bidirectional chip-vs-gun timing diagnostics with geometry-matched 30k/25k & LOO
    course references & strict 6-class taxonomy (chip_verified, consistent_gun_flagged [40k-end verified],
    gun_start_end_unverified, timing_unassessable, possible_small_delay_mixed, mixed_or_corrupt_excluded)
  - Explicit non-truncated coverage (>=50%) & verified single-race course-profile inclusion rule +
    exact within-edition duplicate removal & post-cutoff audit
  - Strict DNF (raw finish_time missing & >=1 valid intermediate split) vs DNS separation
  - Zero-leakage strictly pre-midpoint half-marathon projection t_half_proj (<=20km splits only)
    plus bracketed t_half_interp & t_10km retained for anchor-bias audit & uniform-t10 sensitivity
  - Comprehensive global/European age-group parser distinguishing exact_age, exact_yob, narrow_group_le5,
    wide_group_gt5, undecoded_bounded_category (e.g. Madrid C-M/D-M/E-M/F-M), open_unbounded_category
    (e.g. Dutch Msen/Vsen, Helsinki M/N, Czech MAM/WAM), and missing + explicit minor flag (m14-/f14-)
  - Full-Unicode, sorted-token, narrow-band-only (age_band_width <= 5), width-adaptive repeat-runner
    linkage + is_unique_1person_name flag executed AFTER final edition filtering (table0d)
  - Separated COVID calendar-rescheduled (|month - modal_month| >= 2) vs official-finisher-denominated
    COVID-restricted field (<60% non-COVID official_finishers median) flags
  - Verified Mass Wave-1 start times & refined wave spans

Outputs:
  - data/processed/editions_catalog.parquet
  - data/processed/marathon_splits_clean.parquet
  - data/processed/dnf_records_clean.parquet
  - outputs/tables/table0_data_audit.csv
  - outputs/tables/table0b_strobe_flow.csv
  - outputs/tables/table0c_edition_catalog_audit.csv
  - outputs/tables/table0d_runner_linkage_audit.csv
  - outputs/tables/table0f_age_parsing_audit.csv
  - outputs/tables/table0g_qa_pr_provenance.csv
"""

import os
import re
import gc
import unicodedata
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_CORE = os.path.join(BASE_DIR, "data", "raw", "pace_notes_core", "pace-notes-marathon-half-20261130-0925")
PROC_DIR = os.path.join(BASE_DIR, "data", "processed")
TAB_DIR = os.path.join(BASE_DIR, "outputs", "tables")
os.makedirs(PROC_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)

# 7 climate strata & reference Koppen-Geiger classes for all 34 weather-cataloged cities
# (Note: strata group venues by regional climate regime; Cfb spans Copenhagen & Temperate Oceanic,
# Dfb spans Nordic & Warsaw. Honolulu continent corrected to Oceania.)
CLIMATE_MAP = {
    # Nordic / Cool Temperate
    "Oslo":        ("Nordic / Cool Temperate", "Dfb", "Europe"),
    "Helsinki":    ("Nordic / Cool Temperate", "Dfb", "Europe"),
    "Stockholm":   ("Nordic / Cool Temperate", "Dfb", "Europe"),
    "Copenhagen":  ("Nordic / Cool Temperate", "Cfb", "Europe"),
    # Temperate Oceanic (Cfb)
    "London":      ("Temperate Oceanic", "Cfb", "Europe"),
    "Paris":       ("Temperate Oceanic", "Cfb", "Europe"),
    "Berlin":      ("Temperate Oceanic", "Cfb", "Europe"),
    "Amsterdam":   ("Temperate Oceanic", "Cfb", "Europe"),
    "Rotterdam":   ("Temperate Oceanic", "Cfb", "Europe"),
    "Hamburg":     ("Temperate Oceanic", "Cfb", "Europe"),
    "Frankfurt":   ("Temperate Oceanic", "Cfb", "Europe"),
    "Cologne":     ("Temperate Oceanic", "Cfb", "Europe"),
    "Eindhoven":   ("Temperate Oceanic", "Cfb", "Europe"),
    "Prague":      ("Temperate Oceanic", "Cfb", "Europe"),
    "Vienna":      ("Temperate Oceanic", "Cfb", "Europe"),
    "Auckland":    ("Temperate Oceanic", "Cfb", "Oceania"),
    "Melbourne":   ("Temperate Oceanic", "Cfb", "Oceania"),
    # Humid Continental (Dfa / Dfb)
    "Chicago":     ("Humid Continental", "Dfa", "North America"),
    "Boston":      ("Humid Continental", "Dfa", "North America"),
    "Warsaw":      ("Humid Continental", "Dfb", "Europe"),
    # Humid Subtropical (Cfa)
    "New York":    ("Humid Subtropical", "Cfa", "North America"),
    "Washington":  ("Humid Subtropical", "Cfa", "North America"),
    "Austin":      ("Humid Subtropical", "Cfa", "North America"),
    "Tokyo":       ("Humid Subtropical", "Cfa", "Asia"),
    "Gold Coast":  ("Humid Subtropical", "Cfa", "Oceania"),
    "Sydney":      ("Humid Subtropical", "Cfa", "Oceania"),
    # Mediterranean / Warm (Csa)
    "Valencia":    ("Mediterranean / Warm", "Csa", "Europe"),
    "Barcelona":   ("Mediterranean / Warm", "Csa", "Europe"),
    "Madrid":      ("Mediterranean / Warm", "Csa", "Europe"),
    "Athens":      ("Mediterranean / Warm", "Csa", "Europe"),
    # Highland Subtropical (Cwb, 2,240m elevation)
    "Mexico City": ("Highland Subtropical", "Cwb", "North America"),
    # Tropical & Hot Arid (As / Af / BWh)
    "Honolulu":    ("Tropical / Hot Arid", "As",  "Oceania"),
    "Singapore":   ("Tropical / Hot Arid", "Af",  "Asia"),
    "Dubai":       ("Tropical / Hot Arid", "BWh", "Asia"),
}

# Verified race wave span estimates (minutes between Mass Wave 1 and final wave;
# sensitivity analysis +/-50% & zero-wave performed in Steps 03-04)
WAVE_SPAN_MIN = {
    "New York": 140,    # edition-specific below: 60 (<=2013), 70 (2014-19), 140 (2021+)
    "Boston": 75,       # edition-specific below: 40 (<=2013, 3 waves), 75 (2014+, 4 waves), 120 (2021 rolling)
    "Chicago": 65,      # edition-specific below: 25 (<=2008), 30 (2009-2013), 65 (2014+, 3 waves)
    "London": 85,       # staggered mass waves ~09:30-10:55
    "Berlin": 65,       # 4 waves, 09:15-10:20
    "Paris": 100,       # SAS waves
    "Tokyo": 35,
    "Valencia": 50,
    "Amsterdam": 40,
    "Rotterdam": 40,
    "Washington": 45,
    "Hamburg": 35,
    "Copenhagen": 30,
    "Madrid": 40,
    "Athens": 50,
    "Honolulu": 25,
    "Gold Coast": 25,
    "Barcelona": 35,
    "Stockholm": 30,
    "Mexico City": 50,
    "Singapore": 30,
    "Dubai": 20,
}

# Representative airport METAR stations archived at Iowa Environmental Mesonet (IEM)
AIRPORT_STATION = {
    "Boston": "BOS", "Chicago": "ORD", "New York": "JFK", "Washington": "DCA",
    "Austin": "AUS", "Honolulu": "HNL", "Berlin": "EDDB", "London": "EGLL",
    "Paris": "LFPG", "Amsterdam": "EHAM", "Rotterdam": "EHRD", "Madrid": "LEMD",
    "Valencia": "LEVC", "Barcelona": "LEBL", "Athens": "LGAV", "Hamburg": "EDDH",
    "Frankfurt": "EDDF", "Copenhagen": "EKCH", "Stockholm": "ESSA", "Oslo": "ENGM",
    "Helsinki": "EFHK", "Warsaw": "EPWA", "Prague": "LKPR", "Vienna": "LOWW",
    "Tokyo": "RJTT", "Singapore": "WSSS", "Dubai": "OMDB", "Gold Coast": "YBCG",
    "Sydney": "YSSY", "Auckland": "NZAA", "Melbourne": "YMML", "Mexico City": "MMMX",
    "Cologne": "EDDK", "Eindhoven": "EHEH",
}

# Administratively halted editions (major race-day operational disruption)
HALTED_EDITIONS = {
    ("Chicago", 2007): "Heat-related administrative halt at ~3.5h; runners diverted/instructed to walk",
    ("Boston", 2013):  "Security/bombing halt at ~4h09m (~40 km); late field truncated",
}

# Additional pandemic-restricted edition held in its traditional month (union with programmatic shift detector)
COVID_MANUAL_RESTRICTED = {
    ("Warsaw", 2020),  # Pandemic-restricted small-field September 2020 edition (n~760)
}

HMS_REGEX = re.compile(r"^\s*(\d{1,2}):([0-5]\d):([0-5]\d)(?:\.\d+)?\s*$")
PLACEHOLDER_NAMES = {
    "anonymous", "unknown", "runner", "noname", "no name", "n a", "na", "nn",
    "none", "private", "participant", "withheld", "hidden", "athlete", "competitor",
    "null", "missing", "unassigned", "anon", "name withheld",
}


def resolve_mass_wave1_start(city: str, year: int, raw_start: str) -> tuple:
    """
    Standardize t0 strictly to Mass Participation Wave 1 start time (local HH:MM).
    Asserts raw_start is non-null (zero silent '08:00' fallbacks).
    Corrects known Pace Notes metadata entries that recorded wheelchair / pro-women starts
    instead of Mass Wave 1 in Boston/NYC/London/Paris, documenting exact provenance per edition.
    """
    assert pd.notna(raw_start) and str(raw_start).strip() != "", f"Missing raw start_local for {city} {year}!"
    raw = str(raw_start).strip()
    if city == "Boston":
        if year == 2021:
            return ("09:00", "BAA 2021 Oct rolling mass start (09:00)")
        return ("10:00", f"BAA official Mass Wave 1 (10:00; raw CORE {raw} was wheelchair/mobility)")
    if city == "New York":
        if year <= 2013:
            return ("09:40", f"NYRR official Mass Wave 1 2008-2013 (09:40; raw CORE {raw} was wheelchair/pro women)")
        elif year <= 2019:
            return ("09:50", f"NYRR official Mass Wave 1 2014-2019 (09:50; raw CORE {raw} was wheelchair/pro women)")
        else:
            return ("09:10", f"NYRR official Mass Wave 1 2021-2025 (09:10; raw CORE {raw} was wheelchair/pro women)")
    if city == "London":
        if year == 2019:
            return ("10:10", f"London Marathon 2019 Mass Start (10:10; raw CORE {raw})")
        return (raw, f"Pace Notes CORE / London Marathon {year} mass start ({raw})")
    if city == "Paris":
        if year >= 2021:
            return ("08:00", f"Paris Marathon {year} Mass SAS Preferentiel start (08:00; raw CORE {raw})")
        return (raw, f"Pace Notes CORE / Paris Marathon {year} Mass SAS start ({raw})")
    return (raw, f"Pace Notes CORE edition start_local ({raw})")


def resolve_wave_span(city: str, year: int) -> float:
    """Wave span estimate (minutes between Wave 1 and final wave), edition-aware for NYC/Boston/Chicago."""
    if city == "New York":
        if year <= 2013:
            return 60.0   # 3 waves 09:40-10:40
        elif year <= 2019:
            return 70.0   # 4 waves 09:50-11:00
        return 140.0      # 5 waves 09:10-11:30
    if city == "Boston":
        if year == 2021:
            return 120.0  # COVID rolling start
        if year <= 2013:
            return 40.0   # 3-wave era (10:00-10:40; 4th wave introduced 2014)
        return 75.0       # 4-wave era (2014+, 10:00-11:15)
    if city == "Chicago":
        if year <= 2008:
            return 25.0   # Single-start corral era
        if year <= 2013:
            return 30.0   # 2-wave era (07:30-08:00)
        return 65.0       # 3-wave era (2014+, 07:30-08:35)
    return float(WAVE_SPAN_MIN.get(city, 25.0))


def parse_hms_series_strict(s: pd.Series, max_sec: float = 64800.0) -> tuple:
    """
    Strict HH:MM:SS unique-value LUT parser -> (float32 seconds array, n_non_null, n_parse_fail).
    Rejects non-HH:MM:SS strings (preventing nanosecond mis-parsing) and returns audit counts.
    """
    non_null_mask = s.notna() & (s.astype(str).str.strip() != "")
    n_non_null = int(non_null_mask.sum())
    uniq = s[non_null_mask].unique()
    if len(uniq) == 0:
        return np.full(len(s), np.nan, dtype=np.float32), 0, 0
    lut = {}
    bad_vals = set()
    for val in uniq:
        m = HMS_REGEX.match(str(val))
        if m:
            sec = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
            if 0 < sec <= max_sec:
                lut[val] = np.float32(sec)
            else:
                lut[val] = np.float32(np.nan)
                bad_vals.add(val)
        else:
            lut[val] = np.float32(np.nan)
            bad_vals.add(val)
    arr = s.map(lut).to_numpy(dtype=np.float32)
    n_parse_fail = int(s[non_null_mask].isin(bad_vals).sum()) if bad_vals else 0
    return arr, n_non_null, n_parse_fail


# Regexes for comprehensive European/global age-group parsing
RE_YOB_RANGE = re.compile(r"(19\d{2}|20[01]\d)\s*[-–]\s*(19\d{2}|20[01]\d)")
RE_YOB_EXACT4 = re.compile(r"(?<!\d)(19[2-9]\d|200\d)(?!\d)")
RE_YOB_SHORT2 = re.compile(r"\bYOB\s*(\d{2})\b", re.IGNORECASE)
RE_AGE_RANGE = re.compile(r"(?<!\d)(\d{1,2})\s*(?:[-–]|\ba\b)\s*(\d{2})(?!\d)", re.IGNORECASE)
RE_COMPACT4 = re.compile(r"^[MFKW]\s*(\d{2})(\d{2})$", re.IGNORECASE)
RE_OPEN_PLUS = re.compile(r"(?<!\d)(\d{2})\s*\+")
RE_AND_OVER = re.compile(r"(?<!\d)(\d{2})\s*(?:a[nñ]os\s*)?(?:y\s*m[aá]s|and\s*(?:over|older))", re.IGNORECASE)
RE_AND_UNDER = re.compile(r"(?<!\d)(\d{2})\s*(?:and|&)\s*(?:under|younger)", re.IGNORECASE)
RE_UNDER = re.compile(r"(?:^(?:[MFWK]\s*-?\s*)?(?:UNDER|J?U)\s*-?\s*(18|20|23)$|\b(?:J?U|S)\s*(18|20|23)\b)", re.IGNORECASE)
RE_JUGEND = re.compile(r"^[MW]?J[AB]$", re.IGNORECASE)
RE_FINNISH_10YR = re.compile(r"(?:Miehet|Naiset)\s+(\d{2})\s+vuotta", re.IGNORECASE)
RE_SINGLE_BOUND = re.compile(
    r"^(?:(?:[MFWKVNH]\s*[-/]\s*)?[MFWKVNH]\s*[-]?\s*)?(18|20|25|30|35|40|45|50|55|60|65|70|75|80|85)$",
    re.IGNORECASE,
)
RE_HAUPTKLASSE = re.compile(r"^(?:H|HK|MH|WH|MHK|WHK)$", re.IGNORECASE)
RE_UNDECODED_LETTER_CAT = re.compile(r"^[A-LN-Z]\s*-\s*[MF]$", re.IGNORECASE)
RE_MINOR_LT18 = re.compile(r"^(?:[MF]\s*14\s*-|U1[4567]|<18)", re.IGNORECASE)


def parse_single_age_label(raw_str: str, year: int, city: str) -> tuple:
    """
    Parse one raw age_group label -> (age_clean_float, age_band_width_float, age_source_str).
    Age source taxonomy:
      - 'exact_yob': exact birth year recovered (Athens '1976 (M40)', Stockholm 'YOB 94') -> width = 0
      - 'narrow_group_le5': bounded range with width <= 5 yr (eligible for repeat-runner linkage)
      - 'wide_group_gt5': bounded range with width > 5 yr (used for age_band ONLY; excluded from linkage!)
      - 'undecoded_bounded_category': letter-coded bounded categories lacking verified official decoding (e.g. Madrid C-M/D-M/E-M/F-M)
      - 'open_unbounded_category': open/senior/all-ages adult categories (e.g. Dutch Msen/Vsen, Helsinki M/N, Czech MAM/WAM, Sen-M)
    """
    s = raw_str.strip()
    if not s:
        return (np.nan, np.nan, "missing")

    # 1. Explicit 4-digit birth-year range (Hamburg: 'M/W 45 1966-1970', 'MH/WH 1996-2005')
    m = RE_YOB_RANGE.search(s)
    if m:
        y1, y2 = int(m.group(1)), int(m.group(2))
        lo_y, hi_y = min(y1, y2), max(y1, y2)
        age_lo = year - hi_y
        age_hi = year - lo_y
        mid = 0.5 * (age_lo + age_hi)
        w = float(hi_y - lo_y)
        if 14.0 <= mid <= 95.0:
            return (mid, w, "narrow_group_le5" if w <= 5.0 else "wide_group_gt5")

    # 2. Exact 4-digit birth year (Athens: '1976 (M40)')
    m = RE_YOB_EXACT4.search(s)
    if m:
        byr = int(m.group(1))
        age = float(year - byr)
        if 14.0 <= age <= 95.0:
            return (age, 0.0, "exact_yob")

    # 3. Exact 2-digit YOB (Stockholm: 'YOB 94', 'YOB 02')
    m = RE_YOB_SHORT2.search(s)
    if m:
        yy = int(m.group(1))
        byr = (2000 + yy) if yy <= (year % 100) - 14 else (1900 + yy)
        age = float(year - byr)
        if 14.0 <= age <= 95.0:
            return (age, 0.0, "exact_yob")

    # 4. Standard two-bound age range ('35-39', '18-39', 'M24-34', '35 a 39', '18 a 34')
    m = RE_AGE_RANGE.search(s)
    if m:
        lo, hi = int(m.group(1)), int(m.group(2))
        if hi > lo and hi <= 99:
            if lo < 14 and hi >= 18:
                lo = 18  # e.g. '00-34' -> [18, 34]
            if lo >= 14:
                mid = 0.5 * (lo + hi)
                w = float(hi - lo)
                if 14.0 <= mid <= 95.0:
                    return (mid, w, "narrow_group_le5" if w <= 5.0 else "wide_group_gt5")

    # 5. Compact 4-digit range (Auckland: 'M3539', 'M1834', 'M0034', 'M7599')
    m = RE_COMPACT4.match(s)
    if m:
        lo, hi = int(m.group(1)), int(m.group(2))
        if lo == 0 and hi == 34:
            return (26.0, 16.0, "wide_group_gt5")
        if hi == 99 and 60 <= lo <= 90:
            return (lo + 2.5, 15.0, "wide_group_gt5")
        if 14 <= lo < hi <= 95:
            mid = 0.5 * (lo + hi)
            w = float(hi - lo)
            return (mid, w, "narrow_group_le5" if w <= 5.0 else "wide_group_gt5")

    # 6. Finnish 10-year named categories ('Miehet 40 vuotta', 'Naiset 50 vuotta')
    m = RE_FINNISH_10YR.search(s)
    if m:
        k = int(m.group(1))
        if 30 <= k <= 80:
            return (k + 4.5, 9.0, "wide_group_gt5")

    # 7. Single-bound athletics classes (Berlin '40'/'M40', Rotterdam/Cologne/Valencia/Prague 'M35'/'W40'/'V40',
    #    Warsaw 10-yr 'M20'/'M30'/'M40'/'K30'/'M18')
    m = RE_SINGLE_BOUND.match(s)
    if m:
        k = int(m.group(1))
        if city == "Warsaw":
            if k == 18:
                return (18.5, 1.0, "narrow_group_le5")
            # Warsaw uses 10-yr decade classes (M20=20-29, M30=30-39, M40=40-49, ...)
            return (k + 4.5, 9.0, "wide_group_gt5")
        else:
            # Standard World Athletics / DLV / Dutch / Spanish / Czech 5-yr Masters classes (k .. k+4)
            if k >= 25:
                return (k + 2.0, 4.0, "narrow_group_le5")
            if k == 20:
                return (24.5, 9.0, "wide_group_gt5")  # 20-29
            if k == 18:
                return (18.5, 1.0, "narrow_group_le5")

    # 8. German DLV Hauptklasse (20-29 -> midpoint 24.5, width 9, wide_group_gt5: fixes MNAR young-runner omission!)
    if RE_HAUPTKLASSE.match(s):
        return (24.5, 9.0, "wide_group_gt5")

    # 9. Open-ended senior ('70+', '65 años y más', '70 and over') or youth ('19 and under', 'M-UNDER23', 'MJU20', 'MJA/JA/WJA')
    m = RE_OPEN_PLUS.search(s)
    if m:
        k = int(m.group(1))
        if 60 <= k <= 90:
            return (k + 2.5, 15.0, "wide_group_gt5")

    m = RE_AND_OVER.search(s)
    if m:
        k = int(m.group(1))
        if 60 <= k <= 90:
            return (k + 2.5, 15.0, "wide_group_gt5")

    m = RE_AND_UNDER.search(s)
    if m:
        hi = int(m.group(1))
        if 15 <= hi <= 23:
            lo = max(16, hi - 3)
            return (0.5 * (lo + hi), float(hi - lo), "wide_group_gt5")  # excluded from linkage; bounded for age_band

    m = RE_UNDER.search(s)
    if m:
        u = int(m.group(1) or m.group(2))
        mid_map = {18: 17.5, 20: 18.5, 23: 21.0}
        return (mid_map[u], 6.0, "wide_group_gt5")  # conservative: wide_group_gt5 (excluded from linkage)

    if RE_JUGEND.match(s):
        # German DLV Jugend A/B (MJA/JA/WJA = U20) -> conservative wide_group_gt5 (excluded from linkage)
        return (18.5, 6.0, "wide_group_gt5")

    if RE_UNDECODED_LETTER_CAT.match(s):
        return (np.nan, np.nan, "undecoded_bounded_category")

    return (np.nan, np.nan, "open_unbounded_category")


def parse_age_comprehensive(
    age_s: pd.Series,
    ag_s: pd.Series,
    yr_s: pd.Series,
    city_s: pd.Series,
) -> tuple:
    """
    Vectorized lookup-table global age & band-width parser across 5M+ rows.
    Returns: (age_clean[float32], age_band_width[float32], age_source[object])
    """
    n = len(age_s)
    age_num = pd.to_numeric(age_s, errors="coerce").to_numpy(dtype=np.float32)
    age_num[(age_num < 14.0) | (age_num > 95.0)] = np.nan
    has_exact = np.isfinite(age_num)

    age_out = np.where(has_exact, age_num, np.nan).astype(np.float32)
    width_out = np.where(has_exact, 0.0, np.nan).astype(np.float32)
    src_out = np.where(has_exact, "exact_age", "missing").astype(object)

    need_mask = (~has_exact) & ag_s.notna()
    if need_mask.any():
        idx_need = np.where(need_mask.to_numpy())[0]
        # Deduplicate on (city, year, age_group_str) for instant LUT parsing over 5M rows
        sub_keys = pd.DataFrame({
            "city": city_s.iloc[idx_need].astype(str).to_numpy(),
            "year": yr_s.iloc[idx_need].to_numpy(dtype=np.int32),
            "ag": ag_s.iloc[idx_need].astype(str).to_numpy(),
        })
        uniq_df = sub_keys.drop_duplicates().reset_index(drop=True)
        parsed = [
            parse_single_age_label(r.ag, int(r.year), r.city)
            for r in uniq_df.itertuples(index=False)
        ]
        uniq_df["a_val"] = np.array([p[0] for p in parsed], dtype=np.float32)
        uniq_df["w_val"] = np.array([p[1] for p in parsed], dtype=np.float32)
        uniq_df["s_val"] = np.array([p[2] for p in parsed], dtype=object)

        merged = sub_keys.merge(uniq_df, on=["city", "year", "ag"], how="left")
        age_out[idx_need] = merged["a_val"].to_numpy(dtype=np.float32)
        width_out[idx_need] = merged["w_val"].to_numpy(dtype=np.float32)
        src_out[idx_need] = merged["s_val"].to_numpy(dtype=object)

    return age_out, width_out, src_out


def normalize_runner_names(name_series: pd.Series) -> np.ndarray:
    """
    Full-Unicode script-preserving name canonicalization:
      - NFKD normalization stripping combining diacritics (category != 'Mn') WITHOUT ASCII truncation!
        (Preserves Greek, Japanese, Cyrillic, etc. scripts while folding é->e, ö->o.)
      - Casefold, reject names containing digits or matching placeholder blacklist
      - Handle 'Last, First' and sort tokens alphabetically so 'SMITH John' == 'John Smith'
    """
    uniq = name_series.dropna().unique()
    lut = {}
    re_digits = re.compile(r"\d")
    re_sep = re.compile(r"[^\w\s]+", flags=re.UNICODE)
    re_ws = re.compile(r"\s+")
    for raw in uniq:
        s = str(raw).strip()
        if not s or re_digits.search(s):
            lut[raw] = ""
            continue
        # Strip combining diacritics while preserving non-Latin Unicode letters!
        s = "".join(ch for ch in unicodedata.normalize("NFKD", s) if unicodedata.category(ch) != "Mn")
        s = s.casefold()
        s = s.replace("_", " ")
        s = re_sep.sub(" ", s)
        s = re_ws.sub(" ", s).strip()
        if not s or s in PLACEHOLDER_NAMES:
            lut[raw] = ""
            continue
        tokens = sorted(t for t in s.split(" ") if len(t) >= 1)
        if not tokens:
            lut[raw] = ""
            continue
        canon = " ".join(tokens)
        if canon in PLACEHOLDER_NAMES or len(canon.replace(" ", "")) < 4:
            lut[raw] = ""
        else:
            lut[raw] = canon
    return name_series.map(lut).fillna("").to_numpy(dtype=object)


def build_exact_runner_hashes(
    df: pd.DataFrame,
    name_norm: np.ndarray,
) -> tuple:
    """
    Exact-first, width-restricted, Unicode-preserving repeat-runner linkage + empirical validation:
      1. Requires len(name_norm) >= 4 (non-placeholder, zero digits), known sex (M/F), AND
         age_band_width <= 5 (exact_age, exact_yob, or narrow_group_le5 ONLY!).
      2. Deterministic mergesort + EXACT-FIRST clustering (ZERO narrow-band bridging of exact-age records!):
           - Exact rows (width==0) clustered first with step tol = 1 yr and strict span <= 2 yr (exact span >2 split/reset).
           - Narrow-band rows (width 1..5) attach to an exact sub-cluster ONLY if compatible (|byr - center| <= 2 and
             combined span <= 4) with UNIQUELY ONE exact sub-cluster; if compatible with >=2 exact sub-clusters
             (ambiguous bridge), hash is zeroed (0). Unattached narrow rows cluster among themselves (tol=2, span<=4).
           - Hard mathematical assert verifies ZERO non-zero hashes contain exact-age records spanning >2 yr!
      3. Strips ALL within-edition duplicate hashes (homonym collision or duplicate record).
      4. Empirically validates BOTH same-course AND cross-city adjacent repeat-runner |Delta pace_1st| vs random
         same-sex controls, reporting control tail P(|dPace|>1.5), false-link upper bound f <= tail_linked/tail_ctrl,
         and true DISTINCT-PERSON name frequency stratification (unique 1-person vs 2-4 vs >=5 distinct persons)!
    """
    n = len(df)
    age_arr = df["age_clean"].to_numpy(dtype=np.float64)
    w_arr = df["age_band_width"].to_numpy(dtype=np.float64)
    yr_arr = df["year"].to_numpy(dtype=np.int32)
    sex_arr = df["sex"].astype(str).to_numpy()
    ed_arr = df["edition_id"].to_numpy(dtype=np.int32)
    city_arr = df["city"].astype(str).to_numpy()
    pace1_arr = (df["t_half_proj"].to_numpy(dtype=np.float64) / 21.0975) / 60.0  # min/km

    is_exact_age = np.isfinite(w_arr) & (w_arr == 0.0)
    is_narrow_band = np.isfinite(w_arr) & (w_arr > 0.0) & (w_arr <= 5.0)
    is_wide_band = np.isfinite(w_arr) & (w_arr > 5.0)
    has_name = (pd.Series(name_norm).str.len().to_numpy() >= 4)

    valid_mask = (
        np.isfinite(age_arr) &
        np.isfinite(w_arr) & (w_arr <= 5.0) &
        has_name &
        np.isin(sex_arr, ["M", "F"])
    )
    est_byr = np.where(valid_mask, np.rint(yr_arr - age_arr), -9999).astype(np.int32)

    work = pd.DataFrame({
        "row_idx": np.arange(n, dtype=np.int64),
        "name": name_norm,
        "sex": sex_arr,
        "byr": est_byr,
        "exact": is_exact_age.astype(np.int8),
        "ed": ed_arr,
        "valid": valid_mask,
    })

    valid_work = work[work["valid"]].copy()
    ns_counts = valid_work.groupby(["name", "sex"])["row_idx"].transform("count")

    # Deterministic mergesort
    multi = valid_work[ns_counts >= 2].sort_values(
        ["name", "sex", "byr", "exact", "row_idx"], kind="mergesort"
    ).copy()

    # Classify each (name, sex) group in `multi` as pure-exact, pure-narrow, or mixed (both exact & narrow)
    grp_ex_min = multi.groupby(["name", "sex"])["exact"].transform("min").to_numpy()
    grp_ex_max = multi.groupby(["name", "sex"])["exact"].transform("max").to_numpy()
    is_pure_exact_grp = (grp_ex_min == 1)
    is_pure_narrow_grp = (grp_ex_max == 0)
    is_mixed_grp = (~is_pure_exact_grp) & (~is_pure_narrow_grp)

    final_byr = est_byr.copy()
    ambig_bridge = np.zeros(n, dtype=bool)
    exact_chains_reset = 0
    narrow_chains_reset = 0
    mixed_groups_processed = 0
    narrow_attached_exact = 0
    narrow_bridged_zeroed = 0

    # Fast vectorized single-linkage helper for pure-exact (tol=1, max_span=2) and pure-narrow (tol=2, max_span=4)
    def _cluster_pure(sub_df: pd.DataFrame, step_tol: int, max_span: int):
        if len(sub_df) == 0:
            return 0
        nm = sub_df["name"].to_numpy()
        sx = sub_df["sex"].to_numpy()
        by = sub_df["byr"].to_numpy()
        ri = sub_df["row_idx"].to_numpy()
        same_g = (nm[1:] == nm[:-1]) & (sx[1:] == sx[:-1])
        db = np.zeros(len(sub_df), dtype=np.int32)
        db[1:] = np.where(same_g, by[1:] - by[:-1], 9999)
        nc = np.zeros(len(sub_df), dtype=np.int64)
        nc[0] = 1
        nc[1:] = (~same_g) | (db[1:] > step_tol)
        cid = np.cumsum(nc)
        s_cid = pd.Series(by).groupby(cid)
        c_min = s_cid.transform("min").to_numpy()
        c_max = s_cid.transform("max").to_numpy()
        ok = (c_max - c_min) <= max_span
        canon = np.where(ok, np.rint(0.5 * (c_min + c_max)).astype(np.int32), by)
        final_byr[ri] = canon
        return int((~ok).sum())

    exact_chains_reset += _cluster_pure(multi[is_pure_exact_grp], step_tol=1, max_span=2)
    narrow_chains_reset += _cluster_pure(multi[is_pure_narrow_grp], step_tol=2, max_span=4)

    # Exact-first processing for mixed (name, sex) groups containing BOTH exact-age and narrow-band rows!
    mixed_df = multi[is_mixed_grp]
    if len(mixed_df) > 0:
        nm_m = mixed_df["name"].to_numpy()
        sx_m = mixed_df["sex"].to_numpy()
        by_m = mixed_df["byr"].to_numpy()
        ex_m = mixed_df["exact"].to_numpy()
        ri_m = mixed_df["row_idx"].to_numpy()
        grp_starts = np.flatnonzero(
            np.r_[True, (nm_m[1:] != nm_m[:-1]) | (sx_m[1:] != sx_m[:-1])]
        )
        grp_ends = np.r_[grp_starts[1:], len(mixed_df)]
        mixed_groups_processed = len(grp_starts)
        for gs, ge in zip(grp_starts, grp_ends):
            b_g = by_m[gs:ge]
            e_g = ex_m[gs:ge]
            r_g = ri_m[gs:ge]
            ex_pos = np.flatnonzero(e_g == 1)
            nr_pos = np.flatnonzero(e_g == 0)

            # Step A: cluster exact rows first (tol=1, strict span <= 2)
            ex_b = b_g[ex_pos]
            ex_r = r_g[ex_pos]
            ex_clusters = []  # list of (c_min, c_max, canon_byr, row_indices)
            c_start = 0
            for k in range(1, len(ex_b) + 1):
                if k == len(ex_b) or (ex_b[k] - ex_b[k - 1] > 1):
                    seg_b = ex_b[c_start:k]
                    seg_r = ex_r[c_start:k]
                    if int(seg_b[-1] - seg_b[0]) <= 2:
                        cb = int(np.rint(0.5 * (seg_b[0] + seg_b[-1])))
                        final_byr[seg_r] = cb
                        ex_clusters.append((int(seg_b[0]), int(seg_b[-1]), cb))
                    else:
                        # Split chained exact cluster by exact birth year (zero >2 yr exact span!)
                        exact_chains_reset += len(seg_b)
                        for ub in np.unique(seg_b):
                            m_u = (seg_b == ub)
                            final_byr[seg_r[m_u]] = int(ub)
                            ex_clusters.append((int(ub), int(ub), int(ub)))
                    c_start = k

            # Step B: attach narrow rows ONLY if uniquely compatible with ONE exact sub-cluster
            unattached_nr = []
            for idx_n in nr_pos:
                bn = int(b_g[idx_n])
                rn = int(r_g[idx_n])
                compat = [
                    cb for (cmin, cmax, cb) in ex_clusters
                    if abs(bn - cb) <= 2 and (max(cmax, bn) - min(cmin, bn)) <= 4
                ]
                # Deduplicate identical canonical targets
                compat_u = list(dict.fromkeys(compat))
                if len(compat_u) == 1:
                    final_byr[rn] = compat_u[0]
                    narrow_attached_exact += 1
                elif len(compat_u) >= 2:
                    ambig_bridge[rn] = True
                    narrow_bridged_zeroed += 1
                else:
                    unattached_nr.append((bn, rn))

            # Step C: cluster unattached narrow-only rows (tol=2, span<=4; avoid colliding with exact canon_byr)
            if unattached_nr:
                ex_canon_set = {cb for (_, _, cb) in ex_clusters}
                unattached_nr.sort(key=lambda x: (x[0], x[1]))
                u_b = [x[0] for x in unattached_nr]
                u_r = [x[1] for x in unattached_nr]
                us = 0
                for k in range(1, len(u_b) + 1):
                    if k == len(u_b) or (u_b[k] - u_b[k - 1] > 2):
                        sb = u_b[us:k]
                        sr = u_r[us:k]
                        if (sb[-1] - sb[0]) <= 4:
                            cb = int(np.rint(0.5 * (sb[0] + sb[-1])))
                            if cb in ex_canon_set:
                                for r_i in sr:
                                    ambig_bridge[r_i] = True
                                narrow_bridged_zeroed += len(sr)
                            else:
                                for r_i in sr:
                                    final_byr[r_i] = cb
                        else:
                            narrow_chains_reset += len(sb)
                            for b_i, r_i in zip(sb, sr):
                                if b_i in ex_canon_set:
                                    ambig_bridge[r_i] = True
                                    narrow_bridged_zeroed += 1
                                else:
                                    final_byr[r_i] = b_i
                        us = k

    # Deterministic 64-bit internal linkage hash (SipHash-2-4 via pandas.util.hash_pandas_object)
    h_df = pd.DataFrame({"n": name_norm, "s": sex_arr, "b": final_byr})
    h64 = pd.util.hash_pandas_object(h_df, index=False, hash_key="20261203MHS_V5__").to_numpy(dtype=np.uint64)
    runner_hash = np.where(valid_mask & (~ambig_bridge), h64, np.uint64(0))

    # Collision check: zero out ANY runner_hash appearing >=2 times in the SAME edition_id
    chk = pd.DataFrame({
        "rh": runner_hash, "ed": ed_arr, "year": yr_arr, "city": city_arr, "sex": sex_arr,
        "name": name_norm, "est_byr": est_byr, "final_byr": final_byr,
        "pace1": pace1_arr, "exact": is_exact_age, "narrow": is_narrow_band,
        "wide": is_wide_band, "valid_for_link": valid_mask,
        "ambig_bridge": ambig_bridge,
    })
    nz = chk["rh"] != 0
    dup_in_ed = nz & chk.duplicated(subset=["rh", "ed"], keep=False)
    colliding_hashes = set(chk.loc[dup_in_ed, "rh"].unique())
    is_collision = chk["rh"].isin(colliding_hashes).to_numpy()
    runner_hash = np.where(is_collision, np.uint64(0), runner_hash)

    chk["final_rh"] = runner_hash
    chk["was_collision"] = is_collision

    # Hard mathematical assertion: ZERO exact-age >2 yr bridging anywhere in non-zero hashes!
    ex_nz = chk[(chk["final_rh"] != 0) & (chk["exact"])]
    if len(ex_nz) > 0:
        ex_span = ex_nz.groupby("final_rh")["est_byr"].agg(lambda s: int(s.max() - s.min()))
        n_bad_span = int((ex_span > 2).sum())
        assert n_bad_span == 0, f"CRITICAL: Exact-age span >2 yr found in {n_bad_span} hashes!"

    # True DISTINCT-PERSON name frequency per (name, sex) (immune to same person running many times!)
    vw_chk = chk[chk["valid_for_link"]].copy()
    vw_chk["_person_key"] = np.where(
        vw_chk["final_rh"] != 0,
        "H_" + vw_chk["final_rh"].astype(str),
        "Z_" + vw_chk["est_byr"].astype(str) + "_" + vw_chk["ed"].astype(str),
    )
    # Distinct persons = distinct final_rh (non-zero) + distinct zeroed/colliding clusters; also track max within-ed count
    n_dist_keys = vw_chk.groupby(["name", "sex"])["_person_key"].nunique()
    # For colliding hashes, each within-edition collision guarantees >=2 distinct people even if only 1 byr
    ed_ns_max = vw_chk.groupby(["name", "sex", "ed"]).size().groupby(level=[0, 1]).max()
    n_persons_map = pd.concat([n_dist_keys.rename("dk"), ed_ns_max.rename("em")], axis=1).max(axis=1)
    chk["n_persons_ns"] = 0
    vw_idx = chk.index[chk["valid_for_link"]]
    chk.loc[vw_idx, "n_persons_ns"] = pd.MultiIndex.from_arrays(
        [chk.loc[vw_idx, "name"], chk.loc[vw_idx, "sex"]]
    ).map(n_persons_map).fillna(1).astype(np.int32).to_numpy()
    del vw_chk

    ed_per_rh = chk[chk["final_rh"] != 0].groupby("final_rh")["ed"].nunique()
    repeat_rhs = set(ed_per_rh[ed_per_rh >= 2].index)
    chk["is_repeat_row"] = chk["final_rh"].isin(repeat_rhs)

    # Decompose repeat runners into same-course (>=2 eds in same city) vs cross-city-only
    rc_ed_cnt = chk[chk["is_repeat_row"]].groupby(["final_rh", "city"])["ed"].nunique()
    same_city_rhs = set(rc_ed_cnt[rc_ed_cnt >= 2].index.get_level_values(0).unique())
    cross_only_rhs = repeat_rhs - same_city_rhs

    # Empirical Linkage Validation: BOTH same-city AND cross-city adjacent pairs
    rep_df = chk[chk["is_repeat_row"]].sort_values(["final_rh", "city", "year", "ed"], kind="mergesort")
    same_rc = (
        (rep_df["final_rh"].to_numpy()[1:] == rep_df["final_rh"].to_numpy()[:-1]) &
        (rep_df["city"].to_numpy()[1:] == rep_df["city"].to_numpy()[:-1])
    )
    pair_dpace = np.abs(rep_df["pace1"].to_numpy()[1:][same_rc] - rep_df["pace1"].to_numpy()[:-1][same_rc])
    pair_city = rep_df["city"].to_numpy()[1:][same_rc]
    pair_exact = rep_df["exact"].to_numpy()[1:][same_rc] & rep_df["exact"].to_numpy()[:-1][same_rc]
    pair_npers = rep_df["n_persons_ns"].to_numpy()[1:][same_rc]
    pairs_tbl = pd.DataFrame({
        "city": pair_city, "dpace": pair_dpace, "both_exact": pair_exact, "n_persons": pair_npers
    })

    # Cross-city adjacent pairs (sorted chronologically by year, ed within runner!)
    rep_time = chk[chk["is_repeat_row"]].sort_values(["final_rh", "year", "ed"], kind="mergesort")
    cross_rc = (
        (rep_time["final_rh"].to_numpy()[1:] == rep_time["final_rh"].to_numpy()[:-1]) &
        (rep_time["city"].to_numpy()[1:] != rep_time["city"].to_numpy()[:-1])
    )
    xc_dpace = np.abs(rep_time["pace1"].to_numpy()[1:][cross_rc] - rep_time["pace1"].to_numpy()[:-1][cross_rc])
    xc_exact = rep_time["exact"].to_numpy()[1:][cross_rc] & rep_time["exact"].to_numpy()[:-1][cross_rc]
    xc_npers = rep_time["n_persons_ns"].to_numpy()[1:][cross_rc]

    # Random same-city same-sex AND cross-city same-sex control pairs (reporting BOTH median & tail >1.5!)
    rng_ctrl = np.random.default_rng(42)
    ctrl_by_city = {}
    ctrl_tail_by_city = {}
    ctrl_all = []
    for c_name, cg in chk[chk["sex"].isin(["M", "F"])].groupby("city"):
        c_diffs = []
        for sx_val in ["M", "F"]:
            p_arr = cg.loc[cg["sex"] == sx_val, "pace1"].to_numpy()
            if len(p_arr) >= 50:
                k_draw = min(4000, len(p_arr))
                i1 = rng_ctrl.integers(0, len(p_arr), size=k_draw)
                i2 = rng_ctrl.integers(0, len(p_arr), size=k_draw)
                c_diffs.append(np.abs(p_arr[i1] - p_arr[i2]))
        if c_diffs:
            cd = np.concatenate(c_diffs)
            ctrl_by_city[c_name] = float(np.median(cd))
            ctrl_tail_by_city[c_name] = float((cd > 1.5).mean() * 100.0)
            ctrl_all.append(cd)
    ctrl_all_arr = np.concatenate(ctrl_all) if ctrl_all else np.array([np.nan])
    ctrl_global_med = float(np.median(ctrl_all_arr))
    ctrl_global_tail = float((ctrl_all_arr > 1.5).mean() * 100.0)

    # Cross-city random same-sex control
    xc_ctrl_diffs = []
    for sx_val in ["M", "F"]:
        sub_sx = chk[chk["sex"] == sx_val]
        p_arr = sub_sx["pace1"].to_numpy()
        c_arr = sub_sx["city"].to_numpy()
        if len(p_arr) >= 1000:
            i1 = rng_ctrl.integers(0, len(p_arr), size=40000)
            i2 = rng_ctrl.integers(0, len(p_arr), size=40000)
            diff_c = (c_arr[i1] != c_arr[i2])
            xc_ctrl_diffs.append(np.abs(p_arr[i1[diff_c]] - p_arr[i2[diff_c]]))
    xc_ctrl_arr = np.concatenate(xc_ctrl_diffs) if xc_ctrl_diffs else ctrl_all_arr
    xc_ctrl_med = float(np.median(xc_ctrl_arr))
    xc_ctrl_tail = float((xc_ctrl_arr > 1.5).mean() * 100.0)

    pair_city_stats = pairs_tbl.groupby("city").agg(
        n_linked_pairs=("dpace", "count"),
        med_abs_dpace_linked=("dpace", "median"),
        pct_linked_dpace_gt1p5=("dpace", lambda s: float((s > 1.5).mean() * 100.0)),
    ).reset_index()

    audit = chk.groupby("city").agg(
        total_rows=("ed", "count"),
        eligible_age_name_sex=("valid_for_link", "sum"),
        n_exact_age_yob=("exact", "sum"),
        n_narrow_band_le5=("narrow", "sum"),
        n_wide_band_excluded=("wide", "sum"),
        ambig_bridge_zeroed=("ambig_bridge", "sum"),
        collision_rows_zeroed=("was_collision", "sum"),
        repeat_rows=("is_repeat_row", "sum"),
        unique_repeat_runners=("final_rh", lambda s: int(s[s.isin(repeat_rhs)].nunique())),
    ).reset_index().merge(pair_city_stats, on="city", how="left")

    audit["eligible_pct"] = (100.0 * audit["eligible_age_name_sex"] / audit["total_rows"]).round(2)
    audit["exact_age_yob_pct"] = (100.0 * audit["n_exact_age_yob"] / audit["total_rows"]).round(2)
    audit["narrow_band_le5_pct"] = (100.0 * audit["n_narrow_band_le5"] / audit["total_rows"]).round(2)
    audit["wide_band_excl_pct"] = (100.0 * audit["n_wide_band_excluded"] / audit["total_rows"]).round(2)
    audit["collision_pct_of_elig"] = (100.0 * audit["collision_rows_zeroed"] / np.maximum(audit["eligible_age_name_sex"], 1)).round(3)
    audit["repeat_pct"] = (100.0 * audit["repeat_rows"] / audit["total_rows"]).round(2)
    audit["n_linked_pairs"] = audit["n_linked_pairs"].fillna(0).astype(int)
    audit["med_abs_dpace_linked"] = audit["med_abs_dpace_linked"].round(3)
    audit["med_abs_dpace_ctrl"] = audit["city"].map(ctrl_by_city).round(3)
    audit["pct_linked_dpace_gt1p5"] = audit["pct_linked_dpace_gt1p5"].round(2)
    audit["pct_ctrl_dpace_gt1p5"] = audit["city"].map(ctrl_tail_by_city).round(2)
    audit["false_link_upper_bound_pct"] = (
        100.0 * audit["pct_linked_dpace_gt1p5"] / np.maximum(audit["pct_ctrl_dpace_gt1p5"], 0.1)
    ).clip(upper=100.0).round(2)
    audit = audit.sort_values("total_rows", ascending=False).reset_index(drop=True)

    # Append Global Summary + Stratified Empirical Quality Rows (true distinct-person freq + cross-city!)
    gl_tail = float((pairs_tbl["dpace"] > 1.5).mean() * 100.0) if len(pairs_tbl) else np.nan
    summary_rows = [{
        "city": f"ALL_CITIES_GLOBAL (same_course={len(same_city_rhs):,}, cross_only={len(cross_only_rhs):,})",
        "total_rows": int(len(chk)),
        "eligible_age_name_sex": int(chk["valid_for_link"].sum()),
        "n_exact_age_yob": int(chk["exact"].sum()),
        "n_narrow_band_le5": int(chk["narrow"].sum()),
        "n_wide_band_excluded": int(chk["wide"].sum()),
        "ambig_bridge_zeroed": int(chk["ambig_bridge"].sum()),
        "collision_rows_zeroed": int(chk["was_collision"].sum()),
        "repeat_rows": int(chk["is_repeat_row"].sum()),
        "unique_repeat_runners": int(len(repeat_rhs)),
        "eligible_pct": round(100.0 * float(chk["valid_for_link"].mean()), 2),
        "exact_age_yob_pct": round(100.0 * float(chk["exact"].mean()), 2),
        "narrow_band_le5_pct": round(100.0 * float(chk["narrow"].mean()), 2),
        "wide_band_excl_pct": round(100.0 * float(chk["wide"].mean()), 2),
        "collision_pct_of_elig": round(100.0 * float(chk["was_collision"].sum()) / max(int(chk["valid_for_link"].sum()), 1), 3),
        "repeat_pct": round(100.0 * float(chk["is_repeat_row"].mean()), 2),
        "n_linked_pairs": int(len(pairs_tbl)),
        "med_abs_dpace_linked": round(float(pairs_tbl["dpace"].median()), 3) if len(pairs_tbl) else np.nan,
        "med_abs_dpace_ctrl": round(ctrl_global_med, 3),
        "pct_linked_dpace_gt1p5": round(gl_tail, 2) if np.isfinite(gl_tail) else np.nan,
        "pct_ctrl_dpace_gt1p5": round(ctrl_global_tail, 2),
        "false_link_upper_bound_pct": round(min(100.0, 100.0 * gl_tail / max(ctrl_global_tail, 0.1)), 2) if np.isfinite(gl_tail) else np.nan,
    }]

    def _add_strat(lbl, dp_arr, c_med, c_tail):
        if len(dp_arr) == 0:
            return
        lt = float((dp_arr > 1.5).mean() * 100.0)
        summary_rows.append({
            "city": lbl,
            "total_rows": 0, "eligible_age_name_sex": 0, "n_exact_age_yob": 0,
            "n_narrow_band_le5": 0, "n_wide_band_excluded": 0, "ambig_bridge_zeroed": 0,
            "collision_rows_zeroed": 0, "repeat_rows": 0, "unique_repeat_runners": 0,
            "eligible_pct": np.nan, "exact_age_yob_pct": np.nan, "narrow_band_le5_pct": np.nan,
            "wide_band_excl_pct": np.nan, "collision_pct_of_elig": np.nan, "repeat_pct": np.nan,
            "n_linked_pairs": int(len(dp_arr)),
            "med_abs_dpace_linked": round(float(np.median(dp_arr)), 3),
            "med_abs_dpace_ctrl": round(c_med, 3),
            "pct_linked_dpace_gt1p5": round(lt, 2),
            "pct_ctrl_dpace_gt1p5": round(c_tail, 2),
            "false_link_upper_bound_pct": round(min(100.0, 100.0 * lt / max(c_tail, 0.1)), 2),
        })

    _add_strat("STRATUM_SAME_CITY_EXACT_AGE_YOB_PAIRS", pairs_tbl.loc[pairs_tbl["both_exact"], "dpace"].to_numpy(), ctrl_global_med, ctrl_global_tail)
    _add_strat("STRATUM_SAME_CITY_NARROW_BAND_PAIRS", pairs_tbl.loc[~pairs_tbl["both_exact"], "dpace"].to_numpy(), ctrl_global_med, ctrl_global_tail)
    _add_strat("STRATUM_UNIQUE_1_PERSON_NAME", pairs_tbl.loc[pairs_tbl["n_persons"] == 1, "dpace"].to_numpy(), ctrl_global_med, ctrl_global_tail)
    _add_strat("STRATUM_SHARED_2_TO_4_PERSONS_NAME", pairs_tbl.loc[pairs_tbl["n_persons"].between(2, 4), "dpace"].to_numpy(), ctrl_global_med, ctrl_global_tail)
    _add_strat("STRATUM_COMMON_GE5_PERSONS_NAME", pairs_tbl.loc[pairs_tbl["n_persons"] >= 5, "dpace"].to_numpy(), ctrl_global_med, ctrl_global_tail)
    _add_strat("STRATUM_CROSS_CITY_LINKED_PAIRS_ALL", xc_dpace, xc_ctrl_med, xc_ctrl_tail)
    _add_strat("STRATUM_CROSS_CITY_UNIQUE_1_PERSON", xc_dpace[xc_npers == 1], xc_ctrl_med, xc_ctrl_tail)
    _add_strat("STRATUM_CROSS_CITY_SHARED_GE2_PERSONS", xc_dpace[xc_npers >= 2], xc_ctrl_med, xc_ctrl_tail)

    audit = pd.concat([audit, pd.DataFrame(summary_rows)], ignore_index=True)

    print(f"Runner linkage (v5 exact-first, zero exact>2yr bridging, full Unicode): eligible={valid_mask.sum():,}, "
          f"mixed_grps={mixed_groups_processed:,}, narrow_attached_exact={narrow_attached_exact:,}, "
          f"ambig_bridges_zeroed={narrow_bridged_zeroed:,}, exact_chains_reset={exact_chains_reset:,}, "
          f"narrow_chains_reset={narrow_chains_reset:,}, collision_rows_zeroed={is_collision.sum():,} ({len(colliding_hashes):,} hashes)")
    print(f"  Linked repeat runners={len(repeat_rhs):,} (same-course={len(same_city_rhs):,}, cross-city-only={len(cross_only_rhs):,}) "
          f"| Same-city |dPace| med={pairs_tbl['dpace'].median():.3f} vs ctrl {ctrl_global_med:.3f} (tail {gl_tail:.2f}% vs {ctrl_global_tail:.2f}%, UB<={100*gl_tail/ctrl_global_tail:.1f}%) "
          f"| Cross-city |dPace| med={np.median(xc_dpace):.3f} vs ctrl {xc_ctrl_med:.3f} (tail {100*(xc_dpace>1.5).mean():.2f}% vs {xc_ctrl_tail:.2f}%)")
    is_unique_1person = (chk["n_persons_ns"].to_numpy() == 1) & (runner_hash != 0)
    return runner_hash, is_unique_1person, audit


def main():
    print("=== Step 01 (v5.2 Forensic QA): Ingesting Pace Notes CORE Marathon Corpus ===")
    strobe_rows = []

    def log_strobe(stage: str, n_rows: int, n_editions: int, n_cities: int, note: str = ""):
        strobe_rows.append({
            "step": len(strobe_rows) + 1,
            "stage": stage,
            "n_rows": int(n_rows),
            "n_editions": int(n_editions),
            "n_cities": int(n_cities),
            "note": note,
        })
        print(f"  [STROBE {len(strobe_rows):02d}] {stage}: {n_rows:,} rows | {n_editions} eds | {n_cities} cities | {note}")

    # 1. Load edition metadata, race conditions, and course profiles with STRICT uniqueness assertions
    rc_raw = pd.read_parquet(os.path.join(RAW_CORE, "race_conditions.parquet"))
    rc_m = rc_raw[rc_raw["distance"] == "marathon"].copy()
    assert int(rc_m.duplicated(subset=["city", "year"]).sum()) == 0, "Duplicate (city, year) in race_conditions!"
    assert int(rc_m["start_local"].isna().sum()) == 0, "Unexpected missing start_local in race_conditions!"

    cp_raw = pd.read_parquet(os.path.join(RAW_CORE, "course_profiles.parquet"))
    cp_m = cp_raw[cp_raw["distance"] == "marathon"].copy()
    assert cp_m.duplicated(subset=["city", "race"]).sum() == 0, "Duplicate (city, race) in course_profiles"

    em_raw = pd.read_parquet(os.path.join(RAW_CORE, "edition_meta.parquet"))
    em_m = em_raw[em_raw["distance"] == "marathon"].copy()
    assert int(em_m.duplicated(subset=["city", "year"]).sum()) == 0, "Duplicate (city, year) in edition_meta!"

    # Merge course_profiles on city AND strictly enforce BOTH (a) exact race match (allowing only
    # documented single-race catalog alias Washington Marathon == Marine Corps Marathon) AND (b) valid_from_year /
    # valid_to_year bounds (which explicitly excludes 2015-2018 spring Orlen Warsaw Marathon from PZU Warsaw's profile)!
    VERIFIED_SINGLE_RACE_ALIASES = {("Washington", "Washington Marathon", "Marine Corps Marathon")}
    cp_m_ren = cp_m[[
        "city", "race", "course_key", "valid_from_year", "valid_to_year",
        "elev_gain_m", "elev_loss_m", "elev_min_m", "elev_max_m",
        "start_lat", "start_lon", "finish_lat", "finish_lon"
    ]].rename(columns={"race": "race_course_profile"})
    editions = rc_m[[
        "city", "year", "race", "race_date", "start_local", "timezone",
        "lat", "lon", "temp_c", "dewpoint_c", "humidity_pct", "wind_mps",
        "pressure_hpa", "station_name"
    ]].rename(columns={"start_local": "start_local_raw"}).merge(
        cp_m_ren, on="city", how="left"
    ).merge(
        em_m[["city", "year", "verification_tier", "verified_badge", "official_finishers",
              "official_source_type", "split_tier", "timing_basis", "completeness_status",
              "completeness_reason", "release_exclusion"]],
        on=["city", "year"], how="left"
    )
    assert len(editions) == len(rc_m), "Edition merge changed row count!"
    vf = pd.to_numeric(editions["valid_from_year"], errors="coerce")
    vt = pd.to_numeric(editions["valid_to_year"], errors="coerce")
    race_cp_match = np.array([
        (str(r.race) == str(r.race_course_profile)) or ((str(r.city), str(r.race), str(r.race_course_profile)) in VERIFIED_SINGLE_RACE_ALIASES)
        for r in editions.itertuples(index=False)
    ], dtype=bool)
    out_of_valid_profile = (~race_cp_match) | (vf.notna() & (editions["year"] < vf)) | (vt.notna() & (editions["year"] > vt))
    if out_of_valid_profile.any():
        for c_col in ["course_key", "elev_gain_m", "elev_loss_m", "elev_min_m", "elev_max_m",
                      "start_lat", "start_lon", "finish_lat", "finish_lon"]:
            editions.loc[out_of_valid_profile, c_col] = np.nan
    editions["course_id"] = editions["city"].astype(str) + " | " + editions["race"].astype(str)
    assert editions.groupby("course_id")["race"].nunique().max() == 1, "course_id not 1-to-1 with race!"

    # Resolve Mass Wave-1 start times & edition-aware wave spans (zero fallback usage asserted!)
    resolved = [
        resolve_mass_wave1_start(r.city, int(r.year), r.start_local_raw)
        for r in editions.itertuples(index=False)
    ]
    editions["start_local"] = [x[0] for x in resolved]
    editions["start_time_source"] = [x[1] for x in resolved]
    editions["wave_span_min"] = [
        np.float32(resolve_wave_span(r.city, int(r.year)))
        for r in editions.itertuples(index=False)
    ]

    editions["climate_zone"] = editions["city"].map(lambda c: CLIMATE_MAP.get(c, ("Other", "Cfb", "Other"))[0])
    editions["koppen"] = editions["city"].map(lambda c: CLIMATE_MAP.get(c, ("Other", "Cfb", "Other"))[1])
    editions["continent"] = editions["city"].map(lambda c: CLIMATE_MAP.get(c, ("Other", "Cfb", "Other"))[2])
    editions["icao_station"] = editions["city"].map(lambda c: AIRPORT_STATION.get(c, ""))

    # Halt flags
    editions["is_halted_edition"] = [
        (r.city, int(r.year)) in HALTED_EDITIONS for r in editions.itertuples(index=False)
    ]
    editions["halt_reason"] = [
        HALTED_EDITIONS.get((r.city, int(r.year)), "") for r in editions.itertuples(index=False)
    ]

    # Programmatic COVID-rescheduled detector (strictly calendar-rescheduled |month - modal_month| >= 2;
    # Warsaw 2020 ran in its traditional autumn month with restricted field -> tracked strictly under is_covid_restricted!)
    editions["race_month"] = pd.to_datetime(editions["race_date"]).dt.month
    non_covid = editions[~editions["year"].isin([2020, 2021, 2022])]
    modal_month = non_covid.groupby("course_id")["race_month"].agg(lambda s: int(s.mode().iloc[0])).to_dict()
    covid_flags = []
    for r in editions.itertuples(index=False):
        yr = int(r.year)
        if yr in (2020, 2021, 2022):
            mm = modal_month.get(r.course_id, int(r.race_month))
            cdiff = min(abs(int(r.race_month) - mm), 12 - abs(int(r.race_month) - mm))
            covid_flags.append(cdiff >= 2)
        else:
            covid_flags.append(False)
    editions["is_covid_rescheduled"] = covid_flags
    covid_list_all = [f"{r.city} {r.year}" for r in editions[editions["is_covid_rescheduled"]].itertuples(index=False)]
    print(f"  Programmatic COVID calendar-rescheduled editions ({len(covid_list_all)}): {', '.join(covid_list_all)}")

    # Course midpoint coordinates (Step 02 uses cell_selection='land' so coastal midpoints snap to land cells)
    editions["course_lat"] = np.where(
        editions["start_lat"].notna(),
        0.5 * (editions["start_lat"] + editions["finish_lat"]),
        editions["lat"]
    )
    editions["course_lon"] = np.where(
        editions["start_lon"].notna(),
        0.5 * (editions["start_lon"] + editions["finish_lon"]),
        editions["lon"]
    )

    editions = editions.sort_values(["city", "year"]).reset_index(drop=True)
    editions["edition_id"] = np.arange(len(editions), dtype=np.int16)

    # 2. Load QA flags and pending_review flags with EXPLICIT dtype assertions (provenance check!)
    qa = pd.read_parquet(os.path.join(RAW_CORE, "qa_row_flags.parquet"))
    qa = qa[qa["distance"] == "marathon"].copy()
    qa_flag_cols = [
        "split_nonmonotonic", "split_after_finish", "finish_equals_earlier_split",
        "finish_ge_24h", "finish_zero", "finish_implausibly_fast", "finish_faster_than_world_record"
    ]
    bad_qa_mask = np.zeros(len(qa), dtype=bool)
    for fc in qa_flag_cols:
        bad_qa_mask |= qa[fc].fillna(False).to_numpy(dtype=bool)
    bad_qa_df = qa.loc[bad_qa_mask, ["record_id", "city", "year"] + qa_flag_cols].copy()
    bad_record_ids = set(bad_qa_df["record_id"].to_numpy())
    qa_id_dtype = qa["record_id"].dtype
    del qa

    pr = pd.read_parquet(os.path.join(RAW_CORE, "pending_review_flags.parquet"))
    pr = pr[pr["distance"] == "marathon"].copy()
    pr_id_dtype = pr["record_id"].dtype
    excl_pr_ids = set(pr["record_id"].to_numpy())
    gc.collect()

    # 3. Load marathon records from Pace Notes CORE
    split_cols = [
        "split_5km", "split_10km", "split_15km", "split_20km",
        "split_25km", "split_30km", "split_35km", "split_40km", "finish_time"
    ]
    use_cols = ["id", "city", "year", "race", "runner", "sex", "age", "age_group"] + split_cols

    print("Reading marathon rows from race_records.parquet...")
    df = pd.read_parquet(
        os.path.join(RAW_CORE, "race_records.parquet"),
        columns=use_cols,
        filters=[("distance", "==", "marathon")]
    )
    assert df["id"].dtype == qa_id_dtype, f"QA key dtype mismatch: {df['id'].dtype} vs {qa_id_dtype}"
    assert df["id"].dtype == pr_id_dtype, f"PR key dtype mismatch: {df['id'].dtype} vs {pr_id_dtype}"
    log_strobe(
        "Raw Pace Notes CORE marathon records",
        len(df), df[["city", "year"]].drop_duplicates().shape[0], df["city"].nunique(),
        "All marathon rows in CORE parquet"
    )

    # Inner join on (city, year) AND assert 1-to-1 EXACT match with catalog race name!
    ed_key = editions[["city", "year", "race", "course_id", "edition_id"]].rename(columns={"race": "race_catalog"})
    df = df.merge(ed_key, on=["city", "year"], how="inner")
    n_race_mismatch = int((df["race"] != df["race_catalog"]).sum())
    assert n_race_mismatch == 0, f"Race name mismatch vs catalog on {n_race_mismatch} rows!"
    df.drop(columns=["race", "race_catalog"], inplace=True)
    raw_row_counts = df.groupby("edition_id").size().rename("n_raw_rows").reset_index()
    log_strobe(
        "Matched to weather-cataloged editions",
        len(df), df["edition_id"].nunique(), df["city"].nunique(),
        f"Strict 1-to-1 (city,year,race==race_catalog) verified (0 mismatches across {df['edition_id'].nunique()} catalog editions)"
    )

    # Exact per-edition QA & pending_review provenance + global reconciliation table0g!
    matched_ids = set(df["id"].to_numpy())
    ed_lookup_cy = editions.set_index(["city", "year"])["edition_id"].to_dict()
    pr_matched = pr[pr["record_id"].isin(matched_ids)].copy()
    pr_matched_breakdown = pr_matched["flag"].value_counts().to_dict()
    prov_rows = []
    for (pc, py, pf), pg in pr_matched.groupby(["city", "year", "flag"]):
        prov_rows.append({
            "source": "pending_review", "edition_id": int(ed_lookup_cy.get((str(pc), int(py)), -1)),
            "city": str(pc), "year": int(py), "flag": str(pf), "n_rows": int(len(pg))
        })
    qa_matched = bad_qa_df[bad_qa_df["record_id"].isin(matched_ids)].copy()
    qa_matched["edition_id"] = [int(ed_lookup_cy.get((str(c), int(y)), -1)) for c, y in zip(qa_matched["city"], qa_matched["year"])]
    n_qa_pr_overlap = int(len(set(qa_matched["record_id"]).intersection(set(pr_matched["record_id"]))))
    total_flag_inst = 0
    for fc in qa_flag_cols:
        sub_f = qa_matched[qa_matched[fc].fillna(False)]
        if len(sub_f) > 0:
            total_flag_inst += int(len(sub_f))
            prov_rows.append({
                "source": "qa_row_flag_total", "edition_id": -1,
                "city": "ALL_MATCHED", "year": 0, "flag": fc, "n_rows": int(len(sub_f))
            })
            for (eid_f, c_f, y_f), g_f in sub_f.groupby(["edition_id", "city", "year"]):
                prov_rows.append({
                    "source": "qa_row_flag_by_edition", "edition_id": int(eid_f),
                    "city": str(c_f), "year": int(y_f), "flag": fc, "n_rows": int(len(g_f))
                })
    # Per-edition unique QA excluded, split_after_finish & split_nonmonotonic counts for table0c!
    qa_ed_counts = qa_matched.groupby("edition_id").agg(
        n_qa_excluded=("record_id", "nunique"),
        n_qa_split_after_finish=("split_after_finish", lambda s: int(s.fillna(False).sum())),
        n_qa_split_nonmonotonic=("split_nonmonotonic", lambda s: int(s.fillna(False).sum())),
    ).reset_index()
    # Global reconciliation summary rows
    prov_rows.extend([
        {"source": "reconciliation", "edition_id": -1, "city": "ALL_MATCHED", "year": 0, "flag": "TOTAL_UNIQUE_QA_ROWS", "n_rows": int(qa_matched["record_id"].nunique())},
        {"source": "reconciliation", "edition_id": -1, "city": "ALL_MATCHED", "year": 0, "flag": "TOTAL_QA_FLAG_INSTANCES", "n_rows": int(total_flag_inst)},
        {"source": "reconciliation", "edition_id": -1, "city": "ALL_MATCHED", "year": 0, "flag": "TOTAL_UNIQUE_PR_ROWS", "n_rows": int(pr_matched["record_id"].nunique())},
        {"source": "reconciliation", "edition_id": -1, "city": "ALL_MATCHED", "year": 0, "flag": "QA_INTERSECT_PR_ROWS", "n_rows": int(n_qa_pr_overlap)},
        {"source": "reconciliation", "edition_id": -1, "city": "ALL_MATCHED", "year": 0, "flag": "TOTAL_STAGE3_REMOVED", "n_rows": int(qa_matched["record_id"].nunique() + pr_matched["record_id"].nunique() - n_qa_pr_overlap)},
    ])
    pd.DataFrame(prov_rows).to_csv(os.path.join(TAB_DIR, "table0g_qa_pr_provenance.csv"), index=False)
    del pr, pr_matched, bad_qa_df, qa_matched, matched_ids
    gc.collect()

    # Preserve raw finish_time presence BEFORE numeric parsing
    raw_finish_missing_all = df["finish_time"].isna() | (df["finish_time"].astype(str).str.strip() == "")

    # Strict HH:MM:SS parsing BEFORE row-level QA so bidirectional timing QA runs on pre-QA records
    parse_audit = []
    for col in split_cols:
        sec_col = col.replace("split_", "t_") if col.startswith("split_") else "t_finish"
        max_s = 64800.0 if col == "finish_time" else 57600.0
        arr, n_nn, n_fail = parse_hms_series_strict(df[col], max_sec=max_s)
        df[sec_col] = arr
        parse_audit.append(f"{sec_col}:fail={n_fail}/{n_nn}")
        df.drop(columns=[col], inplace=True)
    parse_audit_str = "; ".join(parse_audit)
    print(f"  Strict HH:MM:SS parse audit: {parse_audit_str}")
    gc.collect()

    # 4. Pre-Row-QA Bidirectional Timing Audit exporting ALL 3 start & 3 end pairs,
    #    calibrated 30k_vs_25k_fb classification, AND small-delay symmetry detection!
    timing_rows = []
    for ed_id, g in df.groupby("edition_id"):
        t5 = g["t_5km"].to_numpy(); t10 = g["t_10km"].to_numpy(); t15 = g["t_15km"].to_numpy()
        t25 = g["t_25km"].to_numpy(); t30 = g["t_30km"].to_numpy(); t35 = g["t_35km"].to_numpy()
        t40 = g["t_40km"].to_numpy(); tf = g["t_finish"].to_numpy()

        # Compute ALL 3 start pairs
        ms1 = np.isfinite(t5) & np.isfinite(t10) & (t10 > t5) & (t5 > 600)
        ms2 = np.isfinite(t5) & np.isfinite(t15) & (t15 > t5) & (t5 > 600)
        ms3 = np.isfinite(t10) & np.isfinite(t15) & (t15 > t10) & (t10 > 1200)
        s1_r, s1_dt = (float(np.median((t5[ms1] / 5.0) / ((t10[ms1] - t5[ms1]) / 5.0))), float(np.median(t5[ms1] - (t10[ms1] - t5[ms1])))) if ms1.sum() >= 20 else (np.nan, np.nan)
        s2_r, s2_dt = (float(np.median((t5[ms2] / 5.0) / ((t15[ms2] - t5[ms2]) / 10.0))), float(np.median(t5[ms2] - 0.5 * (t15[ms2] - t5[ms2])))) if ms2.sum() >= 20 else (np.nan, np.nan)
        s3_r, s3_dt = (float(np.median((t10[ms3] / 10.0) / ((t15[ms3] - t10[ms3]) / 5.0))), float(np.median(t10[ms3] - 2.0 * (t15[ms3] - t10[ms3])))) if ms3.sum() >= 20 else (np.nan, np.nan)
        if np.isfinite(s1_r):
            sr_m, st_dt, st_pair = s1_r, s1_dt, "5k_vs_10k"
        elif np.isfinite(s2_r):
            sr_m, st_dt, st_pair = s2_r, s2_dt, "5k_vs_15k_fb"
        elif np.isfinite(s3_r):
            sr_m, st_dt, st_pair = s3_r, s3_dt, "10k_vs_15k_fb"
        else:
            sr_m, st_dt, st_pair = np.nan, np.nan, "unassessable"

        # Compute ALL 3 end pairs
        me1 = np.isfinite(t40) & np.isfinite(t35) & np.isfinite(tf) & (t40 > t35) & (tf > t40)
        me2 = np.isfinite(t40) & np.isfinite(t30) & np.isfinite(tf) & (t40 > t30) & (tf > t40)
        me3 = np.isfinite(t30) & np.isfinite(t25) & np.isfinite(tf) & (t30 > t25) & (tf > t30)
        e1_r, e1_dt = (float(np.median(((tf[me1] - t40[me1]) / 2.195) / ((t40[me1] - t35[me1]) / 5.0))), float(np.median((tf[me1] - t40[me1]) - (2.195 / 5.0) * (t40[me1] - t35[me1])))) if me1.sum() >= 20 else (np.nan, np.nan)
        e2_r, e2_dt = (float(np.median(((tf[me2] - t40[me2]) / 2.195) / ((t40[me2] - t30[me2]) / 10.0))), float(np.median((tf[me2] - t40[me2]) - (2.195 / 10.0) * (t40[me2] - t30[me2])))) if me2.sum() >= 20 else (np.nan, np.nan)
        e3_r, e3_dt = (float(np.median(((tf[me3] - t30[me3]) / 12.195) / ((t30[me3] - t25[me3]) / 5.0))), float(np.median((tf[me3] - t30[me3]) - (12.195 / 5.0) * (t30[me3] - t25[me3])))) if me3.sum() >= 20 else (np.nan, np.nan)
        if np.isfinite(e1_r):
            er_m, end_dt, end_pair = e1_r, e1_dt, "40k_vs_35k"
        elif np.isfinite(e2_r):
            er_m, end_dt, end_pair = e2_r, e2_dt, "40k_vs_30k_fb"
        elif np.isfinite(e3_r):
            er_m, end_dt, end_pair = e3_r, e3_dt, "30k_vs_25k_fb"
        else:
            er_m, end_dt, end_pair = np.nan, np.nan, "unassessable"

        timing_rows.append({
            "edition_id": ed_id,
            "med_st_ratio": round(sr_m, 4) if np.isfinite(sr_m) else np.nan,
            "med_end_ratio": round(er_m, 4) if np.isfinite(er_m) else np.nan,
            "med_st_dt_s": round(st_dt, 1) if np.isfinite(st_dt) else np.nan,
            "med_end_dt_s": round(end_dt, 1) if np.isfinite(end_dt) else np.nan,
            "timing_st_pair": st_pair,
            "timing_end_pair": end_pair,
            "st_5k10k_ratio": round(s1_r, 4) if np.isfinite(s1_r) else np.nan,
            "st_5k10k_dt_s": round(s1_dt, 1) if np.isfinite(s1_dt) else np.nan,
            "st_5k15k_ratio": round(s2_r, 4) if np.isfinite(s2_r) else np.nan,
            "st_5k15k_dt_s": round(s2_dt, 1) if np.isfinite(s2_dt) else np.nan,
            "st_10k15k_ratio": round(s3_r, 4) if np.isfinite(s3_r) else np.nan,
            "st_10k15k_dt_s": round(s3_dt, 1) if np.isfinite(s3_dt) else np.nan,
            "end_40k35k_ratio": round(e1_r, 4) if np.isfinite(e1_r) else np.nan,
            "end_40k35k_dt_s": round(e1_dt, 1) if np.isfinite(e1_dt) else np.nan,
            "end_40k30k_ratio": round(e2_r, 4) if np.isfinite(e2_r) else np.nan,
            "end_40k30k_dt_s": round(e2_dt, 1) if np.isfinite(e2_dt) else np.nan,
            "end_30k25k_ratio": round(e3_r, 4) if np.isfinite(e3_r) else np.nan,
            "end_30k25k_dt_s": round(e3_dt, 1) if np.isfinite(e3_dt) else np.nan,
        })
    timing_df = pd.DataFrame(timing_rows)
    editions = editions.merge(timing_df, on="edition_id", how="left")

    # Bidirectional 6-class classification:
    #   1) mixed_or_corrupt_excluded: CORE 'mixed', gun-split+chip-finish, corrupt start, or 40k/30k reverse-mixed
    #   2) consistent_gun_flagged: gun-timed AND 40k-anchored endpoint verified consistent (no reverse mixing)
    #   3) gun_start_end_unverified: gun-timed WITHOUT 40k-anchored endpoint (e.g., Prague 2022-2025 30k_vs_25k_fb;
    #      still flagged is_gun_timed=True and excluded in S2 strict 40k-chip-verified!)
    #   4) timing_unassessable: non-gun/non-mixed lacking start or 40k-anchored endpoint (e.g., Honolulu 2021, Prague 2026)
    #   5) possible_small_delay_mixed: 40k-anchored prelim_chip showing symmetric small-delay signature (Warsaw 2021)
    #   6) chip_verified: 40k-anchored start & end verified within strict chip bounds
    is_40k_end = editions["timing_end_pair"].isin(["40k_vs_35k", "40k_vs_30k_fb"])
    is_reverse_40k = is_40k_end & ((editions["med_end_ratio"] > 1.15) | (editions["med_end_dt_s"] > 60.0))
    is_reverse_mixed = is_reverse_40k | ((~is_40k_end) & (editions["med_end_ratio"] > 1.25))
    is_mixed_corrupt = (
        (editions["timing_basis"] == "mixed") |
        ((editions["med_end_ratio"] < 0.86) & (editions["med_st_ratio"] > 1.06)) |
        (editions["med_st_ratio"] < 0.85) |
        is_reverse_mixed
    )
    is_gun_raw = (~is_mixed_corrupt) & (
        (editions["timing_basis"] == "gun") |
        ((editions["med_st_ratio"] > 1.12) & (editions["med_end_ratio"].isna() | (editions["med_end_ratio"] >= 0.88)))
    )
    is_gun_consistent = is_gun_raw & is_40k_end
    is_gun_end_unver = is_gun_raw & (~is_40k_end)
    is_unassessable = (~is_mixed_corrupt) & (~is_gun_raw) & (
        editions["med_st_ratio"].isna() | (~is_40k_end)
    )
    prelim_chip = (~is_mixed_corrupt) & (~is_gun_raw) & (~is_unassessable)

    # Calibrate 30k_vs_25k reference distribution across ALL 40k-verified preliminary chip editions
    chip_ref_df = editions[prelim_chip].copy()
    ref_30k = chip_ref_df["end_30k25k_ratio"].dropna()
    ref_30k_dt = chip_ref_df["end_30k25k_dt_s"].dropna()
    glob_chip_30k_end_dt = float(ref_30k_dt.median()) if len(ref_30k_dt) else np.nan
    course_chip_30k_cnt = chip_ref_df.groupby("course_id")["end_30k25k_dt_s"].count().to_dict()
    course_chip_30k_end = chip_ref_df.groupby("course_id")["end_30k25k_dt_s"].median().to_dict()
    print(f"  Calibrated 30k_vs_25k reference across {len(ref_30k)} 40k-anchored chip editions: "
          f"ratio P5-P95=[{np.percentile(ref_30k,5):.4f}, {np.percentile(ref_30k,95):.4f}] (med={ref_30k.median():.4f}), "
          f"dt_s P5-P95=[{np.percentile(ref_30k_dt,5):+.1f}, {np.percentile(ref_30k_dt,95):+.1f}] s (med={glob_chip_30k_end_dt:+.1f} s)")

    # Small-delay symmetry test: Leave-One-Out course median (when >=2 OTHER chip editions exist, else global)
    # AND geometry-matched end reference (end_30k25k_dt_s reference for 30k_vs_25k_fb editions -> zero 12.2km vs 2.2km mismatch!)
    glob_chip_st_dt = float(chip_ref_df["med_st_dt_s"].median())
    glob_chip_end_dt = float(chip_ref_df["med_end_dt_s"].median())
    ref_st_list, ref_end_list = [], []
    for r in editions.itertuples(index=False):
        cid = r.course_id
        others = chip_ref_df[(chip_ref_df["course_id"] == cid) & (chip_ref_df["edition_id"] != r.edition_id)]
        r_st = float(others["med_st_dt_s"].median()) if len(others) >= 2 else glob_chip_st_dt
        if r.timing_end_pair == "30k_vs_25k_fb":
            oth30 = others["end_30k25k_dt_s"].dropna()
            r_end = float(oth30.median()) if len(oth30) >= 2 else glob_chip_30k_end_dt
        elif r.timing_end_pair in ("40k_vs_35k", "40k_vs_30k_fb"):
            r_end = float(others["med_end_dt_s"].median()) if len(others) >= 2 else glob_chip_end_dt
        else:
            r_end = np.nan
        ref_st_list.append(r_st)
        ref_end_list.append(r_end)

    editions["delta_st_dt_s"] = (editions["med_st_dt_s"] - np.array(ref_st_list, dtype=float)).round(1)
    editions["delta_end_dt_s"] = (editions["med_end_dt_s"] - np.array(ref_end_list, dtype=float)).round(1)
    is_small_delay_mixed = (
        prelim_chip &
        (editions["delta_st_dt_s"] > 30.0) &
        (editions["delta_end_dt_s"] < -30.0) &
        ((editions["delta_st_dt_s"] + editions["delta_end_dt_s"]).abs() < 0.5 * editions["delta_st_dt_s"])
    )

    editions["timing_qa_class"] = np.where(
        is_mixed_corrupt, "mixed_or_corrupt_excluded",
        np.where(is_gun_consistent, "consistent_gun_flagged",
        np.where(is_gun_end_unver, "gun_start_end_unverified",
        np.where(is_unassessable, "timing_unassessable",
        np.where(is_small_delay_mixed, "possible_small_delay_mixed", "chip_verified"))))
    )
    editions["is_gun_timed"] = is_gun_raw
    editions["is_timing_unassessable"] = is_unassessable
    editions["is_possible_small_delay_mixed"] = is_small_delay_mixed
    n_rev_40k = int(is_reverse_40k.sum())
    n_rev_all = int(is_reverse_mixed.sum())
    sd_list = [f"{r.city} {r.year} (dst={r.delta_st_dt_s:+.1f}s, dend={r.delta_end_dt_s:+.1f}s)" for r in editions[is_small_delay_mixed].itertuples(index=False)]
    print(f"  Pre-QA Bidirectional Timing Audit: reverse-mixed(40k)={n_rev_40k}, reverse-mixed(all)={n_rev_all} | "
          f"small-delay symmetric={len(sd_list)} ({', '.join(sd_list)}) | "
          f"class counts={editions['timing_qa_class'].value_counts().to_dict()}")
    print("  Timing QA vs CORE timing_basis confusion matrix:")
    print(pd.crosstab(editions["timing_basis"].fillna("NA"), editions["timing_qa_class"]).to_string())

    # Apply row-level QA and cohort-matched pending_review exclusions
    is_bad_qa = df["id"].isin(bad_record_ids)
    is_pr_excl = df["id"].isin(excl_pr_ids)
    n_bad_qa = int(is_bad_qa.sum())
    n_pr_excl = int(is_pr_excl.sum())
    assert n_bad_qa > 0 and n_pr_excl > 0, "QA/PR exclusion sets matched zero rows (key mismatch!)"
    keep_qa = ~(is_bad_qa | is_pr_excl)
    df = df[keep_qa].copy()
    raw_finish_missing = raw_finish_missing_all[keep_qa.to_numpy()]
    log_strobe(
        "After excluding CORE QA row flags & matched pending_review rows",
        len(df), df["edition_id"].nunique(), df["city"].nunique(),
        f"Removed {n_bad_qa:,} QA-flagged + {n_pr_excl:,} matched pending_review ({pr_matched_breakdown}); "
        f"CORE lacks DSQ status column; provenance saved to table0g_qa_pr_provenance.csv; parse_audit=[{parse_audit_str}]"
    )

    # Clean sex (track M, F, U explicitly)
    sex_raw = df["sex"].astype(str).str.strip().str.upper()
    df["sex"] = np.where(sex_raw.isin(["M", "MALE"]), "M",
                np.where(sex_raw.isin(["F", "FEMALE", "W"]), "F", "U"))

    # Comprehensive age & band-width parsing + exact vs explicit vs possible minor decomposition!
    age_clean, age_width, age_source = parse_age_comprehensive(df["age"], df["age_group"], df["year"], df["city"])
    df["age_clean"] = age_clean
    df["age_band_width"] = age_width
    df["age_source"] = age_source
    ag_str_s = df["age_group"].fillna("").astype(str).str.strip()
    df["is_minor_exact"] = (df["age_band_width"] == 0.0) & df["age_clean"].notna() & (df["age_clean"] < 18.0)
    df["is_minor_explicit_label"] = (~df["is_minor_exact"]) & ag_str_s.str.match(RE_MINOR_LT18)
    df["is_possible_minor_band"] = (
        (~df["is_minor_exact"]) & (~df["is_minor_explicit_label"]) &
        df["age_clean"].notna() & df["age_band_width"].notna() &
        ((df["age_clean"] - 0.5 * df["age_band_width"]) < 18.0)
    )
    df["is_minor_lt18"] = df["is_minor_exact"] | df["is_minor_explicit_label"]

    # Separate STRICT DNF vs DNS BEFORE finisher filtering (log exact Stage-4 DNF cities!)
    has_any_split = (
        df["t_5km"].notna() | df["t_10km"].notna() | df["t_15km"].notna() |
        df["t_20km"].notna() | df["t_25km"].notna() | df["t_30km"].notna() |
        df["t_35km"].notna() | df["t_40km"].notna()
    )
    is_strict_dnf = raw_finish_missing & has_any_split
    is_dns = raw_finish_missing & (~has_any_split)
    dnf_df = df[is_strict_dnf].copy()
    dns_counts = df.loc[is_dns].groupby("edition_id").size().rename("n_dns_no_split").reset_index()
    strict_dnf_counts = dnf_df.groupby("edition_id").size().rename("n_strict_dnf").reset_index()
    stage4_dnf_cities = sorted(dnf_df["city"].unique().tolist())
    print(f"  Non-finishers separated: STRICT DNF (>=1 valid split) = {len(dnf_df):,} across {len(stage4_dnf_cities)} cities {stage4_dnf_cities} | "
          f"DNS (zero splits) = {int(is_dns.sum()):,}")
    log_strobe(
        "Separated non-finishers (Strict DNF vs DNS)",
        int((~raw_finish_missing).sum()), df.loc[~raw_finish_missing, "edition_id"].nunique(),
        df.loc[~raw_finish_missing, "city"].nunique(),
        f"Strict DNF={len(dnf_df):,} across {len(stage4_dnf_cities)} catalog cities ({', '.join(stage4_dnf_cities)}); DNS (zero splits)={int(is_dns.sum()):,}"
    )

    # Keep finishers with valid parsed finish time [1h58m, 12h00m]
    fin = df[~raw_finish_missing].copy()
    del df
    gc.collect()

    n_gt_12h = int((fin["t_finish"] > 43200.0).sum())
    n_lt_1h58 = int((fin["t_finish"] < 7080.0).sum())
    n_nan_fin = int(fin["t_finish"].isna().sum())
    valid_finish = fin["t_finish"].notna() & (fin["t_finish"] >= 7080.0) & (fin["t_finish"] <= 43200.0)
    fin = fin[valid_finish].copy()
    fin["is_slow_gt9h"] = (fin["t_finish"] > 32400.0)
    fin["is_gt_7h"] = (fin["t_finish"] > 25200.0)
    raw_fin_counts = fin.groupby("edition_id").size().rename("n_raw_finishers").reset_index()
    log_strobe(
        "Valid finish-time window [1h58m, 12h00m]",
        len(fin), fin["edition_id"].nunique(), fin["city"].nunique(),
        f"Excluded <1h58m={n_lt_1h58:,}, >12h={n_gt_12h:,}, unparsed={n_nan_fin:,}; retained 9h-12h={int(fin['is_slow_gt9h'].sum()):,}"
    )

    # Exclude mixed/corrupt-split editions identified in pre-row-QA bidirectional timing audit
    excl_timing_ids = set(editions.loc[is_mixed_corrupt, "edition_id"].to_numpy())
    excl_timing_list = [
        f"{r.city} {r.year} (st={r.med_st_ratio:.2f}, end={r.med_end_ratio:.2f})"
        for r in editions[is_mixed_corrupt].itertuples(index=False)
    ]
    print(f"  Timing QA excluded {len(excl_timing_ids)} mixed/corrupt-split editions: {', '.join(excl_timing_list)}")
    fin = fin[~fin["edition_id"].isin(excl_timing_ids)].copy()
    dnf_df = dnf_df[~dnf_df["edition_id"].isin(excl_timing_ids)].copy()
    tqa_counts_rem = editions[editions["edition_id"].isin(fin["edition_id"].unique())]["timing_qa_class"].value_counts().to_dict()
    log_strobe(
        "After excluding mixed gun-split/chip-finish & corrupt-split editions",
        len(fin), fin["edition_id"].nunique(), fin["city"].nunique(),
        f"Excluded {len(excl_timing_ids)} mixed/corrupt editions ({n_rev_40k} reverse chip-split/gun-finish on 40k-anchored endpoints; "
        f"{n_rev_all} total incl. 30k fallback); remaining catalog classes={tqa_counts_rem}"
    )

    # 5. Strictly Pre-Midpoint Half-Marathon Projection t_half_proj (<=20km splits only; retains t_10km/t_15km/t_20km!)
    t10 = fin["t_10km"]
    t15 = fin["t_15km"]
    t20 = fin["t_20km"]
    t25 = fin["t_25km"]
    t30 = fin["t_30km"]
    tf  = fin["t_finish"]

    p1_pre = t20.notna() & t30.notna() & (t20 >= 3000.0) & (t20 < t30) & (t30 < tf)
    p2_pre = (~p1_pre) & t15.notna() & t30.notna() & (t15 >= 2200.0) & (t15 < t30) & (t30 < tf)
    p3_pre = (~p1_pre) & (~p2_pre) & t10.notna() & t30.notna() & (t10 >= 1500.0) & (t10 < t30) & (t30 < tf)

    t_half_proj = np.full(len(fin), np.nan, dtype=np.float32)
    t_half_proj = np.where(p1_pre, t20 * (21.0975 / 20.0), t_half_proj)
    t_half_proj = np.where(p2_pre, t15 * (21.0975 / 15.0), t_half_proj)
    t_half_proj = np.where(p3_pre, t10 * (21.0975 / 10.0), t_half_proj)
    half_proj_prio = np.where(p1_pre, 1, np.where(p2_pre, 2, np.where(p3_pre, 3, 0))).astype(np.int8)

    # Bracketed interpolation retained strictly for sensitivity comparison
    ok_20_25 = t20.notna() & t25.notna() & (t20 >= 3000.0) & (t20 < t25) & (t25 < t30) & (t30 < tf)
    ok_20_30 = (~ok_20_25) & t20.notna() & t30.notna() & (t20 >= 3000.0) & (t20 < t30) & (t30 < tf)
    ok_15_25 = (~ok_20_25) & (~ok_20_30) & t15.notna() & t25.notna() & t30.notna() & (t15 >= 2200.0) & (t15 < t25) & (t25 < t30) & (t30 < tf)
    ok_10_30 = (~ok_20_25) & (~ok_20_30) & (~ok_15_25) & t10.notna() & t30.notna() & (t10 >= 1500.0) & (t10 < t30) & (t30 < tf)
    t_half_interp = np.full(len(fin), np.nan, dtype=np.float32)
    t_half_interp = np.where(ok_20_25, t20 + (1.0975 / 5.0) * (t25 - t20), t_half_interp)
    t_half_interp = np.where(ok_20_30, t20 + (1.0975 / 10.0) * (t30 - t20), t_half_interp)
    t_half_interp = np.where(ok_15_25, t15 + (6.0975 / 10.0) * (t25 - t15), t_half_interp)
    t_half_interp = np.where(ok_10_30, t10 + (11.0975 / 20.0) * (t30 - t10), t_half_interp)

    fin["t_half_proj"] = t_half_proj.astype(np.float32)
    fin["t_half_interp"] = t_half_interp.astype(np.float32)
    fin["t_half"] = fin["t_half_proj"]
    fin["half_proj_priority"] = half_proj_prio

    # Monotonicity & physiological bounds check + dropped-split finish-time audit!
    has_core_splits = fin["t_half_proj"].notna() & t30.notna()
    mono_ok = (
        has_core_splits &
        (fin["t_half_proj"] >= 3200.0) & (fin["t_half_proj"] <= 24000.0) &
        (fin["t_half_proj"] < tf) &
        ((tf - t30) >= 1830.0) &
        ((tf - fin["t_half_proj"]) >= 3200.0)
    )
    ed_mono_cnt = fin.groupby("edition_id").apply(lambda g: int(mono_ok.loc[g.index].sum()))
    zero_split_eds = set(ed_mono_cnt[ed_mono_cnt == 0].index)
    n_drop_zero_split_eds = int(fin["edition_id"].isin(zero_split_eds).sum())
    n_drop_within_ed = int((~mono_ok & ~fin["edition_id"].isin(zero_split_eds)).sum())
    dropped_split_stats = fin.loc[~mono_ok].groupby("edition_id").agg(
        n_dropped_incomplete_splits=("id", "count"),
        med_fin_min_dropped_splits=("t_finish", lambda x: round(float(np.median(x) / 60.0), 1)),
    ).reset_index()
    fin_clean = fin[mono_ok].copy()
    del fin
    gc.collect()
    zero_ed_names = ", ".join(
        f"{r.city} {r.year}" for r in editions[editions["edition_id"].isin(zero_split_eds)].sort_values(["city", "year"]).itertuples(index=False)
    )
    log_strobe(
        "Complete pre-midpoint & 30km splits with physiological monotonicity",
        len(fin_clean), fin_clean["edition_id"].nunique(), fin_clean["city"].nunique(),
        f"Dropped {len(zero_split_eds)} zero-split editions ({n_drop_zero_split_eds:,} rows: {zero_ed_names}) "
        f"+ {n_drop_within_ed:,} within-edition incomplete/non-monotonic rows; "
        f"P1(t20)={int((fin_clean['half_proj_priority']==1).sum()):,}, "
        f"P2(t15)={int((fin_clean['half_proj_priority']==2).sum()):,}, "
        f"P3(t10)={int((fin_clean['half_proj_priority']==3).sum()):,}"
    )

    # 6. Exact Within-Edition Duplicate Audit & Deduplication
    name_norm_pre = normalize_runner_names(fin_clean["runner"])
    fin_clean["_nn"] = name_norm_pre
    has_nn = fin_clean["_nn"] != ""
    dup_key_cols = ["edition_id", "_nn", "sex", "age_clean", "t_finish", "t_half_proj"]
    is_exact_dup = has_nn & fin_clean.duplicated(subset=dup_key_cols, keep="first")
    exact_dup_by_ed = fin_clean.loc[is_exact_dup].groupby("edition_id").size().rename("n_exact_dups_removed").reset_index()
    n_exact_dups = int(is_exact_dup.sum())
    sg25_ids = set(editions.loc[(editions["city"] == "Singapore") & (editions["year"] == 2025), "edition_id"])
    n_sg25_dups = int(exact_dup_by_ed.loc[exact_dup_by_ed["edition_id"].isin(sg25_ids), "n_exact_dups_removed"].sum()) if len(exact_dup_by_ed) else 0
    if n_exact_dups > 0:
        fin_clean = fin_clean[~is_exact_dup].copy()
    fin_clean.drop(columns=["_nn"], inplace=True)
    log_strobe(
        "After removing exact within-edition duplicates",
        len(fin_clean), fin_clean["edition_id"].nunique(), fin_clean["city"].nunique(),
        f"Removed {n_exact_dups:,} exact (edition,name,sex,age,t_finish,t_half) duplicates (Singapore 2025: {n_sg25_dups})"
    )

    # 7. Prospective First-Half-Pace Elite Flag (sex=='U' uses male threshold <2:20)
    proj_full_s = 2.0 * fin_clean["t_half_proj"]
    fin_clean["is_elite"] = (
        ((fin_clean["sex"] != "F") & (proj_full_s < 8400.0)) |
        ((fin_clean["sex"] == "F") & (proj_full_s < 9600.0))
    )

    # 8. Compute Per-Edition Statistics & Apply Explicit Coverage + Verified Course-Profile Inclusion Rule
    ed_stats = fin_clean.groupby("edition_id").agg(
        n_clean_finishers=("id", "count"),
        n_elite=("is_elite", "sum"),
        n_slow_gt9h=("is_slow_gt9h", "sum"),
        n_gt_7h=("is_gt_7h", "sum"),
        median_finish_min=("t_finish", lambda x: float(np.median(x) / 60.0)),
        pct_female_all=("sex", lambda x: float((x == "F").mean() * 100.0)),
        pct_sex_unknown=("sex", lambda x: float((x == "U").mean() * 100.0)),
        pct_female_known=("sex", lambda x: float((x == "F").sum() / max((x != "U").sum(), 1) * 100.0)),
        mean_age=("age_clean", "mean"),
        pct_age_missing=("age_clean", lambda x: float(x.isna().mean() * 100.0)),
        pct_p1_t20=("half_proj_priority", lambda x: float((x == 1).mean() * 100.0)),
    ).reset_index()

    editions = (
        editions
        .merge(raw_row_counts, on="edition_id", how="left")
        .merge(qa_ed_counts, on="edition_id", how="left")
        .merge(raw_fin_counts, on="edition_id", how="left")
        .merge(dropped_split_stats, on="edition_id", how="left")
        .merge(ed_stats, on="edition_id", how="left")
        .merge(exact_dup_by_ed, on="edition_id", how="left")
        .merge(strict_dnf_counts, on="edition_id", how="left")
        .merge(dns_counts, on="edition_id", how="left")
    )
    for ic in ["n_raw_rows", "n_qa_excluded", "n_qa_split_after_finish", "n_qa_split_nonmonotonic",
               "n_raw_finishers", "n_dropped_incomplete_splits", "n_clean_finishers",
               "n_elite", "n_slow_gt9h", "n_gt_7h", "n_exact_dups_removed", "n_strict_dnf", "n_dns_no_split"]:
        editions[ic] = editions[ic].fillna(0).astype(int)
    editions["pct_qa_excluded"] = np.where(
        editions["n_raw_rows"] > 0,
        100.0 * editions["n_qa_excluded"] / editions["n_raw_rows"],
        0.0
    ).round(3)
    editions["pct_qa_split_after_finish"] = np.where(
        editions["n_raw_rows"] > 0,
        100.0 * editions["n_qa_split_after_finish"] / editions["n_raw_rows"],
        0.0
    ).round(3)
    editions["n_dnf_records"] = editions["n_strict_dnf"]
    # strict_dnf_rate_pct is NaN whenever n_clean_finishers == 0 (never artificial 100.0%!)
    editions["strict_dnf_rate_pct"] = np.where(
        editions["n_clean_finishers"] == 0,
        np.nan,
        np.where(
            editions["n_strict_dnf"] > 0,
            100.0 * editions["n_strict_dnf"] / (editions["n_clean_finishers"] + editions["n_strict_dnf"]),
            0.0,
        )
    ).round(3)
    editions["coverage_pct"] = np.where(
        editions["official_finishers"].notna() & (editions["official_finishers"] > 0),
        100.0 * editions["n_clean_finishers"] / editions["official_finishers"],
        np.nan
    ).round(2)
    editions["raw_coverage_pct"] = np.where(
        editions["official_finishers"].notna() & (editions["official_finishers"] > 0),
        100.0 * editions["n_raw_finishers"] / editions["official_finishers"],
        np.nan
    ).round(2)
    editions["split_complete_pct"] = np.where(
        editions["n_raw_finishers"] > 0,
        100.0 * editions["n_clean_finishers"] / editions["n_raw_finishers"],
        np.nan
    ).round(2)

    # COVID-restricted field detector uses TRUE field size (`official_finishers`,
    # fallback `n_raw_finishers`) relative to ALL non-COVID catalog years' course median (fixing London 2021 & Vienna 2022!)
    editions["field_size_eff_tmp"] = np.where(
        editions["official_finishers"].notna() & (editions["official_finishers"] > 0),
        editions["official_finishers"].astype(float),
        np.where(editions["n_raw_finishers"] > 0, editions["n_raw_finishers"].astype(float), np.nan)
    )
    nc_med = editions[
        (~editions["year"].isin([2020, 2021, 2022])) & (editions["field_size_eff_tmp"].notna()) & (editions["field_size_eff_tmp"] >= 500)
    ].groupby("course_id")["field_size_eff_tmp"].median().to_dict()
    missing_covid_ref = [
        (r.city, int(r.year), r.course_id)
        for r in editions.itertuples(index=False)
        if (int(r.year) in (2020, 2021, 2022)) and (r.n_clean_finishers > 0) and (r.course_id not in nc_med)
    ]
    assert len(missing_covid_ref) == 0, f"2020-2022 editions missing non-COVID course reference: {missing_covid_ref}"
    editions["is_covid_restricted"] = [
        (int(r.year) in (2020, 2021, 2022)) and (r.n_clean_finishers > 0) and pd.notna(r.field_size_eff_tmp) and (
            (pd.notna(nc_med.get(r.course_id, np.nan)) and (float(r.field_size_eff_tmp) < 0.60 * nc_med.get(r.course_id, np.nan)))
            or ((r.city, int(r.year)) in COVID_MANUAL_RESTRICTED)
        )
        for r in editions.itertuples(index=False)
    ]
    editions.drop(columns=["field_size_eff_tmp"], inplace=True)

    # Explicit Coverage, Representativeness & Verified Course-Profile Inclusion Rule:
    #   - Require n_clean_finishers >= 200 AND not mixed_or_corrupt_excluded
    #   - Exclude severe partial/truncated scrapes: verified coverage < 50.0% (Tokyo 2016/17/18/26: 2.1-2.9% top-1,000)
    #   - Exclude unverified small-sample partial scrapes: official_finishers missing AND n_clean_finishers < 1,000 (Melbourne 2015)
    #   - Require verified CORE course profile matching (city, race) & valid_from_year (excludes spring Orlen Warsaw
    #     2015-2018 which CORE explicitly dissociated from autumn PZU Warsaw's valid_from_year=2019 GPX/DEM profile!)
    base_ok = (editions["n_clean_finishers"] >= 200) & (editions["timing_qa_class"] != "mixed_or_corrupt_excluded")
    is_low_cov_excl = base_ok & editions["coverage_pct"].notna() & (editions["coverage_pct"] < 50.0)
    is_unver_small_excl = base_ok & editions["official_finishers"].isna() & (editions["n_clean_finishers"] < 1000)
    is_no_course_excl = base_ok & (~is_low_cov_excl) & (~is_unver_small_excl) & editions["elev_gain_m"].isna()
    editions["excluded_partial_coverage"] = is_low_cov_excl | is_unver_small_excl
    editions["excluded_no_course_profile"] = is_no_course_excl

    excl_cov_eds = editions[editions["excluded_partial_coverage"]]
    excl_cp_eds = editions[editions["excluded_no_course_profile"]]
    excl_cov_desc = ", ".join(
        f"{r.city} {r.year} (n={r.n_clean_finishers}, cov={r.coverage_pct if pd.notna(r.coverage_pct) else 'unver'}%)"
        for r in excl_cov_eds.itertuples(index=False)
    )
    excl_cp_desc = ", ".join(
        f"{r.city} {r.year} [{r.race}] (n={r.n_clean_finishers})"
        for r in excl_cp_eds.itertuples(index=False)
    )
    print(f"  Coverage/representativeness rule excluded {len(excl_cov_eds)} editions: {excl_cov_desc}")
    print(f"  Verified CORE course-profile rule (MF-4) excluded {len(excl_cp_eds)} editions: {excl_cp_desc}")

    valid_eds = editions[base_ok & (~editions["excluded_partial_coverage"]) & (~editions["excluded_no_course_profile"])].copy().reset_index(drop=True)
    valid_ed_ids = set(valid_eds["edition_id"].to_numpy())
    fin_clean = fin_clean[fin_clean["edition_id"].isin(valid_ed_ids)].copy().reset_index(drop=True)
    dnf_df = dnf_df[dnf_df["edition_id"].isin(valid_ed_ids)].copy().reset_index(drop=True)

    # Hard mathematical assertions: 100% verified course profiles AND strict 1-to-1 city <-> race <-> course_id!
    assert valid_eds["elev_gain_m"].notna().all(), "Found missing elev_gain_m in valid_eds!"
    assert valid_eds.groupby("city")["race"].nunique().max() == 1, "Multiple distinct races found within a single city!"
    assert valid_eds.groupby("course_id")["race"].nunique().max() == 1, "course_id not 1-to-1 with race!"

    # Log final edition counts & exact timing/COVID/DNF breakdown in STROBE
    final_tqa = valid_eds["timing_qa_class"].value_counts().to_dict()
    final_gun_list = [f"{r.city} {r.year}" for r in valid_eds[valid_eds["is_gun_timed"]].itertuples(index=False)]
    final_unass_list = [f"{r.city} {r.year}" for r in valid_eds[valid_eds["is_timing_unassessable"]].itertuples(index=False)]
    final_sd_list = [f"{r.city} {r.year}" for r in valid_eds[valid_eds["is_possible_small_delay_mixed"]].itertuples(index=False)]
    final_covid_list = [f"{r.city} {r.year}" for r in valid_eds[valid_eds["is_covid_rescheduled"]].itertuples(index=False)]
    final_crestr_list = [f"{r.city} {r.year}" for r in valid_eds[valid_eds["is_covid_restricted"]].itertuples(index=False)]
    final_dnf_cities = sorted(valid_eds.loc[valid_eds["n_strict_dnf"] > 0, "city"].unique().tolist())
    cov_s = valid_eds["coverage_pct"].dropna()
    n_lt90 = int((cov_s < 90.0).sum())
    log_strobe(
        "Final analytic cohort (>=200 clean finishers, coverage-qualified >=50%, verified single-race CORE course profile)",
        len(fin_clean), len(valid_eds), valid_eds["city"].nunique(),
        f"Excluded {len(excl_cov_eds)} partial/truncated ({excl_cov_desc}) + {len(excl_cp_eds)} unprofiled separate-race ({excl_cp_desc}); "
        f"Recreational={int((~fin_clean['is_elite']).sum()):,}, Elite={int(fin_clean['is_elite'].sum()):,}, "
        f"Strict DNF={len(dnf_df):,} in {len(final_dnf_cities)}/{valid_eds['city'].nunique()} cities ({', '.join(final_dnf_cities)}); "
        f"timing_classes={final_tqa} (gun={len(final_gun_list)}, unassessable_end={final_unass_list}, small_delay_sym={final_sd_list}); "
        f"COVID_resched={len(final_covid_list)} ({'; '.join(final_covid_list)}), COVID_restricted={len(final_crestr_list)}; "
        f"verified_cov_eds={len(cov_s)}/{len(valid_eds)} [min={cov_s.min():.1f}%, P5={np.percentile(cov_s,5):.1f}%, "
        f"med={cov_s.median():.1f}%, P95={np.percentile(cov_s,95):.1f}%, max={cov_s.max():.1f}%, n_lt90={n_lt90}]"
    )

    # 9. Export comprehensive per-city Age Parsing Audit Table (table0f_age_parsing_audit.csv) on final cohort!
    age_audit_rows = []
    for c_name, cg in fin_clean.groupby("city"):
        vc_src = cg["age_source"].value_counts().to_dict()
        unp_mask = cg["age_source"].isin(["undecoded_bounded_category", "open_unbounded_category"])
        unp = cg.loc[unp_mask, "age_group"].dropna().value_counts().head(5).to_dict()
        unp_str = "; ".join(f"{k}({v})" for k, v in unp.items())
        n_undec = int(vc_src.get("undecoded_bounded_category", 0))
        n_open = int(vc_src.get("open_unbounded_category", 0))
        age_audit_rows.append({
            "city": c_name,
            "n_rows": int(len(cg)),
            "n_exact_age": int(vc_src.get("exact_age", 0)),
            "n_exact_yob": int(vc_src.get("exact_yob", 0)),
            "n_narrow_group_le5": int(vc_src.get("narrow_group_le5", 0)),
            "n_wide_group_gt5": int(vc_src.get("wide_group_gt5", 0)),
            "n_undecoded_bounded": n_undec,
            "n_open_unbounded": n_open,
            "n_unbounded_label": n_undec + n_open,
            "n_missing_raw": int(vc_src.get("missing", 0)),
            "n_minor_exact": int(cg["is_minor_exact"].sum()),
            "n_minor_explicit_label": int(cg["is_minor_explicit_label"].sum()),
            "n_possible_minor_band": int(cg["is_possible_minor_band"].sum()),
            "n_minor_lt18": int(cg["is_minor_lt18"].sum()),
            "pct_age_available": round(100.0 * float(cg["age_clean"].notna().mean()), 2),
            "pct_age_missing_final": round(100.0 * float(cg["age_clean"].isna().mean()), 2),
            "mean_age_parsed": round(float(cg["age_clean"].mean()), 2) if cg["age_clean"].notna().any() else np.nan,
            "top_unparsed_labels": unp_str,
        })
    age_audit_df = pd.DataFrame(age_audit_rows).sort_values("n_rows", ascending=False).reset_index(drop=True)
    vc_all = fin_clean["age_source"].value_counts().to_dict()
    n_undec_all = int(vc_all.get("undecoded_bounded_category", 0))
    n_open_all = int(vc_all.get("open_unbounded_category", 0))
    age_audit_df = pd.concat([age_audit_df, pd.DataFrame([{
        "city": "ALL_CITIES_GLOBAL",
        "n_rows": int(len(fin_clean)),
        "n_exact_age": int(vc_all.get("exact_age", 0)),
        "n_exact_yob": int(vc_all.get("exact_yob", 0)),
        "n_narrow_group_le5": int(vc_all.get("narrow_group_le5", 0)),
        "n_wide_group_gt5": int(vc_all.get("wide_group_gt5", 0)),
        "n_undecoded_bounded": n_undec_all,
        "n_open_unbounded": n_open_all,
        "n_unbounded_label": n_undec_all + n_open_all,
        "n_missing_raw": int(vc_all.get("missing", 0)),
        "n_minor_exact": int(fin_clean["is_minor_exact"].sum()),
        "n_minor_explicit_label": int(fin_clean["is_minor_explicit_label"].sum()),
        "n_possible_minor_band": int(fin_clean["is_possible_minor_band"].sum()),
        "n_minor_lt18": int(fin_clean["is_minor_lt18"].sum()),
        "pct_age_available": round(100.0 * float(fin_clean["age_clean"].notna().mean()), 2),
        "pct_age_missing_final": round(100.0 * float(fin_clean["age_clean"].isna().mean()), 2),
        "mean_age_parsed": round(float(fin_clean["age_clean"].mean()), 2),
        "top_unparsed_labels": "See per-city rows",
    }])], ignore_index=True)
    age_audit_df.to_csv(os.path.join(TAB_DIR, "table0f_age_parsing_audit.csv"), index=False)
    print(f"  Age parsing (v5.3): available={100*fin_clean['age_clean'].notna().mean():.2f}% | "
          f"missing={100*fin_clean['age_clean'].isna().mean():.2f}% | "
          f"minors confirmed={int(fin_clean['is_minor_lt18'].sum()):,} "
          f"(exact={int(fin_clean['is_minor_exact'].sum()):,}, explicit_label={int(fin_clean['is_minor_explicit_label'].sum()):,}) | "
          f"possible_minor_band={int(fin_clean['is_possible_minor_band'].sum()):,} | source breakdown={vc_all}")
    hi_qa = valid_eds[valid_eds["pct_qa_excluded"] > 1.0]
    print(f"  Retained analytic editions with total QA excluded > 1.0%: {len(hi_qa)} "
          f"({', '.join(f'{r.city} {r.year} ({r.pct_qa_excluded:.2f}%)' for r in hi_qa.itertuples(index=False))})")

    # 10. Run Exact-First Repeat-Runner Linkage STRICTLY AFTER Final Edition Filtering!
    name_norm = normalize_runner_names(fin_clean["runner"])
    runner_hash, is_unique_1person, linkage_audit = build_exact_runner_hashes(fin_clean, name_norm)
    fin_clean["runner_hash"] = runner_hash
    fin_clean["is_unique_1person_name"] = is_unique_1person
    del name_norm
    fin_clean.drop(columns=["runner", "age", "age_group"], inplace=True)
    gc.collect()
    linkage_audit.to_csv(os.path.join(TAB_DIR, "table0d_runner_linkage_audit.csv"), index=False)

    # Optimize dtypes
    fin_clean["city"] = fin_clean["city"].astype("category")
    fin_clean["course_id"] = fin_clean["course_id"].astype("category")
    fin_clean["sex"] = fin_clean["sex"].astype("category")
    fin_clean["age_source"] = fin_clean["age_source"].astype("category")
    fin_clean["year"] = fin_clean["year"].astype(np.int16)
    fin_clean["edition_id"] = fin_clean["edition_id"].astype(np.int16)

    # Save parquet outputs
    valid_eds.to_parquet(os.path.join(PROC_DIR, "editions_catalog.parquet"), index=False)
    fin_clean.to_parquet(os.path.join(PROC_DIR, "marathon_splits_clean.parquet"), index=False)
    dnf_df.to_parquet(os.path.join(PROC_DIR, "dnf_records_clean.parquet"), index=False)

    # Save STROBE flow table
    pd.DataFrame(strobe_rows).to_csv(os.path.join(TAB_DIR, "table0b_strobe_flow.csv"), index=False)

    # Save full per-edition catalog audit (all 3 start/end pairs, raw/split coverage, dropped-split finish median!)
    ed_audit_cols = [
        "edition_id", "city", "year", "race", "course_id", "race_date", "start_local_raw", "start_local",
        "start_time_source", "wave_span_min", "climate_zone", "koppen", "continent",
        "timing_basis", "timing_qa_class", "timing_st_pair", "timing_end_pair",
        "med_st_ratio", "med_st_dt_s", "delta_st_dt_s", "med_end_ratio", "med_end_dt_s", "delta_end_dt_s",
        "st_5k10k_ratio", "st_5k10k_dt_s", "st_5k15k_ratio", "st_5k15k_dt_s", "st_10k15k_ratio", "st_10k15k_dt_s",
        "end_40k35k_ratio", "end_40k35k_dt_s", "end_40k30k_ratio", "end_40k30k_dt_s", "end_30k25k_ratio", "end_30k25k_dt_s",
        "is_halted_edition", "halt_reason", "is_covid_rescheduled", "is_covid_restricted",
        "excluded_partial_coverage", "excluded_no_course_profile",
        "official_finishers", "official_source_type", "n_raw_rows", "n_qa_excluded", "pct_qa_excluded",
        "n_qa_split_after_finish", "pct_qa_split_after_finish", "n_qa_split_nonmonotonic", "n_raw_finishers",
        "n_dropped_incomplete_splits", "med_fin_min_dropped_splits", "n_clean_finishers", "median_finish_min",
        "n_exact_dups_removed", "n_slow_gt9h", "n_gt_7h",
        "raw_coverage_pct", "split_complete_pct", "coverage_pct",
        "n_strict_dnf", "n_dns_no_split", "strict_dnf_rate_pct",
        "pct_p1_t20", "pct_female_known", "pct_sex_unknown", "pct_age_missing",
    ]
    editions[ed_audit_cols].to_csv(os.path.join(TAB_DIR, "table0c_edition_catalog_audit.csv"), index=False)

    # Save city-level summary audit table (clean_finishers_verified aligned with official_finishers_sum!)
    valid_eds["_clean_fin_ver"] = np.where(valid_eds["official_finishers"].notna(), valid_eds["n_clean_finishers"], 0)
    audit_city = valid_eds.groupby(["climate_zone", "koppen", "city"]).agg(
        editions=("year", "count"),
        n_eds_with_official=("official_finishers", lambda s: int(s.notna().sum())),
        year_min=("year", "min"),
        year_max=("year", "max"),
        clean_finishers=("n_clean_finishers", "sum"),
        clean_finishers_verified=("_clean_fin_ver", "sum"),
        official_finishers_sum=("official_finishers", lambda s: s.sum(min_count=1)),
        median_coverage_pct=("coverage_pct", "median"),
        min_coverage_pct=("coverage_pct", "min"),
        max_coverage_pct=("coverage_pct", "max"),
        strict_dnf_records=("n_strict_dnf", "sum"),
        dns_no_split=("n_dns_no_split", "sum"),
        n_slow_gt9h=("n_slow_gt9h", "sum"),
        start_local_range=("start_local", lambda s: "/".join(sorted(s.unique()))),
        pct_p1_t20=("pct_p1_t20", "mean"),
        pct_sex_unknown=("pct_sex_unknown", "mean"),
        pct_age_missing=("pct_age_missing", "mean"),
        elev_gain_m=("elev_gain_m", "first"),
        lat=("course_lat", "first"),
        lon=("course_lon", "first"),
    ).reset_index().sort_values("clean_finishers", ascending=False)
    for rc_col in ["pct_p1_t20", "pct_sex_unknown", "pct_age_missing", "median_coverage_pct", "min_coverage_pct", "max_coverage_pct"]:
        audit_city[rc_col] = audit_city[rc_col].round(2)
    audit_city.to_csv(os.path.join(TAB_DIR, "table0_data_audit.csv"), index=False)

    print("\n=== FINAL CLEAN COHORT SUMMARY (v5) ===")
    print(f"Valid editions: {len(valid_eds)} | Cities (=Single-Race Courses): {valid_eds['city'].nunique()} | "
          f"Clean split-complete finishers: {len(fin_clean):,} | Recreational: {int((~fin_clean['is_elite']).sum()):,}")
    print(f"Sex breakdown: F={100*(fin_clean['sex']=='F').mean():.2f}% of all "
          f"({100*(fin_clean['sex']=='F').sum()/max((fin_clean['sex']!='U').sum(),1):.2f}% of known sex), "
          f"U={100*(fin_clean['sex']=='U').mean():.2f}%")
    print(f"Age missing (all clean): {100*fin_clean['age_clean'].isna().mean():.2f}% | "
          f"Age missing (recreational): {100*fin_clean.loc[~fin_clean['is_elite'], 'age_clean'].isna().mean():.2f}%")
    print("\nBy Climate Stratum:")
    print(valid_eds.groupby("climate_zone").agg(
        cities=("city", "nunique"),
        editions=("year", "count"),
        finishers=("n_clean_finishers", "sum")
    ).to_string())
    print("\nSaved Step 01 (v5) outputs successfully.")


if __name__ == "__main__":
    main()
