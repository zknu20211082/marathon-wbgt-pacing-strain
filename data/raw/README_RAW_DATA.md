# Pace Notes CORE raw data

The study uses the *Pace Notes marathon and half marathon race results* corpus (CORE),
Figshare version 4, DOI [10.6084/m9.figshare.34858428.v4](https://doi.org/10.6084/m9.figshare.34858428.v4).
The CORE documentation states the licence as CC BY 4.0. The analysis uses the CORE snapshot of
30 November 2026 and only the marathon distance. Please keep the source, version and attribution
when reusing these data.

## Download

Archive: [pace-notes-CORE-20261130-0925.tar.gz](https://ndownloader.figshare.com/files/72057172)
(455,267,666 bytes; Figshare file id 72057172, see the
[Figshare file metadata](https://api.figshare.com/v2/articles/34858428/versions/4)).

Run the following commands from the repository root, or download the archive manually and extract it
into `data/raw/pace_notes_core/`. On Windows PowerShell use `curl.exe`; on macOS or Linux use `curl`.

```powershell
curl.exe -fL "https://ndownloader.figshare.com/files/72057172" -o data/raw/pace-notes-CORE-20261130-0925.tar.gz
python -c "from pathlib import Path; Path('data/raw/pace_notes_core').mkdir(exist_ok=True)"
tar -xzf data/raw/pace-notes-CORE-20261130-0925.tar.gz -C data/raw/pace_notes_core
python -I -B -X utf8 src/01_ingest_and_select_races.py
```

## Expected layout

`src/01_ingest_and_select_races.py` reads the six Parquet files below. Keep the top-level folder of the
archive and do not add an extra folder level.

```text
data/raw/pace_notes_core/pace-notes-marathon-half-20261130-0925/
├── race_records.parquet
├── race_conditions.parquet
├── course_profiles.parquet
├── edition_meta.parquet
├── qa_row_flags.parquet
└── pending_review_flags.parquet
```

`person-ids-v5.1-persons.parquet` is not used by the analysis scripts and does not need to be downloaded.
The raw corpus is not stored in this repository (see `.gitignore`).
