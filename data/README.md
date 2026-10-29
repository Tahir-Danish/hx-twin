# data/ (git-ignored except this file)

Nothing here is committed. Where each folder comes from and what may be done with it:

| Folder | Contents | Made by | Status |
|---|---|---|---|
| `raw/rp1043_figshare/` | `ASHRAE_RP-1043.zip` (figshare DOI 10.6084/m9.figshare.28435232, md5 `390f7619c61c43b05f425f10c249aba8`) and `extracted/Chiller Data/` | downloaded by hand (see README, Data) | **the measured data of this project; never edit these files** |
| `processed/` | tidy SI tables built from `raw/` | `scripts/build_dataset.py` | regenerated; safe to delete |
| `rejected/kaggle_chiller_synthetic/` | Kaggle "Chiller Fault Detection Diagnostics Dataset" (8 parquet files, about 860 MB) | downloaded on 2026-10-29 | **not used**: generated data presented as RP-1043 (evidence in README, Data); kept only as evidence, safe to delete |

Rule: raw files are used exactly as recorded. Every exclusion or correction is a written rule (README, Data) that the
code applies; files are never edited by hand.
