"""Evaluate the frozen Dec 22–28 selection, without retraining.
python check_blind.py /path/to/updated/history/games.parquet
Use a Steam Launch Window release after completion of week-one counts in January 2027.
"""

import argparse, hashlib
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results" / "prerelease"
parser = argparse.ArgumentParser()
parser.add_argument("history")
args = parser.parse_args()
p = ROOT / "forecast_2026_12_22.csv"
digest = hashlib.sha256(p.read_bytes()).hexdigest()
assert (
    digest == (ROOT / "blind.sha256").read_text().strip()
), "Wrong version of the forecast file"
g = pd.read_csv(p)
h = pd.read_parquet(
    args.history,
    columns=[
        "appid",
        "launch_date",
        "launch_type",
        "reviews_7d",
        "reviews_early_fetched",
    ],
)
assert h.appid.is_unique
w = h[
    (h.launch_type == "full")
    & pd.to_datetime(h.launch_date).between("2026-12-22", "2026-12-28")
]
if (
    pd.to_datetime(h.launch_date).max() < pd.Timestamp("2027-01-05")
    or w.empty
    or w.reviews_7d.isna().any()
    or pd.to_datetime(w.launch_date).nunique() != 7
):
    raise SystemExit(
        "Данные неполны. Нужен более поздний снимок с полными счётчиками первой недели."
    )
cutoff = w.reviews_7d.quantile(0.75)
assert cutoff > 0
g["hit"] = g.appid.isin(w.loc[w.reviews_7d.ge(cutoff), "appid"])
k = g[g.selected]
print(
    "Порог",
    cutoff,
    "выбрано",
    len(k),
    "попадания",
    k.hit.sum(),
    "точность",
    k.hit.mean(),
    "случайный отбор",
    g.hit.mean(),
    "нет в истории",
    (~g.appid.isin(h.appid)).sum(),
)
