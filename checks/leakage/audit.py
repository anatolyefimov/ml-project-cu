"""Audit the fixed predictions of steam-models da96f60. No model selection or refit.
python audit.py path/to/repository [--cache /path/to/archives]
"""

from pathlib import Path
import argparse, csv, hashlib, ast, subprocess
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

parser = argparse.ArgumentParser()
parser.add_argument("repository", type=Path)
parser.add_argument("--cache", type=Path, default=Path("archive"))
parser.add_argument("--predictions", type=Path)
args = parser.parse_args()
out = Path(__file__).resolve().parent
args.cache.mkdir(exist_ok=True, parents=True)


def verify(p, sha):
    with p.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError(f"Unexpected file hash: {p}")
    return p


def get(name, rev, path, sha):
    p = args.cache / name
    if not p.exists():
        url = f"https://huggingface.co/datasets/FronkonGames/steam-games-dataset/resolve/{rev}/{path}"
        tmp = p.with_suffix(".partial")
        subprocess.run(
            ["curl", "-fLsS", "--retry", "2", url, "-o", str(tmp)], check=True
        )
        verify(tmp, sha).replace(p)
    return verify(p, sha)


source = verify(
    args.repository / "data/steam_games.parquet",
    "775b17f2a5a52b96a8441739cd0dd4939916335b6edeebbfc4a1b238388c5a77",
)
old23 = get(
    "history.parquet",
    "1143d95ec71f34f1bed06d4f3a5d8ff513e810fc",
    "data/train-00000-of-00001-e2ed184370a06932.parquet",
    "ca508f6240901d0d225228e8d3efb8a18833d06a0af0e1374128f080bd4842e9",
)
old25 = get(
    "history25.csv",
    "6ba55046b084aba5cbd62c64ce38fa7182058e42",
    "games.csv",
    "c621746e5c6d60bd193d7748ed4b32d06c6e25d1bad81fd4615d24f74b7a2ce5",
)
cols = [
    "AppID",
    "Name",
    "Release date",
    "Positive",
    "Negative",
    "Supported languages",
    "Genres",
    "Categories",
    "Windows",
    "Mac",
    "Linux",
]
dec = pd.read_parquet(old23, columns=cols)
with old25.open(encoding="utf-8-sig", newline="") as file:
    header = next(csv.reader(file))
    # The source header concatenates Discount and DLC count. Data rows have both fields.
    assert header[7] == "DiscountDLC count"
    header[7:8] = ["Discount", "DLC count"]
    apr = pd.read_csv(file, names=header, usecols=cols)
for old in [dec, apr]:
    old["appID"] = old.AppID.astype(str)
    old["then"] = pd.to_datetime(old["Release date"], format="mixed", errors="raise")
    old["before"] = old.Positive + old.Negative
    assert old.appID.is_unique
d = pd.read_parquet(
    source,
    columns="appID name release_date positive negative short_description genres supported_languages categories windows mac linux".split(),
)
d["date"] = pd.to_datetime(d.release_date)
d = d[
    d.date.dt.year.between(2015, 2024)
    & ~d.name.fillna("").str.contains(r"\bplaytest\s*$", case=False)
].copy()
d["quarter"] = d.date.dt.to_period("Q").astype(str)
d["reviews"] = d.positive + d.negative
d["threshold"] = d.groupby("quarter").reviews.transform("quantile", q=0.75)
d["target"] = d.reviews.ge(d.threshold)
tr = d[d.date.dt.year < 2024].copy()
te = d[d.date.dt.year == 2024].copy()
ref = pd.read_parquet(
    args.predictions or args.repository / "results/predictions_2024.parquet"
)
assert (
    len(te) == len(ref) == 18074
    and len(tr) == 71125
    and not set(tr.appID) & set(te.appID)
)
te = te.merge(
    ref[["appID", "stack", "target", "quarter"]],
    on=["appID", "target", "quarter"],
    validate="one_to_one",
)
assert len(te) == 18074
te = te.sort_values(["quarter", "stack", "appID"], ascending=[True, False, True])


def pick(f):
    by = f.groupby("quarter")
    return by.cumcount() < np.ceil(by.appID.transform("size") * 0.1)


te["selected"] = pick(te)
assert te.selected.sum() == 1808 and te[te.selected].target.sum() == 1334


def norm(s):
    return s.fillna("").str.strip().str.casefold().str.replace(r"\s+", " ", regex=True)


te["repeat_text"] = norm(te.short_description).isin(norm(tr.short_description)) & norm(
    te.short_description
).ne("")
te["repeat_name"] = norm(te.name).isin(norm(tr.name)) & norm(te.name).ne("")
te["dec23"] = te.appID.isin(dec.appID)
te["reviews23"] = te.appID.isin(dec.loc[dec.before > 0, "appID"])
te["pre24_in_apr25"] = te.appID.isin(apr.loc[apr.then.dt.year < 2024, "appID"])
te["ea_now"] = te.genres.map(lambda a: "Early Access" in a)
te["ea_before"] = te.appID.isin(
    dec.loc[dec.Genres.fillna("").str.contains("Early Access"), "appID"]
)
te["pre_known"] = te.dec23 | te.pre24_in_apr25
te["strict_filter"] = te.pre_known | te.ea_now | te.repeat_text | te.repeat_name
checks = []
for name in [
    "baseline",
    "dec23",
    "reviews23",
    "pre_known",
    "ea_now",
    "ea_before",
    "repeat_text",
    "repeat_name",
    "strict_filter",
]:
    mask = te[name] if name != "baseline" else te.selected & False
    sub = te.loc[~mask].copy()
    y = sub.reviews.ge(sub.groupby("quarter").reviews.transform("quantile", q=0.75))
    sel = pick(sub)
    checks.append(
        dict(
            excluded=name,
            removed=int(mask.sum()),
            old_picks=int(te[mask].selected.sum()),
            old_hits=int(te[mask & te.selected].target.sum()),
            n=len(sub),
            selected=int(sel.sum()),
            hits=int(y[sel].sum()),
            precision=y[sel].mean(),
            ap=average_precision_score(y, sub["stack"]),
            positive_fraction=y.mean(),
        )
    )
report = pd.DataFrame(checks)
print(report.to_string(index=False))
report.to_csv(out / "sensitivity.csv", index=False)
te[te.dec23].merge(dec[["appID", "Name", "then", "before", "Genres"]], on="appID")[
    [
        "appID",
        "Name",
        "name",
        "then",
        "date",
        "before",
        "reviews",
        "threshold",
        "target",
        "selected",
        "Genres",
    ]
].sort_values("before", ascending=False).to_csv(out / "overlap_2023.csv", index=False)
modes = {
    "Single-player",
    "Multi-player",
    "Co-op",
    "PvP",
    "Online Co-op",
    "Online PvP",
    "Shared/Split Screen Co-op",
    "LAN Co-op",
    "LAN PvP",
}


def new_sets(s):
    return s.map(lambda x: frozenset(str(k).strip() for k in x if str(k).strip()))


def old_sets(s):
    return new_sets(s.fillna("").str.split(","))


def changes(frame, archive, name):
    x = frame.merge(archive, on="appID", validate="one_to_one")
    stable = x.date.eq(x.then)
    z = x.loc[stable].copy()
    old_cut = z.groupby("quarter").before.transform("quantile", q=0.75)
    new_cut = z.groupby("quarter").reviews.transform("quantile", q=0.75)
    y1 = z.before.ge(old_cut)
    y2 = z.reviews.ge(new_cut)

    def parse(s):
        if pd.isna(s) or s == "":
            return []
        try:
            v = ast.literal_eval(s)
        except (ValueError, SyntaxError):
            # Legacy CSV has unquoted apostrophes in e.g. K’iche’.
            v = [
                item.strip().strip(chr(39) + chr(34))
                for item in s.strip("[]").split(",")
                if item.strip()
            ]
        assert isinstance(v, list)
        return v

    old_lang = z["Supported languages"].map(parse)
    change_language = new_sets(z.supported_languages) != new_sets(old_lang)
    change_genre = new_sets(z.genres) != old_sets(z.Genres)
    change_modes = new_sets(z.categories).map(lambda a: a & modes) != old_sets(
        z.Categories
    ).map(lambda a: a & modes)
    change_os = pd.concat(
        [z[k].ne(z[k.title()]) for k in ["windows", "mac", "linux"]], axis=1
    ).any(axis=1)
    return dict(
        sample=name,
        matched=len(x),
        different_dates=int((~stable).sum()),
        stable_dates=len(z),
        changed_label_on_common_rows=int((y1 != y2).sum()),
        up=int((~y1 & y2).sum()),
        down=int((y1 & ~y2).sum()),
        more_reviews=int((z.reviews > z.before).sum()),
        less_reviews=int((z.reviews < z.before).sum()),
        crossed_fixed_cutoff=int((z.before.lt(z.threshold) & z.target).sum()),
        language_set=int(change_language.sum()),
        language_count=int((old_lang.map(len) != z.supported_languages.map(len)).sum()),
        genres=int(change_genre.sum()),
        modes=int(change_modes.sum()),
        platforms=int(change_os.sum()),
    )


stats = pd.DataFrame(
    [
        changes(tr, dec, "train_dec23"),
        changes(tr, apr, "train_apr25"),
        changes(te, apr, "test_apr25"),
    ]
)
print(stats.to_string(index=False))
stats.to_csv(out / "snapshot_changes.csv", index=False)
print(
    te.loc[
        te.appID.isin(["2707360", "526870", "251570", "1782120"]),
        ["name", "date", "target", "reviews", "selected", "stack"],
    ]
)
