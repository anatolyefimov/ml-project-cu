"""Reproduce the fixed stack from steam-models da96f60, then drop feature groups.

Use the project's requirements.txt on Python 3.14.
python language_check.py /path/to/data/steam_games.parquet
Optional --reference DIR checks predictions against predictions_202{3,4}.parquet.
Outputs are separate from the training notebooks.
"""

from pathlib import Path
import argparse, hashlib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

SHA = "775b17f2a5a52b96a8441739cd0dd4939916335b6edeebbfc4a1b238388c5a77"
MODES = {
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


def features(r):
    f = {k: int(getattr(r, k)) for k in ["windows", "mac", "linux"]}
    f["description_len"] = np.log1p(len(r.short_description))
    f["language_count"] = len(r.supported_languages)
    for field, items in [
        ("genre", r.genres),
        ("mode", set(r.categories) & MODES),
        ("lang", r.supported_languages),
    ]:
        for v in items:
            f[field + "=" + str(v)] = 1
    return f


def prepare(path):
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == SHA
    cols = (
        "appID name release_date positive negative windows mac linux genres "
        "categories supported_languages short_description"
    ).split()
    d = pd.read_parquet(path, columns=cols)
    d["release_date"] = pd.to_datetime(d.release_date)
    d["year"] = d.release_date.dt.year
    test = d.name.fillna("").str.contains(r"\bplaytest\s*$", case=False)
    d = (
        d.loc[d.year.between(2015, 2024) & ~test]
        .sort_values(["release_date", "appID"])
        .reset_index(drop=True)
    )
    assert len(d) == 89199 and d.appID.is_unique
    d["short_description"] = d.short_description.fillna("")
    d["quarter"] = d.release_date.dt.to_period("Q").astype(str)
    d["reviews"] = d.positive + d.negative
    d["target"] = d.reviews.ge(
        d.groupby("quarter").reviews.transform("quantile", q=0.75)
    ).astype(int)
    return d


def boost(a, b, y):
    clf = CatBoostClassifier(
        iterations=300,
        depth=6,
        learning_rate=0.08,
        l2_leaf_reg=4,
        thread_count=4,
        verbose=False,
        random_seed=42,
        allow_writing_files=False,
        loss_function="Logloss",
    )
    return clf.fit(a, y).predict_proba(b)[:, 1]


def measure(frame, name, score):
    f = frame.assign(score=score).sort_values(
        ["quarter", "score", "appID"], ascending=[True, False, True]
    )
    by = f.groupby("quarter")
    f["selected"] = by.cumcount() < np.ceil(0.1 * by.appID.transform("size"))
    for period, g in [(str(f.year.iloc[0]), f), *f.groupby("quarter")]:
        k = int(g.selected.sum())
        hits = int(g.loc[g.selected, "target"].sum())
        yield dict(
            period=period,
            model=name,
            n=len(g),
            selected=k,
            hits=hits,
            precision=hits / k,
            recall=hits / g.target.sum(),
            ap=average_precision_score(g.target, g.score),
        )


def run(args):
    threadpool_limits(2)
    d = prepare(args.data)
    rows = [features(r) for r in d.itertuples()]
    preds = {}
    results = []
    for year in range(2020, 2025):
        tr = d.year.lt(year)
        va = d.year.eq(year)
        y = d.target[tr].to_numpy()
        tf = TfidfVectorizer(
            ngram_range=(1, 1),
            min_df=4,
            max_features=45000,
            sublinear_tf=True,
            dtype=np.float32,
        )
        lr = LogisticRegression(
            C=1.0, solver="liblinear", max_iter=1000, random_state=42
        )
        lr.fit(tf.fit_transform(d.short_description[tr]), y)
        text = lr.predict_proba(tf.transform(d.short_description[va]))[:, 1]
        vec = DictVectorizer(sparse=False, dtype=np.float32)
        a = vec.fit_transform(rows[: int(tr.sum())])
        b = vec.transform(rows[int(tr.sum()) : int(tr.sum() + va.sum())])
        keep = (a != 0).sum(axis=0) >= 10
        keys = vec.get_feature_names_out()
        lang = np.array([k == "language_count" or k.startswith("lang=") for k in keys])
        p = {"text_base": text}
        for name, mask in [("full", keep), ("no_lang", keep & ~lang)]:
            cat = boost(a[:, mask], b[:, mask], y)
            pair = np.column_stack([cat, text])
            p["cat_" + name] = cat
            if year >= 2023:
                prev = np.vstack([preds[t][name] for t in range(2020, year)])
                target = d.target[d.year.between(2020, year - 1)].to_numpy()
                meta = LogisticRegression(random_state=42).fit(prev, target)
                p["stack_" + name] = meta.predict_proba(pair)[:, 1]
            preds.setdefault(year, {})[name] = pair
            print(year, name, int(mask.sum()), flush=True)
        if year < 2023:
            continue
        frame = d.loc[va, ["appID", "year", "quarter", "target"]].copy()
        if args.reference:
            ref = pd.read_parquet(args.reference / f"predictions_{year}.parquet")
            for k in ["appID", "quarter", "target"]:
                np.testing.assert_array_equal(frame[k].to_numpy(), ref[k].to_numpy())
            for k, r in [
                ("stack_full", "stack"),
                ("cat_full", "stack_cat_base"),
                ("text_base", "stack_text_base"),
            ]:
                diff = max(abs(p[k] - ref[r].to_numpy()))
                print(year, k, "max difference", diff, flush=True)
                np.testing.assert_allclose(p[k], ref[r].to_numpy(), atol=1e-6, rtol=0)
        for name, mask in [
            ("cat_lang_only", keep & lang),
            ("cat_count_only", keep & (keys == "language_count")),
            ("cat_no_lang_no_description", keep & ~lang & (keys != "description_len")),
        ]:
            p[name] = boost(a[:, mask], b[:, mask], y)
        p["sort_by_count"] = d.supported_languages[va].map(len).to_numpy()
        for name, score in p.items():
            results.extend(measure(frame, name, score))
        report = pd.DataFrame(results)
        print(report.loc[report.period == str(year)].to_string(index=False), flush=True)
        report.to_csv(Path(__file__).with_name("language_results.csv"), index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--reference", type=Path)
    run(parser.parse_args())
