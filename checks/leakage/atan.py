"""One-card sensitivity test for appID 2707360. Keep the two sibling folders together."""

from pathlib import Path
import sys, argparse
import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from catboost import CatBoostClassifier
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "languages"))
from language_check import prepare, features

ap = argparse.ArgumentParser()
ap.add_argument("repository", type=Path)
ap.add_argument("--predictions", type=Path)
args = ap.parse_args()
threadpool_limits(2)
d = prepare(args.repository / "data/steam_games.parquet")
ref = pd.read_parquet(
    args.predictions or args.repository / "results/predictions_2024.parquet"
)
train = d[d.year < 2024]
game = d[d.appID.eq("2707360")].copy()
suffix = "Winner of the 2025 BAFTA Student Award!"
assert len(game) == 1 and game.short_description.iloc[0].endswith(suffix)
cf = game.copy()
cf["short_description"] = cf.short_description.str.removesuffix(suffix).str.rstrip()
both = pd.concat([game, cf], ignore_index=True)
# Refit just the two final base models, including text length.
vec = DictVectorizer(sparse=False, dtype=np.float32)
a = vec.fit_transform([features(r) for r in train.itertuples()])
keep = (a != 0).sum(axis=0) >= 10
b = vec.transform([features(r) for r in both.itertuples()])
boost = CatBoostClassifier(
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
cat = boost.fit(a[:, keep], train.target).predict_proba(b[:, keep])[:, 1]
tf = TfidfVectorizer(
    ngram_range=(1, 1),
    min_df=4,
    max_features=45000,
    sublinear_tf=True,
    dtype=np.float32,
)
lr = LogisticRegression(C=1.0, solver="liblinear", max_iter=1000, random_state=42)
lr.fit(tf.fit_transform(train.short_description), train.target)
text = lr.predict_proba(tf.transform(both.short_description))[:, 1]
# Recover the saved logistic map from predicted probabilities alone, never using target.
x = np.column_stack([np.ones(len(ref)), ref.stack_cat_base, ref.stack_text_base])
logit = np.log(ref["stack"] / (1 - ref["stack"]))
coef = np.linalg.lstsq(x, logit, rcond=None)[0]
assert np.max(np.abs(x @ coef - logit)) < 1e-10
score = 1 / (1 + np.exp(-np.column_stack([np.ones(2), cat, text]) @ coef))
orig = ref[ref.appID.eq("2707360")].iloc[0]
np.testing.assert_allclose(
    [cat[0], text[0], score[0]],
    [orig.stack_cat_base, orig.stack_text_base, orig["stack"]],
    atol=1e-8,
    rtol=0,
)
q = ref[ref.quarter.eq(orig.quarter)]
k = int(np.ceil(0.1 * len(q)))


def rank(v):
    other = q[~q.appID.eq("2707360")]
    return int(
        1
        + (
            (other["stack"] > v) | ((other["stack"] == v) & (other.appID < "2707360"))
        ).sum()
    )


r = pd.DataFrame(
    dict(
        scenario=["as_saved", "without_award"],
        cat=cat,
        text=text,
        score=score,
        rank=[rank(v) for v in score],
        budget=k,
    )
)
print(r.to_string(index=False))
r.to_csv(Path(__file__).with_name("atan.csv"), index=False)
