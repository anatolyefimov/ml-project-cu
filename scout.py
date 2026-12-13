"""Score game cards with the model from this experiment."""
import numpy as np
from scipy import sparse

modes = {"Single-player","Multi-player","Co-op","PvP","Online Co-op","Online PvP","Shared/Split Screen Co-op","LAN Co-op","LAN PvP"}
def features(row):
    f = {k:int(getattr(row,k)) for k in ["windows","mac","linux"]}
    f["description_len"] = np.log1p(len(row.short_description))
    f["language_count"] = len(row.supported_languages)
    for field, values in [("genre",row.genres),("mode",set(row.categories)&modes),("lang",row.supported_languages)]:
        for v in values:
            f[field+"="+str(v)] = 1
    return f


def predict(bundle, cards):
    """Input columns: windows, mac, linux, genres, categories, supported_languages, short_description."""
    cards=cards.copy()
    cards["short_description"]=cards.short_description.fillna("")
    rows=[features(row) for row in cards.itertuples()]
    tab=bundle["tab_encoder"].transform(rows)[:,bundle["columns"]]
    winner=bundle["winner"]
    if "booster" in bundle:
        cat_score=bundle["booster"].predict_proba(tab)[:,1]
        if winner=="catboost":
            return cat_score
    if "scaler" in bundle:
        design=sparse.csr_matrix(bundle["scaler"].transform(tab))
    if "tfidf" in bundle:
        words=bundle["tfidf"].transform(cards.short_description)
        design=sparse.hstack([design,words],format="csr") if winner=="combined" else words
    linear_score=bundle["linear"].predict_proba(design)[:,1]
    if winner=="blend":
        return (cat_score+linear_score)/2
    if winner=="stack":
        return bundle["meta"].predict_proba(np.column_stack([cat_score,linear_score]))[:,1]
    return linear_score
