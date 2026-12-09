"""Amazon Reviews 2023, All_Beauty: product review momentum and negative-review risk.

Tables: product (meta, no post-hoc aggregates), review_event (who reviewed what, when),
review_rating (the star rating, visible one day after the review is written).

A. product_reviews_90d (regression, entity product): reviews received in the 90 days after
   the anchor. Context anchors 2021-07-01 and 2021-10-01, query anchor 2022-01-01.
B. review_negative (classification, entity review_event): will this review be 1-2 stars?
   Context = reviews from 2021, query = reviews from 2022-2023.
Kumo Relational (hosted) vs LightGBM on time-correct product aggregates vs simple baselines.

usage: python exp_ar23.py [prep|volume|negative|all]
"""

from __future__ import annotations

import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

from nim import (RAW, WORK, clf_report, done, frame_profile, prob_col, reg_report, relational_examples,
                 save_results)

SRC = RAW / "Amazon-Reviews-2023"
W = WORK / "ar23"
W.mkdir(parents=True, exist_ok=True)
SEED = 0
CTX_ANCHORS = [pd.Timestamp("2021-07-01"), pd.Timestamp("2021-10-01")]
Q_ANCHOR = pd.Timestamp("2022-01-01")
N_CTX, N_Q = 3000, 10_000


def prep():
    if done("ar23_dataset"):
        return
    path = SRC / "raw/review_categories/All_Beauty.jsonl"
    r = pd.read_json(path, lines=True, dtype={"user_id": str, "asin": str, "parent_asin": str})
    r["ts"] = pd.to_datetime(r.timestamp, unit="ms")
    r = r.sort_values("ts").reset_index(drop=True)
    r["review_id"] = np.arange(len(r))
    mpath = SRC / "raw_meta_All_Beauty/full-00000-of-00001.parquet"
    meta = pd.read_parquet(mpath, columns=["parent_asin", "title", "price", "store", "features", "description"])
    meta["price"] = pd.to_numeric(meta.price.str.replace(r"[^0-9.]", "", regex=True), errors="coerce")
    meta["n_features"] = meta.features.map(len)
    meta["desc_len"] = meta.description.map(lambda d: sum(len(x) for x in d))
    meta["title_len"] = meta.title.fillna("").str.len()
    top_stores = meta.store.value_counts().index[:300]
    meta["store"] = meta.store.where(meta.store.isin(top_stores), "other")
    product = meta[["parent_asin", "price", "store", "n_features", "desc_len", "title_len"]].drop_duplicates("parent_asin")
    product = product[product.parent_asin.isin(r.parent_asin)]
    r = r[r.parent_asin.isin(product.parent_asin)]
    r["negative"] = (r.rating <= 2).astype(int)
    r[["review_id", "parent_asin", "user_id", "ts", "rating", "negative", "verified_purchase"]].to_parquet(W / "reviews.parquet")
    product.to_parquet(W / "product.parquet")
    save_results("ar23_dataset", {"dataset_profile": {
        "source": "McAuley Lab Amazon Reviews 2023, All_Beauty category (one of 33 categories; full corpus 571M reviews)",
        "reviews_jsonl": frame_profile("reviews (All_Beauty)", r, "ts", path),
        "meta": frame_profile("product meta", meta, None, mpath),
        "users": int(r.user_id.nunique()), "reviews_per_user_mean": float(r.groupby("user_id").size().mean()),
        "dropped_columns": "review text/title/images (text payload), helpful_vote/average_rating/rating_number "
                           "(measured at crawl time, would leak the future)"}}, complete=True)


def load():
    return pd.read_parquet(W / "reviews.parquet"), pd.read_parquet(W / "product.parquet")


def schema_for(r, product):
    from sdm_client import Relationship, Schema

    event = r[["review_id", "parent_asin", "user_id", "ts", "verified_purchase"]].copy()
    event["verified_purchase"] = event.verified_purchase.astype(int)
    rating = r[["review_id", "parent_asin", "ts", "rating"]].rename(columns={"review_id": "rating_id"})
    rating["known_at"] = rating.ts + pd.Timedelta(days=1)
    rating = rating.drop(columns=["ts"])
    tables = {"product": product, "review_event": event, "review_rating": rating}
    schema = Schema.from_data(
        tables, primary_keys={"product": "parent_asin", "review_event": "review_id", "review_rating": "rating_id"},
        time_columns={"product": None, "review_event": "ts", "review_rating": "known_at"},
        relationships=[Relationship("review_event", "parent_asin", "product", "parent_asin"),
                       Relationship("review_rating", "parent_asin", "product", "parent_asin")])
    schema.tables["product"].columns["store"].stype = "categorical"  # inferred as text, which the model skips
    return schema, {k: frame_profile(k, v) for k, v in tables.items()}


def product_feats(r, rows):
    """Time-correct product aggregates for (parent_asin, timestamp) rows, strictly before the timestamp."""
    out = []
    for anchor, g in rows.groupby("timestamp"):
        h = r[(r.ts < anchor) & r.parent_asin.isin(g.parent_asin)]
        f = pd.DataFrame(index=pd.Index(g.parent_asin.unique(), name="parent_asin"))
        for d in (30, 90, 365):
            hw = h[h.ts >= anchor - pd.Timedelta(days=d)].groupby("parent_asin")
            f[f"n_{d}d"] = hw.size()
            f[f"neg_{d}d"] = hw.negative.mean()
        ga = h.groupby("parent_asin")
        f["n_all"], f["rating_mean"], f["neg_all"] = ga.size(), ga.rating.mean(), ga.negative.mean()
        f["days_since_last"] = (anchor - ga.ts.max()).dt.days
        f["days_since_first"] = (anchor - ga.ts.min()).dt.days
        f = f.fillna({c: 0 for c in f if c.startswith("n_")}).reset_index()
        f["timestamp"] = anchor
        out.append(g.merge(f, on=["parent_asin", "timestamp"], how="left"))
    return pd.concat(out, ignore_index=True)


def volume_rows(r, anchor):
    """Products reviewed in the year before `anchor`; target = reviews in the 90 days after."""
    act = r[(r.ts < anchor) & (r.ts >= anchor - pd.Timedelta(days=365))].parent_asin.unique()
    fut = r[(r.ts >= anchor) & (r.ts < anchor + pd.Timedelta(days=90))].groupby("parent_asin").size()
    return pd.DataFrame({"parent_asin": act, "timestamp": anchor, "y": fut.reindex(act).fillna(0).to_numpy()})


def volume():
    if done("ar23_volume"):
        return
    r, product = load()
    schema, tprof = schema_for(r, product)
    from sdm_client.relational_task import RelationalTask

    train = pd.concat([volume_rows(r, a) for a in CTX_ANCHORS], ignore_index=True)
    test = volume_rows(r, Q_ANCHOR).sample(n=N_Q, random_state=SEED).reset_index(drop=True)
    ctx = train.sample(n=N_CTX, random_state=SEED)
    c = pd.DataFrame({"ENTITY": ctx.parent_asin, "ANCHOR_TIMESTAMP": ctx.timestamp, "TARGET": ctx.y.astype(float)})
    q = pd.DataFrame({"ENTITY": test.parent_asin, "ANCHOR_TIMESTAMP": test.timestamp})
    out, man = relational_examples(schema, RelationalTask(kind="regression", entity_table="product"), c, q,
                                   rows_per_call=3000, num_neighbors=[48, 8])
    res = {"task": {"name": "product_reviews_90d", "kind": "regression", "entity": "product",
                    "context_anchors": [str(a.date()) for a in CTX_ANCHORS], "query_anchor": str(Q_ANCHOR.date()),
                    "eligible": "products with a review in the 365 days before the anchor",
                    "train_rows_available": len(train), "test_rows_available": int(len(volume_rows(r, Q_ANCHOR))),
                    "test_rows_sampled": N_Q, "target_mean": float(test.y.mean()), "share_zero": float((test.y == 0).mean())},
           "relational_tables": tprof, "models": {}, "manifests": {}}
    name = f"Kumo Relational (ctx={N_CTX})"
    res["models"][name] = reg_report(test.y, np.clip(out["prediction"].to_numpy(), 0, None))
    res["manifests"][name] = man | {"labeled_examples_from": "products at anchors 2021-07-01 and 2021-10-01"}

    trf = product_feats(r, train).merge(product, on="parent_asin", how="left")
    tef = product_feats(r, test).merge(product, on="parent_asin", how="left")
    trf["store"], tef["store"] = trf.store.astype("category"), pd.Categorical(tef.store, categories=trf.store.astype("category").cat.categories)
    feats = [c for c in trf.columns if c not in ("parent_asin", "timestamp", "y")]
    gbm = lgb.LGBMRegressor(objective="l1", n_estimators=400, learning_rate=0.05, num_leaves=63, verbose=-1, random_state=SEED)
    gbm.fit(trf[feats], trf.y)
    res["models"]["LightGBM + review aggregates"] = reg_report(tef.y, gbm.predict(tef[feats]))
    res["models"]["Persistence (reviews in last 90 days)"] = reg_report(tef.y, tef.n_90d.to_numpy())
    res["models"]["Global median (train)"] = reg_report(test.y, np.full(len(test), train.y.median()))
    res["lightgbm_setup"] = {"train_rows": len(trf), "features": feats}
    for k, v in res["models"].items():
        print(f"{k:45s} mae={v['mae']:.3f} spearman={v['spearman']:.3f}", flush=True)
    save_results("ar23_volume", res, complete=True)


def negative():
    if done("ar23_negative"):
        return
    r, product = load()
    schema, tprof = schema_for(r, product)
    from sdm_client.relational_task import RelationalTask

    pool_c = r[(r.ts >= "2021-01-01") & (r.ts < "2022-01-01")]
    pool_q = r[r.ts >= "2022-01-01"]
    ctx = pool_c.sample(n=N_CTX, random_state=SEED)
    test = pool_q.sample(n=N_Q, random_state=SEED).reset_index(drop=True)
    c = pd.DataFrame({"ENTITY": ctx.review_id, "ANCHOR_TIMESTAMP": ctx.ts, "TARGET": ctx.negative.astype(bool)})
    q = pd.DataFrame({"ENTITY": test.review_id, "ANCHOR_TIMESTAMP": test.ts})
    out, man = relational_examples(schema, RelationalTask(kind="binary_classification", entity_table="review_event"), c, q,
                                   rows_per_call=3000, num_neighbors=[1, 48])
    res = {"task": {"name": "review_negative", "kind": "classification", "entity": "review_event",
                    "definition": "rating <= 2 stars", "context_pool": "reviews written in 2021",
                    "query_pool": "reviews written 2022-01-01 to 2023-09", "query_pool_rows": len(pool_q)},
           "relational_tables": tprof, "models": {}, "manifests": {}}
    name = f"Kumo Relational (ctx={N_CTX})"
    res["models"][name] = clf_report(test.negative, prob_col(out))
    res["manifests"][name] = man | {"leakage_guard": "ratings become visible one day after the review, so the "
                                                     "entity's own rating is never in its context"}

    def feats(df):
        rows = df.rename(columns={"ts": "timestamp"})[["review_id", "parent_asin", "timestamp", "verified_purchase", "negative"]]
        rows["timestamp"] = rows.timestamp.dt.floor("D")
        f = product_feats(r, rows).merge(product, on="parent_asin", how="left")
        f["verified_purchase"] = f.verified_purchase.astype(int)
        return f

    train = pool_c.sample(n=min(100_000, len(pool_c)), random_state=SEED + 1)
    trf, tef = feats(train), feats(test)
    trf["store"] = trf.store.astype("category")
    tef["store"] = pd.Categorical(tef.store, categories=trf.store.cat.categories)
    cols = [c for c in trf.columns if c not in ("review_id", "parent_asin", "timestamp", "negative")]
    gbm = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63, verbose=-1, random_state=SEED)
    gbm.fit(trf[cols], trf.negative)
    res["models"]["LightGBM + product rating history"] = clf_report(tef.negative, gbm.predict_proba(tef[cols])[:, 1])
    prior = tef.neg_all.fillna(trf.negative.mean()).to_numpy()
    res["models"]["Product's past negative share"] = clf_report(tef.negative, prior)
    res["lightgbm_setup"] = {"train_rows": len(trf), "features": cols}
    for k, v in res["models"].items():
        print(f"{k:45s} auroc={v['auroc']:.3f} base={v['base_rate']:.3f}", flush=True)
    save_results("ar23_negative", res, complete=True)


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    for s in (["prep", "volume", "negative"] if step == "all" else [step]):
        globals()[s]()
