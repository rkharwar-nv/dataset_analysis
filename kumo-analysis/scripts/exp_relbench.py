"""RelBench entity tasks with hosted Kumo Relational vs. a LightGBM RFM baseline.

Kumo gets RelBench's own labels as in-context examples (most recent rows of train+val)
and scores a fixed random sample of the official test rows. LightGBM is trained on
time-correct RFM + entity-attribute features over recent train anchors and scored on
the same sample. Kumo and LightGBM run as separate processes to bound memory.

usage: python exp_relbench.py rel-hm user-churn --part kumo|baseline [--ctx-sizes 1000,5000]
"""

from __future__ import annotations

import argparse
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sdm_client import Relationship, Schema
from sdm_client._relbench import _catalog
from sdm_client.relational_task import RelationalTask

from nim import (RAW, RELBENCH_CACHE, WORK, clf_report, frame_profile, peak_rss_gb, prob_col, reg_report,
                 relational_examples, save_results)

TASKS = {
    # dataset/task: entity col, entity table, target, kind, fact table, fact fk, fact time, fact numeric cols
    "rel-hm/user-churn": ("customer_id", "customer", "churn", "binary_classification", "transactions", "customer_id", "t_dat", ["price"]),
    "rel-hm/item-sales": ("article_id", "article", "sales", "regression", "transactions", "article_id", "t_dat", ["price"]),
    "rel-amazon/user-churn": ("customer_id", "customer", "churn", "binary_classification", "review", "customer_id", "review_time", ["rating", "price"]),
    "rel-amazon/user-ltv": ("customer_id", "customer", "ltv", "regression", "review", "customer_id", "review_time", ["rating", "price"]),
    "rel-amazon/item-churn": ("product_id", "product", "churn", "binary_classification", "review", "product_id", "review_time", ["rating", "price"]),
    "rel-amazon/item-ltv": ("product_id", "product", "ltv", "regression", "review", "product_id", "review_time", ["rating", "price"]),
}
TASK_DEFS = {
    "rel-hm/user-churn": "Customer makes no transaction in the next 7 days (among recently active customers).",
    "rel-hm/item-sales": "Sum of an article's sales (price) over the next 7 days.",
    "rel-amazon/user-churn": "Customer writes no review (proxy for purchase) in the next 3 months.",
    "rel-amazon/user-ltv": "Total price of products a customer reviews in the next 3 months.",
    "rel-amazon/item-churn": "Product receives no review in the next 3 months.",
    "rel-amazon/item-ltv": "Total price-weighted reviews a product receives in the next 3 months.",
}

# Published RelBench v1 test results (Robinson et al., 2024, arXiv:2407.20060), on the full test set.
PUBLISHED = {
    "rel-hm/user-churn": {"LightGBM": 55.21, "RDL (GNN)": 69.88},
    "rel-hm/item-sales": {"Global median": 0.076, "LightGBM": 0.076, "RDL (GNN)": 0.056},
    "rel-amazon/user-churn": {"LightGBM": 52.22, "RDL (GNN)": 70.42},
    "rel-amazon/item-churn": {"LightGBM": 62.54, "RDL (GNN)": 82.81},
    "rel-amazon/user-ltv": {"Global median": 16.783, "LightGBM": 16.783, "RDL (GNN)": 14.313},
    "rel-amazon/item-ltv": {"Global median": 64.234, "LightGBM": 60.569, "RDL (GNN)": 50.053},
}


def task_split(ds, task, split):
    return pd.read_parquet(RAW / "relbench-v1" / ds / "tasks" / task / f"{split}.parquet")


def db_path(ds, table):
    return next(RELBENCH_CACHE.rglob(f"{ds}/db/{table}.parquet"))


def load_schema(ds: str, max_history_years: float | None = None):
    """Client registry keys/times/links, minus free text and list-valued columns."""
    registry, overrides = _catalog()
    entry = registry["datasets"][ds]
    frames, dropped, profile = {}, {}, []
    for table, spec in entry["tables"].items():
        path = db_path(ds, table)
        sch = pq.read_schema(path)
        excl = set(overrides.get(ds, {}).get(table, {}).get("exclude", []))
        nested = {f.name for f in sch if pa.types.is_nested(f.type)}
        cols = [c for c in sch.names if c not in excl | nested]
        df = pq.read_table(path, columns=cols).to_pandas()
        tc = spec["time_column"]
        full_rows = pq.ParquetFile(path).metadata.num_rows
        if max_history_years and tc:
            cutoff = df[tc].max() - pd.Timedelta(days=int(365 * max_history_years))
            df = df[df[tc] >= cutoff]
        frames[table] = df
        dropped[table] = sorted(excl | nested)
        profile.append(frame_profile(table, df, tc, path) | {"rows_in_source": int(full_rows),
                                                             "columns_in_source": len(sch.names)})
    schema = Schema.from_data(
        frames,
        primary_keys={t: s["primary_key"] for t, s in entry["tables"].items() if s["primary_key"]},
        time_columns={t: s["time_column"] for t, s in entry["tables"].items()},
        relationships=[],
    )
    for t, s in entry["tables"].items():
        if s["primary_key"] is None:
            schema[t].primary_key = None
    schema.relationships = [Relationship(t, c, tgt, entry["tables"][tgt]["primary_key"])
                            for t, s in entry["tables"].items() for c, tgt in s["foreign_keys"].items()]
    return schema, {"tables": profile, "columns_dropped": dropped,
                    "relationships": [f"{t}.{c} -> {tgt}" for t, s in entry["tables"].items()
                                      for c, tgt in s["foreign_keys"].items()]}


def load_fact(ds, fact, fk, tcol, nums):
    cols = [c for c in pq.read_schema(db_path(ds, fact)).names if c in {fk, tcol, *nums, "product_id"}]
    df = pq.read_table(db_path(ds, fact), columns=cols).to_pandas()
    if ds == "rel-amazon" and "price" in nums:
        prod = pq.read_table(db_path(ds, "product"), columns=["product_id", "price"]).to_pandas()
        df = df.merge(prod, on="product_id", how="left")
    return df[[c for c in df.columns if c in {fk, tcol, *nums}]].sort_values(tcol, ignore_index=True)


def rfm_features(fact, fk, tcol, nums, rows: pd.DataFrame, entity) -> pd.DataFrame:
    """Time-correct aggregates of `fact` for (entity, timestamp) rows, using events <= timestamp."""
    out = []
    for anchor, grp in rows.groupby("timestamp"):
        ents = grp[entity].unique()
        f = fact[(fact[tcol] <= anchor) & fact[fk].isin(ents)]
        feats = pd.DataFrame(index=pd.Index(ents, name=entity))
        for w in [7, 30, 90, 365]:
            fw = f[f[tcol] > anchor - pd.Timedelta(days=w)]
            g = fw.groupby(fk)
            feats[f"cnt_{w}d"] = g.size()
            for c in nums:
                feats[f"sum_{c}_{w}d"] = g[c].sum()
                feats[f"mean_{c}_{w}d"] = g[c].mean()
        g = f.groupby(fk)
        feats["cnt_all"] = g.size()
        feats["days_since_last"] = (anchor - g[tcol].max()).dt.days
        feats["days_since_first"] = (anchor - g[tcol].min()).dt.days
        for c in [col for col in feats if col.startswith("cnt_")]:
            feats[c] = feats[c].fillna(0)
        feats = feats.reset_index()
        feats["timestamp"] = anchor
        out.append(grp.merge(feats, on=[entity, "timestamp"], how="left"))
    return pd.concat(out, ignore_index=True)


def entity_attrs(ds, table, pkey):
    path = db_path(ds, table)
    sch = pq.read_schema(path)
    df = pq.read_table(path, columns=[f.name for f in sch if not pa.types.is_nested(f.type)]).to_pandas()
    keep = [pkey]
    for c in df.columns:
        if c == pkey:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            keep.append(c)
        elif df[c].nunique() < 500:
            df[c] = df[c].astype("category")
            keep.append(c)
    return df[keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("task")
    ap.add_argument("--part", choices=["kumo", "baseline"], required=True)
    ap.add_argument("--n-test", type=int, default=10_000)
    ap.add_argument("--ctx-sizes", default="5000")
    ap.add_argument("--max-history-years", type=float, default=None)
    a = ap.parse_args()
    key = f"{a.dataset}/{a.task}"
    name = f"relbench_{a.dataset}_{a.task}"
    entity, etable, target, kind, fact, fk, tcol, nums = TASKS[key]
    print(f"== {key} [{a.part}]", flush=True)

    existing = json.loads((WORK.parent.parent / "results" / f"{name}.json").read_text()) \
        if (WORK.parent.parent / "results" / f"{name}.json").exists() else {}
    models = existing.get("models", {})

    train, val, test = (task_split(a.dataset, a.task, s) for s in ["train", "val", "test"])
    test_s = test.sample(n=min(a.n_test, len(test)), random_state=0).reset_index(drop=True)
    pool = pd.concat([train, val], ignore_index=True)
    y = test_s[target].to_numpy()
    report = clf_report if kind == "binary_classification" else reg_report
    base = {"task": key, "task_definition": TASK_DEFS[key], "kind": kind,
            "metric": "AUROC" if kind == "binary_classification" else "MAE",
            "split": {"train_rows": len(train), "val_rows": len(val), "test_rows": len(test),
                      "train_span": [str(train.timestamp.min().date()), str(train.timestamp.max().date())],
                      "test_anchor": str(test.timestamp.max().date()), "test_sample_rows": len(test_s),
                      "test_sample_seed": 0},
            "published_full_test": PUBLISHED.get(key, {})}

    if a.part == "kumo":
        t0 = time.time()
        schema, profile = load_schema(a.dataset, a.max_history_years)
        print(f"schema loaded in {time.time() - t0:.0f}s, rss {peak_rss_gb()} GB", flush=True)
        base["dataset_profile"] = profile | {"max_history_years": a.max_history_years}
        save_results(name, base)
        qry = pd.DataFrame({"ENTITY": test_s[entity], "ANCHOR_TIMESTAMP": test_s["timestamp"]})
        manifests = existing.get("manifests", {})
        for n_ctx in [int(s) for s in a.ctx_sizes.split(",") if s]:
            label = f"Kumo Relational (ctx={n_ctx})"
            if label in models:
                print(f"[skip] {label}", flush=True)
                continue
            ctx = (pool.sort_values("timestamp", ascending=False).head(n_ctx)
                   .rename(columns={entity: "ENTITY", "timestamp": "ANCHOR_TIMESTAMP", target: "TARGET"}))
            if kind == "binary_classification":
                ctx["TARGET"] = ctx["TARGET"].astype(bool)
            out, man = relational_examples(schema, RelationalTask(kind=kind, entity_table=etable), ctx, qry,
                                           rows_per_call=max(1000, 9000 - n_ctx))
            p = prob_col(out) if kind == "binary_classification" else out["prediction"].to_numpy()
            man["labeled_examples_span"] = [str(ctx.ANCHOR_TIMESTAMP.min().date()), str(ctx.ANCHOR_TIMESTAMP.max().date())]
            man["labeled_examples_target"] = (
                {"positive_rate": float(ctx.TARGET.mean())} if kind == "binary_classification"
                else {"mean": float(ctx.TARGET.mean()), "median": float(ctx.TARGET.median())})
            models[label] = report(y, p)
            manifests[label] = man
            print(f"{label}: {models[label]} | calls={man['n_calls']} MB/call={man['bytes_per_call_max'] / 1e6:.1f}",
                  flush=True)
            pd.DataFrame({"y": y, "p": p}).to_parquet(WORK / f"pred_{a.dataset}_{a.task}_kumo_{n_ctx}.parquet")
            save_results(name, {"models": models, "manifests": manifests})
        save_results(name, {"kumo_done": True, "kumo_peak_rss_gb": peak_rss_gb()})
    else:
        if kind == "regression":
            models["Global median (train)"] = report(y, np.full(len(y), train[target].median()))
            models["Global mean (train)"] = report(y, np.full(len(y), train[target].mean()))
        t0 = time.time()
        factdf = load_fact(a.dataset, fact, fk, tcol, nums)
        anchors = sorted(pool["timestamp"].unique())[-8:]
        tr = pool[pool.timestamp.isin(anchors)]
        tr = tr.sample(n=min(300_000, len(tr)), random_state=0)
        Xtr = rfm_features(factdf, fk, tcol, nums, tr, entity)
        Xte = rfm_features(factdf, fk, tcol, nums, test_s, entity)
        del factdf
        attrs = entity_attrs(a.dataset, etable, entity)
        Xtr, Xte = Xtr.merge(attrs, on=entity, how="left"), Xte.merge(attrs, on=entity, how="left")
        feats = [c for c in Xtr.columns if c not in {entity, "timestamp", target}]
        params = dict(n_estimators=500, learning_rate=0.05, num_leaves=63, subsample=0.8, subsample_freq=1,
                      colsample_bytree=0.8, verbose=-1)
        if kind == "binary_classification":
            gbm = lgb.LGBMClassifier(**params).fit(Xtr[feats], Xtr[target])
            p = gbm.predict_proba(Xte[feats])[:, 1]
        else:
            gbm = lgb.LGBMRegressor(objective="l1", **params).fit(Xtr[feats], Xtr[target])
            p = gbm.predict(Xte[feats])
        models["LightGBM + RFM features"] = report(Xte[target].to_numpy(), p)
        base["lightgbm_setup"] = {"train_rows": len(Xtr), "train_anchors": [str(pd.Timestamp(x).date()) for x in anchors],
                                  "n_features": len(feats), "features": feats, "wall_s": round(time.time() - t0, 1),
                                  "top_features": pd.Series(gbm.feature_importances_, feats)
                                  .sort_values(ascending=False).head(10).to_dict()}
        print(f"LightGBM: {models['LightGBM + RFM features']}", flush=True)
        save_results(name, base | {"models": models, "baseline_done": True})

    final = json.loads((WORK.parent.parent / "results" / f"{name}.json").read_text())
    if final.get("kumo_done") and final.get("baseline_done"):
        save_results(name, {}, complete=True)


if __name__ == "__main__":
    main()
