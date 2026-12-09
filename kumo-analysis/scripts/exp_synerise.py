"""Synerise RecSys Challenge 2025 (anonymised e-commerce event logs): churn and category propensity.

50k clients sampled from the challenge's 1M relevant clients. Tables: client, product
(category, price bucket), buy, add_to_cart, remove_from_cart (page visits and search
queries are left out: 156M rows of URL ids / hashed query embeddings).

A. churn_14d (entity client, among clients with a purchase in the 90 days before the anchor):
   no purchase in the next 14 days.
B. category_propensity_14d (entity client, clients with any event in the prior 90 days):
   buys in any of the challenge's 100 propensity categories in the next 14 days.
Labelled context comes from anchor 2022-10-27 (labels from the input logs); queries are
scored at 2022-11-10 against the official target window 2022-11-10..23.

usage: python exp_synerise.py [prep|churn|propensity|all]
"""

from __future__ import annotations

import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from exp_relbench import rfm_features
from nim import (RAW, WORK, clf_report, done, frame_profile, prob_col, relational_examples, save_results)

SRC = RAW / "synerise"
W = WORK / "synerise"
W.mkdir(parents=True, exist_ok=True)
SEED = 0
N_CLIENTS, N_CTX, N_Q = 50_000, 3000, 10_000
CTX_ANCHOR, Q_ANCHOR = pd.Timestamp("2022-10-27"), pd.Timestamp("2022-11-10")
GBM_ANCHORS = [pd.Timestamp("2022-10-13"), CTX_ANCHOR]
EVENTS = ["product_buy", "add_to_cart", "remove_from_cart"]


def prep():
    if done("synerise_dataset"):
        return
    rng = np.random.default_rng(SEED)
    rel = np.load(SRC / "input/relevant_clients.npy")
    clients = np.sort(rng.choice(rel, N_CLIENTS, replace=False))
    prof = {}
    for ev in EVENTS + ["page_visit", "search_query"]:
        f = SRC / f"input/{ev}.parquet"
        prof[ev] = {"rows": pq.ParquetFile(f).metadata.num_rows, "disk_mb": round(f.stat().st_size / 1e6, 1)}
    keep = set()
    for ev in EVENTS:
        t = pq.read_table(SRC / f"input/{ev}.parquet")
        t = t.filter(pc.is_in(t["client_id"], value_set=pa_array(clients))).to_pandas()
        t.to_parquet(W / f"{ev}.parquet")
        keep |= set(t.sku.unique())
        prof[ev]["rows_sampled_clients"] = len(t)
    tgt = pq.read_table(SRC / "target/train_target.parquet", columns=["client_id", "timestamp", "sku", "category"]).to_pandas()
    tgt[tgt.client_id.isin(clients)].to_parquet(W / "target_buys.parquet")
    prod = pd.read_parquet(SRC / "product_properties.parquet", columns=["sku", "category", "price"])
    prod[prod.sku.isin(keep)].to_parquet(W / "product.parquet")
    pd.DataFrame({"client_id": clients}).to_parquet(W / "client.parquet")
    save_results("synerise_dataset", {"dataset_profile": {
        "source": "Synerise RecSys Challenge 2025 (anonymised online retailer), events 2022-06-23..2022-11-09, "
                  "official target window 2022-11-10..23",
        "clients_total_relevant": int(len(rel)), "clients_sampled": N_CLIENTS, "events": prof,
        "products_total": int(len(prod)), "products_touched_by_sample": int(len(keep)),
        "target_rows_total": int(pq.ParquetFile(SRC / "target/train_target.parquet").metadata.num_rows),
        "price_note": "price is an anonymised bucket 0-99", "left_out": "page_visit, search_query"}}, complete=True)


def pa_array(x):
    import pyarrow as pa
    return pa.array(x)


def load():
    ev = {e: pd.read_parquet(W / f"{e}.parquet") for e in EVENTS}
    return ev, pd.read_parquet(W / "product.parquet"), pd.read_parquet(W / "client.parquet"), pd.read_parquet(W / "target_buys.parquet")


def schema_for(ev, prod, client):
    from sdm_client import Relationship, Schema

    tables = {"client": client, "product": prod}
    for e, df in ev.items():
        tables[e] = df.reset_index(drop=True).rename_axis(f"{e}_id").reset_index()
    schema = Schema.from_data(
        tables, primary_keys={"client": "client_id", "product": "sku", **{e: f"{e}_id" for e in ev}},
        time_columns={"client": None, "product": None, **{e: "timestamp" for e in ev}},
        relationships=[r for e in ev for r in (Relationship(e, "client_id", "client", "client_id"),
                                               Relationship(e, "sku", "product", "sku"))])
    for col in ("category", "price"):
        schema.tables["product"].columns[col].stype = "categorical"
    return schema, {k: frame_profile(k, v) for k, v in tables.items()}


def future_buys(ev, tgt, anchor):
    if anchor == Q_ANCHOR:
        return tgt
    b = ev["product_buy"]
    return b[(b.timestamp >= anchor) & (b.timestamp < anchor + pd.Timedelta(days=14))].merge(
        pd.read_parquet(W / "product.parquet")[["sku", "category"]], on="sku", how="left")


def rows_for(task, ev, tgt, anchor):
    hist = {e: d[(d.timestamp < anchor) & (d.timestamp >= anchor - pd.Timedelta(days=90))] for e, d in ev.items()}
    fut = future_buys(ev, tgt, anchor)
    if task == "churn":
        ids = hist["product_buy"].client_id.unique()
        y = ~pd.Index(ids).isin(fut.client_id.unique())
    else:
        ids = pd.concat([h.client_id for h in hist.values()]).unique()
        cats = np.load(SRC / "target/propensity_category.npy")
        y = pd.Index(ids).isin(fut[fut.category.isin(cats)].client_id.unique())
    return pd.DataFrame({"client_id": ids, "timestamp": anchor, "y": y.astype(int)})


def gbm_features(ev, prod, rows):
    buys = ev["product_buy"].merge(prod[["sku", "price"]], on="sku", how="left")
    X = rfm_features(buys, "client_id", "timestamp", ["price"], rows, "client_id")
    for e in ("add_to_cart", "remove_from_cart"):
        f = rfm_features(ev[e], "client_id", "timestamp", [], rows[["client_id", "timestamp"]], "client_id")
        f = f.rename(columns={c: f"{e}_{c}" for c in f if c not in ("client_id", "timestamp")})
        X = X.merge(f, on=["client_id", "timestamp"], how="left")
    return X


def run(task):
    name = f"synerise_{task}"
    if done(name):
        return
    ev, prod, client, tgt = load()
    schema, tprof = schema_for(ev, prod, client)
    from sdm_client.relational_task import RelationalTask

    ctx_pool = rows_for(task, ev, tgt, CTX_ANCHOR)
    test_pool = rows_for(task, ev, tgt, Q_ANCHOR)
    test = test_pool.sample(n=min(N_Q, len(test_pool)), random_state=SEED).reset_index(drop=True)
    ctx = ctx_pool.sample(n=N_CTX, random_state=SEED)
    c = pd.DataFrame({"ENTITY": ctx.client_id, "ANCHOR_TIMESTAMP": ctx.timestamp, "TARGET": ctx.y.astype(bool)})
    q = pd.DataFrame({"ENTITY": test.client_id, "ANCHOR_TIMESTAMP": test.timestamp})
    out, man = relational_examples(schema, RelationalTask(kind="binary_classification", entity_table="client"), c, q,
                                   rows_per_call=3000, num_neighbors=[32, 1])
    defs = {"churn": "no purchase in the 14 days after the anchor, among clients who bought in the prior 90 days",
            "propensity": "purchase in any of the 100 challenge propensity categories in the next 14 days, "
                          "among clients with any event in the prior 90 days"}
    res = {"task": {"name": f"{task}_14d", "kind": "binary_classification", "entity": "client", "definition": defs[task],
                    "context_anchor": str(CTX_ANCHOR.date()), "query_anchor": str(Q_ANCHOR.date()),
                    "query_labels": "official challenge target window 2022-11-10..23",
                    "eligible_ctx": len(ctx_pool), "eligible_test": len(test_pool), "test_rows_sampled": len(test),
                    "ctx_positive_rate": float(ctx.y.mean())},
           "relational_tables": tprof, "models": {}, "manifests": {}}
    kname = f"Kumo Relational (ctx={N_CTX})"
    res["models"][kname] = clf_report(test.y, prob_col(out))
    res["manifests"][kname] = man

    train = pd.concat([rows_for(task, ev, tgt, a) for a in GBM_ANCHORS], ignore_index=True)
    Xtr, Xte = gbm_features(ev, prod, train), gbm_features(ev, prod, test)
    feats = [c for c in Xtr if c not in ("client_id", "timestamp", "y")]
    gbm = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63, verbose=-1, random_state=SEED)
    gbm.fit(Xtr[feats], Xtr.y)
    res["models"]["LightGBM + RFM features"] = clf_report(Xte.y, gbm.predict_proba(Xte[feats])[:, 1])
    small = Xtr.sample(n=N_CTX, random_state=SEED)
    gbm_s = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, verbose=-1, random_state=SEED)
    gbm_s.fit(small[feats], small.y)
    res["models"][f"LightGBM + RFM, {N_CTX} rows"] = clf_report(Xte.y, gbm_s.predict_proba(Xte[feats])[:, 1])
    rec = Xte.days_since_last.fillna(999).to_numpy()
    res["models"]["Recency only (days since last buy)"] = clf_report(Xte.y, rec if task == "churn" else -rec)
    res["lightgbm_setup"] = {"train_rows": len(Xtr), "train_anchors": [str(a.date()) for a in GBM_ANCHORS], "features": feats}
    for k, v in res["models"].items():
        print(f"{k:45s} auroc={v['auroc']:.3f} base={v['base_rate']:.3f}", flush=True)
    save_results(name, res, complete=True)


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    for s in (["prep", "churn", "propensity"] if step == "all" else [step]):
        prep() if s == "prep" else run(s)
