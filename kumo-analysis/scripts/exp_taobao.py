"""Taobao-MM: click propensity on held-out impressions, using training-period behaviour as history.

The released split is temporal (train precedes test) but rows carry no timestamps, and the
user-feature files with 1,000-item behaviour sequences were not downloaded (64 GB). So the
graph is: impression (entity, test period) -> user / item -> history (train-period
impressions with click labels) -> item (category, city, province).
Labelled context = test impressions of one user group; queries = test impressions of a
disjoint user group, so no query label is ever in the graph.

usage: python exp_taobao.py [prep|click|all]
"""

from __future__ import annotations

import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from nim import RAW, WORK, clf_report, done, frame_profile, prob_col, relational_examples, save_results

SRC = RAW / "Taobao-MM/raw"
W = WORK / "taobao"
W.mkdir(parents=True, exist_ok=True)
SEED = 0
N_USERS_CTX, N_USERS_Q = 30_000, 10_000
N_CTX, N_Q = 3000, 10_000
ITEM_HIST_CAP = 100


def read_samples(path, keep):
    """Stream a samples file, keeping rows where keep(table) is true; label -> click int."""
    pf, out = pq.ParquetFile(path), []
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i)
        t = t.filter(keep(t))
        if t.num_rows:
            click = pc.list_element(t["label_0"], 1)
            out.append(pa.table({"user": t["129_1"], "item": t["205"], "click": pc.cast(click, pa.int8())}))
    return pa.concat_tables(out).to_pandas()


def prep():
    if done("taobao_dataset"):
        return
    rng = np.random.default_rng(SEED)
    test_users = pq.read_table(SRC / "test_samples.parquet", columns=["129_1"])["129_1"]
    uniq = pc.unique(test_users).to_numpy()
    users = rng.choice(uniq, N_USERS_CTX + N_USERS_Q, replace=False)
    uset = pa.array(users)
    imp = read_samples(SRC / "test_samples.parquet", lambda t: pc.is_in(t["129_1"], value_set=uset))
    iset = pa.array(imp.item.unique())
    hist = read_samples(SRC / "train_samples.parquet",
                        lambda t: pc.or_(pc.is_in(t["129_1"], value_set=uset), pc.is_in(t["205"], value_set=iset)))
    own = hist.user.isin(users)
    other = hist[~own].sample(frac=1.0, random_state=SEED)
    other = other[other.groupby("item").cumcount() < ITEM_HIST_CAP]
    hist = pd.concat([hist[own], other], ignore_index=True)
    items = pd.read_parquet(SRC / "item_features.parquet").rename(columns={"205": "item", "206": "category", "213": "city", "214": "province"})
    items = items[items.item.isin(set(imp.item) | set(hist.item))]
    groups = pd.Series(np.where(np.isin(users, users[:N_USERS_CTX]), "ctx", "query"), index=users)
    imp["group"] = groups.reindex(imp.user).to_numpy()
    imp.to_parquet(W / "impressions.parquet")
    hist.to_parquet(W / "history.parquet")
    items.to_parquet(W / "items.parquet")
    save_results("taobao_dataset", {"dataset_profile": {
        "source": "Taobao-MM (Alibaba, arXiv 2512.07216): 8.79M users, 35.4M items, 99M labelled impressions",
        "train_samples_rows": pq.ParquetFile(SRC / "train_samples.parquet").metadata.num_rows,
        "test_samples_rows": pq.ParquetFile(SRC / "test_samples.parquet").metadata.num_rows,
        "test_users": int(len(uniq)), "users_sampled": int(len(users)),
        "impressions_sampled": frame_profile("impressions (test period, sampled users)", imp),
        "history_rows": frame_profile("history (train period)", hist),
        "history_note": f"all train impressions of sampled users + up to {ITEM_HIST_CAP} other-user train impressions per item",
        "items": frame_profile("items", items),
        "not_used": "user demographics + 1,000-item behaviour sequences, SCL multimodal embeddings (not downloaded)"}},
        complete=True)


def gbm_frame(imp, hist, items):
    u = hist.groupby("user").click.agg(u_n="size", u_ctr="mean")
    i = hist.groupby("item").click.agg(i_n="size", i_ctr="mean")
    hc = hist.merge(items[["item", "category"]], on="item", how="left")
    c = hc.groupby("category").click.agg(c_n="size", c_ctr="mean")
    uc = hc.groupby(["user", "category"]).click.agg(uc_n="size", uc_ctr="mean")
    X = imp.merge(items, on="item", how="left")
    X = X.join(u, on="user").join(i, on="item").join(c, on="category").join(uc, on=["user", "category"])
    for col in ("category", "city", "province"):
        X[col] = X[col].astype("category")
    return X


def click():
    if done("taobao_click"):
        return
    from sdm_client import Relationship, Schema
    from sdm_client.relational_task import RelationalTask

    imp = pd.read_parquet(W / "impressions.parquet").reset_index(drop=True)
    imp["imp_id"] = np.arange(len(imp))
    hist = pd.read_parquet(W / "history.parquet").reset_index(drop=True)
    hist["hist_id"] = np.arange(len(hist))
    items = pd.read_parquet(W / "items.parquet")
    users = pd.DataFrame({"user": pd.unique(pd.concat([imp.user, hist.user]))})
    tables = {"impression": imp[["imp_id", "user", "item"]], "user": users, "item": items,
              "history": hist[["hist_id", "user", "item", "click"]]}
    schema = Schema.from_data(
        tables, primary_keys={"impression": "imp_id", "user": "user", "item": "item", "history": "hist_id"},
        time_columns={k: None for k in tables},
        relationships=[Relationship("impression", "user", "user", "user"), Relationship("impression", "item", "item", "item"),
                       Relationship("history", "user", "user", "user"), Relationship("history", "item", "item", "item")])
    for col in ("category", "city", "province"):
        schema.tables["item"].columns[col].stype = "categorical"
    ctx = imp[imp.group == "ctx"].sample(n=N_CTX, random_state=SEED)
    test = imp[imp.group == "query"].sample(n=N_Q, random_state=SEED).reset_index(drop=True)
    c = pd.DataFrame({"ENTITY": ctx.imp_id, "TARGET": ctx.click.astype(bool)})
    q = pd.DataFrame({"ENTITY": test.imp_id})
    out, man = relational_examples(schema, RelationalTask(kind="binary_classification", entity_table="impression"), c, q,
                                   rows_per_call=3000, num_neighbors=[1, 32])
    res = {"task": {"name": "click_propensity", "kind": "binary_classification", "entity": "impression",
                    "definition": "user clicks the shown item (test-period impression)",
                    "context": f"{N_CTX} impressions of {N_USERS_CTX:,} context users",
                    "query": f"{N_Q} impressions of {N_USERS_Q:,} disjoint query users",
                    "ctx_click_rate": float(ctx.click.mean())},
           "relational_tables": {k: frame_profile(k, v) for k, v in tables.items()}, "models": {}, "manifests": {}}
    kname = f"Kumo Relational (ctx={N_CTX})"
    res["models"][kname] = clf_report(test.click, prob_col(out))
    res["manifests"][kname] = man

    Xtr = gbm_frame(imp[imp.group == "ctx"], hist, items)
    Xte = gbm_frame(test, hist, items)
    Xte[["category", "city", "province"]] = Xte[["category", "city", "province"]].apply(
        lambda s: pd.Categorical(s.astype(object), categories=Xtr[s.name].cat.categories))
    feats = ["category", "city", "province", "u_n", "u_ctr", "i_n", "i_ctr", "c_n", "c_ctr", "uc_n", "uc_ctr"]
    gbm = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63, verbose=-1, random_state=SEED)
    gbm.fit(Xtr[feats], Xtr.click)
    res["models"]["LightGBM + CTR features"] = clf_report(Xte.click, gbm.predict_proba(Xte[feats])[:, 1])
    small = Xtr.sample(n=N_CTX, random_state=SEED)
    gs = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, verbose=-1, random_state=SEED)
    gs.fit(small[feats], small.click)
    res["models"][f"LightGBM + CTR features, {N_CTX} rows"] = clf_report(Xte.click, gs.predict_proba(Xte[feats])[:, 1])
    res["models"]["User's past CTR"] = clf_report(Xte.click, Xte.u_ctr.fillna(Xtr.click.mean()).to_numpy())
    res["lightgbm_setup"] = {"train_rows": len(Xtr), "features": feats}
    for k, v in res["models"].items():
        print(f"{k:45s} auroc={v['auroc']:.3f} base={v['base_rate']:.3f}", flush=True)
    save_results("taobao_click", res, complete=True)


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    for s in (["prep", "click"] if step == "all" else [step]):
        globals()[s]()
