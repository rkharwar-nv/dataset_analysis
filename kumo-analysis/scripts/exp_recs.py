"""RelBench rel-hm: top-12 article recommendations via a customer-article pairs table.

The hosted Kumo Relational does not serve link prediction, so recommendations are scored as
one binary classification per (customer, candidate article) pair, the pattern the client
documents. For 200 customers active in the 30 days before 2020-09-14, candidates are their own
last-90-day articles (up to 50) plus the 100 most-sold articles of the prior week. Label: the
customer buys the article in 2020-09-14..20. Labelled context pairs come from other
customers at 2020-09-07. Metric: MAP@12 and recall@12 (H&M Kaggle metric) over the 200.

usage: python exp_recs.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from exp_relbench import db_path
from nim import done, frame_profile, prob_col, relational_examples, save_results

SEED = 0
Q_ANCHOR, C_ANCHOR = pd.Timestamp("2020-09-14"), pd.Timestamp("2020-09-07")
N_Q_CUST, N_C_CUST, N_CTX, POS_SHARE = 200, 600, 1000, 0.25
K = 12


def load():
    tx = pq.read_table(db_path("rel-hm", "transactions"), columns=["customer_id", "article_id", "t_dat", "price", "sales_channel_id"]).to_pandas()
    tx = tx[tx.t_dat >= Q_ANCHOR - pd.Timedelta(days=180)].reset_index(drop=True)
    art = pq.read_table(db_path("rel-hm", "article")).to_pandas()
    art = art.drop(columns=[c for c in ("prod_name", "detail_desc") if c in art])
    cust = pq.read_table(db_path("rel-hm", "customer")).to_pandas().drop(columns=["postal_code"], errors="ignore")
    return tx, art, cust


def candidates(tx, anchor, customers):
    hist = tx[tx.t_dat < anchor]
    pop = hist[hist.t_dat >= anchor - pd.Timedelta(days=7)].article_id.value_counts()
    top = pop.index[:100].to_numpy()
    own = hist[(hist.t_dat >= anchor - pd.Timedelta(days=90)) & hist.customer_id.isin(customers)]
    own = own.sort_values("t_dat", ascending=False).drop_duplicates(["customer_id", "article_id"])
    own = own.groupby("customer_id").head(50)[["customer_id", "article_id"]]
    popc = pd.DataFrame({"customer_id": np.repeat(customers, len(top)), "article_id": np.tile(top, len(customers))})
    pairs = pd.concat([own, popc]).drop_duplicates().reset_index(drop=True)
    cnt = hist.groupby(["customer_id", "article_id"]).agg(pair_n=("t_dat", "size"), pair_last=("t_dat", "max")).reset_index()
    pairs = pairs.merge(cnt, on=["customer_id", "article_id"], how="left")
    pairs["pair_n"] = pairs.pair_n.fillna(0)
    pairs["pair_days_since"] = (anchor - pairs.pair_last).dt.days.fillna(999)
    rank = pd.Series(np.arange(1, len(pop) + 1), index=pop.index)
    pairs["pop_rank_7d"] = rank.reindex(pairs.article_id).fillna(len(pop) + 1).to_numpy()
    pairs["pop_n_7d"] = pop.reindex(pairs.article_id).fillna(0).to_numpy()
    fut = tx[(tx.t_dat >= anchor) & (tx.t_dat < anchor + pd.Timedelta(days=7))][["customer_id", "article_id"]].drop_duplicates()
    fut["y"] = 1
    pairs = pairs.drop(columns=["pair_last"]).merge(fut, on=["customer_id", "article_id"], how="left")
    pairs["y"] = pairs.y.fillna(0).astype(int)
    pairs["anchor"] = anchor
    return pairs, fut


def map_at_k(scored, fut, customers, col):
    aps, recs = [], []
    truth = fut.groupby("customer_id").article_id.apply(set)
    for cid in customers:
        rel = truth.get(cid, set())
        if not rel:
            continue
        top = scored[scored.customer_id == cid].nlargest(K, col).article_id.tolist()
        hits, s = 0, 0.0
        for i, a in enumerate(top, 1):
            if a in rel:
                hits += 1
                s += hits / i
        aps.append(s / min(len(rel), K))
        recs.append(hits / len(rel))
    return {"map@12": float(np.mean(aps)), "recall@12": float(np.mean(recs)), "customers_with_purchase": len(aps)}


def main():
    if done("relhm_recs"):
        return
    from sdm_client import Relationship, Schema
    from sdm_client.relational_task import RelationalTask
    import lightgbm as lgb

    tx, art, cust = load()
    rng = np.random.default_rng(SEED)
    act_q = tx[(tx.t_dat < Q_ANCHOR) & (tx.t_dat >= Q_ANCHOR - pd.Timedelta(days=30))].customer_id.unique()
    fut_q = tx[(tx.t_dat >= Q_ANCHOR) & (tx.t_dat < Q_ANCHOR + pd.Timedelta(days=7))].customer_id.unique()
    buyers = np.intersect1d(act_q, fut_q)
    q_cust = rng.choice(buyers, N_Q_CUST, replace=False)
    act_c = tx[(tx.t_dat < C_ANCHOR) & (tx.t_dat >= C_ANCHOR - pd.Timedelta(days=30))].customer_id.unique()
    fut_c = tx[(tx.t_dat >= C_ANCHOR) & (tx.t_dat < C_ANCHOR + pd.Timedelta(days=7))].customer_id.unique()
    c_cust = rng.choice(np.setdiff1d(np.intersect1d(act_c, fut_c), q_cust), N_C_CUST, replace=False)
    qp, fut = candidates(tx, Q_ANCHOR, q_cust)
    cp, _ = candidates(tx, C_ANCHOR, c_cust)
    pos = cp[cp.y == 1]
    npos = min(len(pos), int(N_CTX * POS_SHARE))
    ctx = pd.concat([pos.sample(n=npos, random_state=SEED),
                     cp[cp.y == 0].sample(n=N_CTX - npos, random_state=SEED)])
    pairs = pd.concat([ctx.assign(role="ctx"), qp.assign(role="query")], ignore_index=True)
    pairs["pair_id"] = np.arange(len(pairs))
    pair_cols = ["pair_id", "customer_id", "article_id", "anchor", "pair_n", "pair_days_since", "pop_rank_7d", "pop_n_7d"]
    tables = {"pair": pairs[pair_cols], "customer": cust, "article": art,
              "transactions": tx.rename_axis("tx_id").reset_index()}
    schema = Schema.from_data(
        tables, primary_keys={"pair": "pair_id", "customer": "customer_id", "article": "article_id", "transactions": "tx_id"},
        time_columns={"pair": "anchor", "customer": None, "article": None, "transactions": "t_dat"},
        relationships=[Relationship("pair", "customer_id", "customer", "customer_id"),
                       Relationship("pair", "article_id", "article", "article_id"),
                       Relationship("transactions", "customer_id", "customer", "customer_id"),
                       Relationship("transactions", "article_id", "article", "article_id")])
    cpairs, qpairs = pairs[pairs.role == "ctx"], pairs[pairs.role == "query"].reset_index(drop=True)
    c = pd.DataFrame({"ENTITY": cpairs.pair_id, "ANCHOR_TIMESTAMP": cpairs.anchor, "TARGET": cpairs.y.astype(bool)})
    q = pd.DataFrame({"ENTITY": qpairs.pair_id, "ANCHOR_TIMESTAMP": qpairs.anchor})
    out, man = relational_examples(schema, RelationalTask(kind="binary_classification", entity_table="pair"), c, q,
                                   rows_per_call=4000, num_neighbors=[1, 12])
    qpairs["kumo"] = prob_col(out)

    feats = ["pair_n", "pair_days_since", "pop_rank_7d", "pop_n_7d"]
    gbm = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, verbose=-1, random_state=SEED)
    gbm.fit(cp[feats], cp.y)
    qpairs["lgbm"] = gbm.predict_proba(qpairs[feats])[:, 1]
    qpairs["popularity"] = -qpairs.pop_rank_7d
    qpairs["repurchase_then_pop"] = (qpairs.pair_n > 0) * 1e6 - qpairs.pair_days_since * 1e3 - qpairs.pop_rank_7d
    res = {"task": {"name": "top12_recommendations", "kind": "pairs table, binary classification per candidate",
                    "query_customers": N_Q_CUST, "candidate_pairs_scored": len(qpairs),
                    "candidates_per_customer_mean": float(qpairs.groupby("customer_id").size().mean()),
                    "candidate_recall_ceiling": float(qpairs.groupby("customer_id").y.max().mean()),
                    "context_pairs": len(cpairs), "context_positive_share": float(cpairs.y.mean()),
                    "context_customers": N_C_CUST, "pair_features": feats},
           "relational_tables": {k: frame_profile(k, v) for k, v in tables.items()},
           "models": {
               "Kumo Relational (pairs table)": map_at_k(qpairs, fut, q_cust, "kumo"),
               f"LightGBM on pair features ({len(cp):,} pairs)": map_at_k(qpairs, fut, q_cust, "lgbm"),
               "Popularity, last 7 days": map_at_k(qpairs, fut, q_cust, "popularity"),
               "Repurchase, then popularity": map_at_k(qpairs, fut, q_cust, "repurchase_then_pop")},
           "manifests": {"Kumo Relational (pairs table)": man}}
    for k, v in res["models"].items():
        print(f"{k:45s} {v}", flush=True)
    save_results("relhm_recs", res, complete=True)


if __name__ == "__main__":
    main()
