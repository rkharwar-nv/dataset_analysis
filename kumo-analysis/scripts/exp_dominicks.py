"""Dominick's refrigerated orange juice (Kilts Center): demand, price elasticity, promo-aware forecasting.

A. Next-week units per store-UPC at the posted price/promo (weeks 348-399 held out):
   Kumo Tabular (engineered lags) | Kumo Relational (raw store/product/offer/sales tables) |
   LightGBM | log-log ridge with store-UPC fixed effects.
B. Own-price elasticity: re-score held-out rows at 0.9x and 1.1x price.
C. 12-week-ahead forecast from origin week 347 with planned price/promo known (Kumo Tabular,
   LightGBM, naive). Kumo Forecast (history only) is scored on the same rows by
   exp_dominicks_forecast.py.

usage: python exp_dominicks.py [prep|demand|relational|elasticity|horizon|all]
"""

from __future__ import annotations

import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder

from nim import RAW, WORK, done, frame_profile, relational_examples, save_results, tabular

SRC = RAW / "dominicks"
W = WORK / "dominicks"
W.mkdir(parents=True, exist_ok=True)
WEEK1 = pd.Timestamp("1989-09-14")
TRAIN_FROM, TEST_FROM, LAST = 248, 348, 399
NON_OJ = {"FRUIT PUNCH", "SUNNY DELIGHT"}
DEMO = ["income", "educ", "ethnic", "hsizeavg", "age60", "density"]
SEED = 0


def wape(y, p):
    return float(np.abs(y - p).sum() / max(np.abs(y).sum(), 1e-9))


def bias(y, p):
    return float((p - y).sum() / max(np.abs(y).sum(), 1e-9))


def metrics(y, p, promo):
    y, p, promo = np.asarray(y, float), np.clip(np.asarray(p, float), 0, None), np.asarray(promo, bool)
    return {"wape": wape(y, p), "bias": bias(y, p), "wape_promo_weeks": wape(y[promo], p[promo]),
            "wape_regular_weeks": wape(y[~promo], p[~promo]), "n": int(len(y)), "n_promo": int(promo.sum())}


def brand_of(desc):
    for b, k in [("Tropicana", "TROP"), ("Minute Maid", "MIN MAID"), ("Dominick's (HH)", "HH "),
                 ("Tree Fresh", "TREE FRESH"), ("Florida Natural", "FL")]:
        if desc.startswith(k):
            return b
    return "Other"


# ---------------------------------------------------------------- prep


def prep():
    raw = pd.read_csv(SRC / "wrfj.csv", usecols=["STORE", "UPC", "WEEK", "MOVE", "QTY", "PRICE", "SALE", "OK"])
    upc = pd.read_fwf(SRC / "upcrfj.txt", header=None, encoding="latin1", names=["UPC", "desc"])
    upc["desc"] = upc.desc.str.replace(r"^[^A-Z0-9]+", "", regex=True)
    demo = pd.read_stata(SRC / "demo.dta").dropna(subset=["store"])
    m = raw[(raw.OK == 1) & (raw.PRICE > 0)].copy()
    top = m.groupby("UPC").MOVE.sum().sort_values(ascending=False).head(15).index
    upc = upc[upc.UPC.isin(top) & ~upc.desc.str.contains("|".join(NON_OJ))].copy()
    upc["brand"] = upc.desc.map(brand_of)
    upc["size_oz"] = upc.desc.str.extract(r"(\d+)\s*OZ")[0].astype(float)
    m = m[m.UPC.isin(upc.UPC) & m.STORE.isin(demo.store)].copy()
    m["price"] = m.PRICE / m.QTY
    m["promo"] = m.SALE.notna().astype(int)
    m["promo_type"] = m.SALE.fillna("none")
    m = m.merge(upc[["UPC", "brand", "size_oz", "desc"]], on="UPC")
    m["price_per_oz"] = m.price / m.size_oz
    m["series"] = m.STORE.astype(str) + "_" + m.UPC.astype(str)
    m["week_date"] = WEEK1 + pd.to_timedelta((m.WEEK - 1) * 7, unit="D")
    m["woy"] = m.week_date.dt.isocalendar().week.astype(int)
    # competitive context: cheapest other OJ per oz in the same store-week
    g = m.groupby(["STORE", "WEEK"]).price_per_oz
    m["cat_min_ppo"] = g.transform("min")
    m["cat_n_promo"] = m.groupby(["STORE", "WEEK"]).promo.transform("sum")
    ref = m[(m.WEEK < TEST_FROM) & (m.promo == 0)].groupby("series").price.median().rename("ref_price")
    m = m.merge(ref, on="series", how="left")
    m["ref_price"] = m.ref_price.fillna(m.groupby("UPC").price.transform("median"))
    m["rel_price"] = m.price / m.ref_price
    # lags on the full weekly grid
    s = m.set_index(["series", "WEEK"]).MOVE.unstack()
    s = s.reindex(columns=range(1, LAST + 1))
    feats = {}
    for k in (1, 2, 4):
        feats[f"lag{k}"] = s.shift(k, axis=1)
    feats["mean8"] = s.shift(1, axis=1).T.rolling(8, min_periods=2).mean().T
    feats["mean26"] = s.shift(1, axis=1).T.rolling(26, min_periods=4).mean().T
    pr = m.set_index(["series", "WEEK"]).price.unstack().reindex(columns=range(1, LAST + 1))
    feats["price_lag1"] = pr.shift(1, axis=1)
    for k, df in feats.items():
        m = m.merge(df.stack().rename(k).reset_index(), on=["series", "WEEK"], how="left")
    m = m.merge(demo[["store", *DEMO]].rename(columns={"store": "STORE"}), on="STORE", how="left")
    m.to_parquet(W / "panel.parquet")
    upc.to_parquet(W / "upc.parquet")
    demo[["store", *DEMO, "zone"]].to_parquet(W / "stores.parquet")
    profile = {"tables": [frame_profile("movement (store x UPC x week), full category file", raw, None, SRC / "wrfj.csv")
                          | {"stores": int(raw.STORE.nunique()), "upcs": int(raw.UPC.nunique()), "weeks": [1, int(raw.WEEK.max())]},
                          {"table": "upc (product master)", "rows": int(pd.read_fwf(SRC / "upcrfj.txt", header=None, encoding="latin1").shape[0])},
                          {"table": "store demographics (demo.dta)", "rows": int(len(demo)), "columns": int(demo.shape[1])}],
               "subset": {"rows": int(len(m)), "stores": int(m.STORE.nunique()), "upcs": int(m.UPC.nunique()),
                          "series": int(m.series.nunique()),
                          "selection": "12 orange-juice UPCs among the 15 best sellers (fruit punch / Sunny Delight dropped), "
                                       "rows with OK=1 and price>0, stores with demographics",
                          "train_weeks": [TRAIN_FROM, TEST_FROM - 1], "test_weeks": [TEST_FROM, LAST],
                          "brands": upc.brand.value_counts().to_dict(),
                          "time_span": [str(m.week_date.min().date()), str(m.week_date.max().date())],
                          "promo_share": float(m.promo.mean())}}
    save_results("dominicks_dataset", {"dataset_profile": profile}, complete=True)
    print("prep", m.shape)


FEATS = ["STORE", "UPC", "brand", "size_oz", "woy", "price", "price_per_oz", "rel_price", "promo", "promo_type",
         "cat_min_ppo", "cat_n_promo", "lag1", "lag2", "lag4", "mean8", "mean26", "price_lag1", *DEMO]
CATS = ["STORE", "UPC", "brand", "promo_type"]


def load_split():
    m = pd.read_parquet(W / "panel.parquet")
    m = m[m.WEEK >= TRAIN_FROM].dropna(subset=["lag1", "mean8"])
    train = m[m.WEEK < TEST_FROM]
    test = m[m.WEEK >= TEST_FROM].sample(n=8000, random_state=SEED).reset_index(drop=True)
    return m, train, test


def as_cat(df):
    df = df.copy()
    for c in CATS:
        df[c] = df[c].astype(str).astype("category")
    return df


def fit_lgbm(train):
    return lgb.LGBMRegressor(objective="poisson", n_estimators=800, learning_rate=0.03, num_leaves=63,
                             min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                             verbose=-1).fit(as_cat(train)[FEATS], train.MOVE)


LOGLOG_NUM = ["promo", "rel_price", "cat_min_ppo", "cat_n_promo"]


def loglog_design(df, enc=None):
    lp = np.log(df.price.to_numpy())
    brands = sorted(df.brand.unique()) if enc is None else enc[1]
    inter = np.column_stack([lp * (df.brand == b).to_numpy() for b in brands])
    num = np.column_stack([df[LOGLOG_NUM].to_numpy(float), np.log1p(df.lag1.to_numpy()), np.log1p(df.mean8.to_numpy()),
                           np.sin(2 * np.pi * df.woy / 52), np.cos(2 * np.pi * df.woy / 52)])
    if enc is None:
        oh = OneHotEncoder(handle_unknown="ignore").fit(df[["series"]])
        enc = (oh, brands)
    X = sp.hstack([enc[0].transform(df[["series"]]), sp.csr_matrix(inter), sp.csr_matrix(num)]).tocsr()
    return X, enc


def fit_loglog(train):
    X, enc = loglog_design(train)
    r = Ridge(alpha=1.0).fit(X, np.log1p(train.MOVE))
    n_ser = len(enc[0].categories_[0])
    elas = dict(zip(enc[1], r.coef_[n_ser:n_ser + len(enc[1])]))
    return r, enc, elas


def demand():
    m, train, test = load_split()
    promo = test.promo.to_numpy()
    y = test.MOVE.to_numpy()
    preds = {"Last week's units (naive)": test.lag1.to_numpy(), "Mean of last 8 weeks": test.mean8.to_numpy()}
    gbm = fit_lgbm(train)
    preds["LightGBM (Poisson, all train rows)"] = gbm.predict(as_cat(test)[FEATS])
    r, enc, elas = fit_loglog(train)
    preds["Log-log ridge, store-UPC fixed effects"] = np.expm1(r.predict(loglog_design(test, enc)[0]))
    ctx = train.sample(n=10_000, random_state=SEED)
    strs = {c: str for c in CATS}
    out, man = tabular(ctx[FEATS + ["MOVE"]].astype(strs), test[FEATS].astype(strs), "MOVE", "regression")
    preds["Kumo Tabular (10k context rows)"] = out["prediction"].to_numpy()
    man |= {"labeled_examples": len(ctx), "labeled_examples_from": f"random store-UPC-weeks, weeks {TRAIN_FROM}-{TEST_FROM - 1}",
            "context_window": "10,000 labeled rows with 24 feature columns"}
    res = {"task": "Units sold per store-UPC-week at the posted price and promotion, one week ahead",
           "train_rows": len(train), "test_rows_sampled": len(test), "models": {}, "manifests": {"Kumo Tabular (10k context rows)": man},
           "loglog_elasticity_by_brand": {k: float(v) for k, v in elas.items()}}
    for k, p in preds.items():
        res["models"][k] = metrics(y, np.nan_to_num(p), promo)
        print(f"{k:45s} {res['models'][k]}", flush=True)
    test.assign(**{f"pred::{k}": v for k, v in preds.items()}).to_parquet(W / "demand_preds.parquet")
    save_results("dominicks_demand", res, complete=True)


def relational():
    """Kumo Relational on raw tables: store, product, series, offer (price/promo), weekly sales history."""
    from sdm_client import Relationship, Schema
    from sdm_client.relational_task import RelationalTask

    m = pd.read_parquet(W / "panel.parquet")
    m = m[m.WEEK >= TRAIN_FROM - 104].reset_index(drop=True)
    m["offer_id"] = np.arange(len(m))
    stores = pd.read_parquet(W / "stores.parquet").rename(columns={"store": "STORE"})
    stores["STORE"] = stores.STORE.astype(int)
    products = pd.read_parquet(W / "upc.parquet")[["UPC", "brand", "size_oz"]]
    series = m[["series", "STORE", "UPC"]].drop_duplicates("series")
    offer = m[["offer_id", "series", "week_date", "price", "price_per_oz", "promo", "promo_type", "rel_price",
               "cat_min_ppo", "cat_n_promo", "woy"]]
    sales = m[["offer_id", "series", "week_date", "MOVE", "price", "promo"]].rename(columns={"offer_id": "sale_id"})
    sales["known_at"] = sales.week_date + pd.Timedelta(days=6)  # a week's units are known at week end
    sales = sales.drop(columns=["week_date"])
    tables = {"store": stores, "product": products, "series": series, "offer": offer, "sales": sales}
    schema = Schema.from_data(
        tables,
        primary_keys={"store": "STORE", "product": "UPC", "series": "series", "offer": "offer_id", "sales": "sale_id"},
        time_columns={"store": None, "product": None, "series": None, "offer": "week_date", "sales": "known_at"},
        relationships=[Relationship("series", "STORE", "store", "STORE"), Relationship("series", "UPC", "product", "UPC"),
                       Relationship("offer", "series", "series", "series"), Relationship("sales", "series", "series", "series")],
    )
    _, train, test = load_split()
    key = m.set_index(["series", "WEEK"]).offer_id
    train = train.assign(offer_id=key.loc[list(zip(train.series, train.WEEK))].to_numpy())
    test = test.assign(offer_id=key.loc[list(zip(test.series, test.WEEK))].to_numpy())
    n_ctx, n_q = int(os.environ.get("DOM_REL_CTX", 1500)), int(os.environ.get("DOM_REL_Q", len(test)))
    test = test.iloc[:n_q]
    ctx = train.sample(n=n_ctx, random_state=SEED)
    c = pd.DataFrame({"ENTITY": ctx.offer_id, "ANCHOR_TIMESTAMP": ctx.week_date, "TARGET": ctx.MOVE.astype(float)})
    q = pd.DataFrame({"ENTITY": test.offer_id, "ANCHOR_TIMESTAMP": test.week_date})
    out, man = relational_examples(schema, RelationalTask(kind="regression", entity_table="offer"), c, q,
                                   rows_per_call=int(os.environ.get("DOM_REL_RPC", 2000)), num_neighbors=[1, 32])
    p = out["prediction"].to_numpy()
    name = f"Kumo Relational (raw tables, {n_ctx // 100 / 10:g}k context)"
    man |= {"labeled_examples_from": f"random store-UPC-weeks, weeks {TRAIN_FROM}-{TEST_FROM - 1}",
            "leakage_guard": "sales rows become visible 6 days after week start, so a row's own week is never seen"}
    res = {"models": {name: metrics(test.MOVE, p, test.promo)},
           "manifests": {name: man},
           "relational_tables": {k: frame_profile(k, v) for k, v in tables.items()}}
    print(res["models"], flush=True)
    save_results("dominicks_relational", res, complete=True)


def elasticity():
    _, train, test = load_split()
    sub = test.sample(n=1500, random_state=SEED + 1).reset_index(drop=True)
    variants = []
    for mult in (0.9, 1.0, 1.1):
        v = sub.copy()
        v["price"] = v.price * mult
        v["price_per_oz"] = v.price / v.size_oz
        v["rel_price"] = v.price / v.ref_price
        v["mult"] = mult
        variants.append(v)
    q = pd.concat(variants, ignore_index=True)
    gbm = fit_lgbm(train)
    r, enc, elas = fit_loglog(train)
    ctx = train.sample(n=10_000, random_state=SEED)
    strs = {c: str for c in CATS}
    out, man = tabular(ctx[FEATS + ["MOVE"]].astype(strs), q[FEATS].astype(strs), "MOVE", "regression")
    q["Kumo Tabular"] = out["prediction"].to_numpy()
    q["LightGBM"] = gbm.predict(as_cat(q)[FEATS])
    q["Log-log ridge"] = np.expm1(r.predict(loglog_design(q, enc)[0]))
    res = {"task": "Own-price elasticity from counterfactual re-scoring at 0.9x / 1.1x the posted price",
           "rows": len(sub), "manifests": {"Kumo Tabular": man | {"labeled_examples": len(ctx)}},
           "by_model": {}, "loglog_coefficients": {k: float(v) for k, v in elas.items()}}
    for model in ["Kumo Tabular", "LightGBM", "Log-log ridge"]:
        lo = q[q.mult == 0.9][model].clip(lower=0.5).to_numpy()
        hi = q[q.mult == 1.1][model].clip(lower=0.5).to_numpy()
        e = (np.log(hi) - np.log(lo)) / (np.log(1.1) - np.log(0.9))
        df = pd.DataFrame({"brand": sub.brand, "e": e})
        res["by_model"][model] = {"median_elasticity": float(np.median(e)),
                                  "share_wrong_sign": float((e > 0).mean()),
                                  "share_flat": float((np.abs(e) < 0.1).mean()),
                                  "median_by_brand": df.groupby("brand").e.median().round(3).to_dict()}
        print(model, res["by_model"][model], flush=True)
    q.to_parquet(W / "elasticity_preds.parquet")
    save_results("dominicks_elasticity", res, complete=True)


HFEATS = ["STORE", "UPC", "brand", "size_oz", "h", "woy", "price", "price_per_oz", "rel_price", "promo", "promo_type",
          "cat_min_ppo", "cat_n_promo", "o_last", "o_mean8", "o_mean26", "o_price", *DEMO]


def horizon_rows(m, origin, series_ids):
    o = m[m.WEEK == origin].set_index("series")
    hist = m[(m.WEEK <= origin) & (m.WEEK > origin - 26)]
    stats = pd.DataFrame({"o_last": o.MOVE, "o_price": o.price,
                          "o_mean8": hist[hist.WEEK > origin - 8].groupby("series").MOVE.mean(),
                          "o_mean26": hist.groupby("series").MOVE.mean()})
    t = m[(m.WEEK > origin) & (m.WEEK <= origin + 12) & m.series.isin(series_ids)].copy()
    t["h"] = t.WEEK - origin
    return t.merge(stats, left_on="series", right_index=True, how="inner")


def horizon():
    m = pd.read_parquet(W / "panel.parquet")
    origin = TEST_FROM - 1
    full = m[m.WEEK <= origin].groupby("series").WEEK.count()
    ok = full[full >= 200].index
    rng = np.random.default_rng(SEED)
    test_series = rng.choice(np.array(ok), size=min(200, len(ok)), replace=False)
    train_series = np.setdiff1d(m.series.unique(), test_series)
    test = horizon_rows(m, origin, test_series)
    train = pd.concat([horizon_rows(m, o, train_series) for o in (origin - 12 * k for k in range(1, 6))], ignore_index=True)
    preds = {"Mean of last 8 weeks at origin": test.o_mean8.to_numpy()}
    gbm = lgb.LGBMRegressor(objective="poisson", n_estimators=600, learning_rate=0.03, num_leaves=31, verbose=-1) \
        .fit(as_cat(train)[HFEATS], train.MOVE)
    preds["LightGBM (planned price/promo known)"] = gbm.predict(as_cat(test)[HFEATS])
    ctx = train.sample(n=min(10_000, len(train)), random_state=SEED)
    strs = {c: str for c in CATS}
    out, man = tabular(ctx[HFEATS + ["MOVE"]].astype(strs), test[HFEATS].astype(strs), "MOVE", "regression")
    preds["Kumo Tabular (planned price/promo known)"] = out["prediction"].to_numpy()
    res = {"task": "12-week-ahead weekly units from origin week 347, 200 store-UPC series",
           "rows": len(test), "series": len(test_series), "models": {},
           "manifests": {"Kumo Tabular (planned price/promo known)": man | {"labeled_examples": len(ctx),
                         "labeled_examples_from": "5 earlier 12-week origins on the other series"}}}
    for k, p in preds.items():
        res["models"][k] = metrics(test.MOVE, np.nan_to_num(p), test.promo)
        print(f"{k:45s} {res['models'][k]}", flush=True)
    test.assign(**{f"pred::{k}": v for k, v in preds.items()})[
        ["series", "WEEK", "h", "MOVE", "promo", *[f"pred::{k}" for k in preds]]].to_parquet(W / "horizon_preds.parquet")
    save_results("dominicks_horizon", res, complete=True)


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in [("prep", prep), ("demand", demand), ("relational", relational), ("elasticity", elasticity),
                     ("horizon", horizon)]:
        if step in (name, "all") and not done(f"dominicks_{name if name != 'prep' else 'dataset'}"):
            fn()
