"""FreshRetailNet-50K: (A) 7-day daily demand forecasting, (B) stockout-censored demand recovery.

Hosted Kumo Tabular vs LightGBM vs classical baselines. Kumo Forecast (local) runs in
exp_fresh_forecast.py on the panel this script writes.

usage: python exp_fresh.py [prep|forecast|censor|all]
"""

from __future__ import annotations

import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

from nim import RAW, done, frame_profile, save_results, tabular

SRC = RAW / "FreshRetailNet-50K" / "data"
WORK = RAW.parent / "work" / "fresh"
WORK.mkdir(parents=True, exist_ok=True)
IDS = ["city_id", "store_id", "management_group_id", "first_category_id", "second_category_id",
       "third_category_id", "product_id"]
FUT = ["discount", "holiday_flag", "activity_flag", "precpt", "avg_temperature", "avg_humidity", "avg_wind_level"]
N_TEST_SERIES, N_TRAIN_SERIES = 500, 4000
H = 7


def wape(y, p):
    return float(np.abs(y - p).sum() / max(np.abs(y).sum(), 1e-9))


def bias(y, p):
    return float((p - y).sum() / max(np.abs(y).sum(), 1e-9))


def prep():
    tr = pd.read_parquet(SRC / "train.parquet")
    ev = pd.read_parquet(SRC / "eval.parquet")
    for d in (tr, ev):
        d["series"] = d.store_id.astype(str) + "_" + d.product_id.astype(str)
        d["dt"] = pd.to_datetime(d.dt)
    rng = np.random.default_rng(0)
    series = tr.series.unique()
    rng.shuffle(series)
    test_s, train_s = series[:N_TEST_SERIES], series[N_TEST_SERIES:N_TEST_SERIES + N_TRAIN_SERIES]
    keep = set(test_s) | set(train_s)
    tr, ev = tr[tr.series.isin(keep)].copy(), ev[ev.series.isin(keep)].copy()
    tr["role"] = np.where(tr.series.isin(test_s), "test", "train")
    ev["role"] = np.where(ev.series.isin(test_s), "test", "train")
    tr.to_parquet(WORK / "train_panel.parquet")
    ev.to_parquet(WORK / "eval_panel.parquet")
    full_tr = pd.read_parquet(SRC / "train.parquet", columns=["store_id", "product_id", "dt"])
    full_ev = pd.read_parquet(SRC / "eval.parquet", columns=["store_id", "product_id", "dt"])
    profile = {"tables": [frame_profile("train (daily rows, 24 hourly values each)", full_tr, "dt", SRC / "train.parquet")
                          | {"series": int(full_tr.groupby(["store_id", "product_id"]).ngroups)},
                          frame_profile("eval", full_ev, "dt", SRC / "eval.parquet")],
               "subset": {"test_series": N_TEST_SERIES, "train_series_for_examples": N_TRAIN_SERIES,
                          "selection": "random store-product series, numpy seed 0",
                          "test_rows_train_window": int((tr.role == "test").sum()),
                          "train_rows_train_window": int((tr.role == "train").sum())}}
    save_results("fresh_dataset", {"dataset_profile": profile}, complete=True)
    print("prep:", tr.shape, ev.shape)


# ---------------------------------------------------------------- A. daily forecasting


def origin_features(panel: pd.DataFrame, origin: pd.Timestamp, targets: pd.DataFrame) -> pd.DataFrame:
    """Features at `origin` (last observed day) for target rows (series, dt) with dt in (origin, origin+7]."""
    hist = panel[panel.dt <= origin]
    piv = hist.pivot_table(index="series", columns="dt", values="sale_amount").sort_index(axis=1)
    so = hist.pivot_table(index="series", columns="dt", values="stock_hour6_22_cnt").sort_index(axis=1)
    v = piv.to_numpy()
    f = pd.DataFrame(index=piv.index)
    for k in range(1, 8):
        f[f"lag{k}"] = v[:, -k]
    for w in (7, 14, 28):
        f[f"mean{w}"] = np.nanmean(v[:, -w:], axis=1)
    f["std28"] = np.nanstd(v[:, -28:], axis=1)
    f["stockout_hours_7d"] = np.nanmean(so.to_numpy()[:, -7:], axis=1)
    instock = np.where(so.to_numpy()[:, -28:] == 0, v[:, -28:], np.nan)
    f["mean28_instock"] = np.nanmean(instock, axis=1)
    dows = piv.columns.dayofweek.to_numpy()
    t = targets.merge(f, left_on="series", right_index=True, how="left")
    t["h"] = (t.dt - origin).dt.days
    t["dow"] = t.dt.dt.dayofweek
    same = np.stack([np.nanmean(v[:, -28:][:, dows[-28:] == d], axis=1) for d in range(7)], axis=1)
    idx = piv.index.get_indexer(t.series)
    t["same_dow_mean4"] = same[idx, t.dow.to_numpy()]
    t["seasonal_naive"] = v[idx, -7 + ((t.dow.to_numpy() - dows[-7]) % 7)]
    return t


FEATS = IDS + ["h", "dow", *FUT, *[f"lag{k}" for k in range(1, 8)], "mean7", "mean14", "mean28", "std28",
               "stockout_hours_7d", "mean28_instock", "same_dow_mean4"]


def forecast():
    tr = pd.read_parquet(WORK / "train_panel.parquet")
    ev = pd.read_parquet(WORK / "eval_panel.parquet")
    last = tr.dt.max()
    cols = ["series", "dt", "sale_amount", "stock_hour6_22_cnt", *IDS, *FUT]
    # training examples: 5 historical origins on training series
    tr_rows = []
    for k in range(1, 6):
        origin = last - pd.Timedelta(days=7 * k)
        tgt = tr[(tr.role == "train") & (tr.dt > origin) & (tr.dt <= origin + pd.Timedelta(days=H))][cols]
        tr_rows.append(origin_features(tr, origin, tgt))
    train = pd.concat(tr_rows, ignore_index=True)
    test = origin_features(tr, last, ev[ev.role == "test"][cols])
    for d in (train, test):
        for c in IDS:
            d[c] = d[c].astype("category")
    y = test.sale_amount.to_numpy()
    instock = (test.stock_hour6_22_cnt == 0).to_numpy()
    preds = {"Seasonal naive (same weekday last week)": test.seasonal_naive.to_numpy(),
             "Mean of last 7 days": test.mean7.to_numpy(),
             "Mean of last 28 in-stock days": test.mean28_instock.fillna(test.mean28).to_numpy()}

    params = dict(n_estimators=600, learning_rate=0.03, num_leaves=63, min_child_samples=50,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
    gbm = lgb.LGBMRegressor(objective="l1", **params).fit(train[FEATS], train.sale_amount)
    preds["LightGBM (global, L1)"] = gbm.predict(test[FEATS])

    ctx = train.sample(n=10_000, random_state=0)
    out, man = tabular(ctx[FEATS + ["sale_amount"]].astype({c: str for c in IDS}),
                       test[FEATS].astype({c: str for c in IDS}), "sale_amount", "regression")
    preds["Kumo Tabular (10k context rows)"] = out["prediction"].to_numpy()
    man |= {"labeled_examples": len(ctx), "labeled_examples_from": "5 weekly forecast origins on 4,000 other series",
            "context_window": "10,000 labeled rows (features at origin + known future discount/promo/weather)"}
    res = {"task": "7-day-ahead daily sales per store-product, origin = last training day",
           "n_series": int(test.series.nunique()), "n_rows": len(test), "instock_share": float(instock.mean()),
           "lightgbm_setup": {"train_rows": len(train), "n_features": len(FEATS)},
           "manifests": {"Kumo Tabular (10k context rows)": man}, "models": {}}
    for k, p in preds.items():
        p = np.nan_to_num(np.asarray(p, float))
        res["models"][k] = {"wape_all": wape(y, p), "bias_all": bias(y, p),
                            "wape_instock_days": wape(y[instock], p[instock]),
                            "bias_instock_days": bias(y[instock], p[instock])}
        print(f"{k:45s} {res['models'][k]}", flush=True)
    test.assign(**{f"pred::{k}": v for k, v in preds.items()})[
        ["series", "dt", "sale_amount", "stock_hour6_22_cnt", "discount", "activity_flag", *[f"pred::{k}" for k in preds]]
    ].to_parquet(WORK / "forecast_preds.parquet")
    save_results("fresh_forecast", res, complete=True)


# ---------------------------------------------------------------- B. censored demand


def hourly(panel: pd.DataFrame) -> pd.DataFrame:
    S = np.stack(panel.hours_sale.to_numpy())
    K = np.stack(panel.hours_stock_status.to_numpy())
    return panel.reset_index(drop=True), S, K


def censor_rows(panel, S, K, mode, rng, max_days=4):
    """mode='synthetic': fully in-stock days, mask hours h0..21. mode='real': stockout hours on stockout days."""
    hours = np.arange(24)
    # per-series in-stock hourly profile (share of daily sales), from fully in-stock days
    full = K[:, 6:22].sum(1) == 0
    prof = (pd.DataFrame(S[full]).groupby(panel.series[full].to_numpy()).sum())
    prof = prof.div(prof.sum(1).replace(0, np.nan), axis=0)
    glob = S[full].sum(0) / S[full].sum()
    rows = []
    cand = np.where(full)[0] if mode == "synthetic" else np.where(K[:, 6:22].sum(1) > 0)[0]
    cand = pd.Series(cand).groupby(panel.series.to_numpy()[cand]).apply(
        lambda s: s.sample(min(max_days, len(s)), random_state=int(rng.integers(1e9)))).to_numpy()
    for i in cand:
        if mode == "synthetic":
            h0 = int(rng.integers(14, 21))
            masked = hours[(hours >= h0) & (hours < 22)]
        else:
            so = hours[(K[i] == 1) & (hours >= 6) & (hours < 22)]
            h0 = int(so.min())
            masked = so
        p = prof.loc[panel.series[i]].to_numpy() if panel.series[i] in prof.index else glob
        p = np.nan_to_num(p, nan=0) if np.isfinite(p).all() else glob
        open_hours = (hours >= 6) & (hours < h0) & (K[i] == 0)
        pre = S[i, open_hours].sum()
        pre_share = p[open_hours].sum()
        for h in masked:
            rows.append({"row": i, "hour": int(h), "cutoff_hour": h0, "pre_sales": pre, "pre_share": pre_share,
                         "hour_share": p[h], "glob_share": glob[h], "target": S[i, h]})
    r = pd.DataFrame(rows)
    meta = panel.loc[r.row, ["series", "dt", *IDS, *FUT]].reset_index(drop=True)
    r = pd.concat([r.reset_index(drop=True), meta], axis=1)
    r["dow"] = r.dt.dt.dayofweek
    r["profile_estimate"] = np.where(r.pre_share > 0.05, r.pre_sales * r.hour_share / r.pre_share.clip(lower=1e-6), 0)
    return r


CFEATS = IDS + ["hour", "cutoff_hour", "pre_sales", "pre_share", "hour_share", "glob_share", "dow", *FUT, "profile_estimate"]


def censor():
    tr = pd.read_parquet(WORK / "train_panel.parquet")
    rng = np.random.default_rng(1)
    parts = {}
    for role in ("train", "test"):
        panel, S, K = hourly(tr[tr.role == role])
        parts[role] = (panel, S, K)
    train = censor_rows(*parts["train"], "synthetic", rng, max_days=3)
    test = censor_rows(*parts["test"], "synthetic", rng, max_days=4)
    real = censor_rows(*parts["test"], "real", rng, max_days=4)
    print("censor rows: train", len(train), "test", len(test), "real", len(real), flush=True)
    for d in (train, test, real):
        for c in IDS:
            d[c] = d[c].astype("category")

    preds = {"Observed (censored, no correction)": np.zeros(len(test)),
             "Hourly-profile scaling": test.profile_estimate.to_numpy()}
    gbm = lgb.LGBMRegressor(objective="l2", n_estimators=500, learning_rate=0.03, num_leaves=63,
                            min_child_samples=50, verbose=-1).fit(train[CFEATS], train.target)
    preds["LightGBM"] = gbm.predict(test[CFEATS]).clip(min=0)
    ctx = train.sample(n=min(10_000, len(train)), random_state=0)
    as_str = {c: str for c in IDS}
    out, man = tabular(ctx[CFEATS + ["target"]].astype(as_str), test[CFEATS].astype(as_str), "target", "regression")
    preds["Kumo Tabular"] = out["prediction"].to_numpy().clip(min=0)
    man |= {"labeled_examples": len(ctx), "labeled_examples_from": "synthetic evening masks on 4,000 other series"}

    # evaluate at the (series, day) level: total demand in the masked block
    blocks = test[["row", "target"]].copy()
    res = {"task": "Recover hourly sales hidden by a stockout (evening hours masked on fully in-stock days)",
           "n_masked_hours": len(test), "n_masked_days": int(test.row.nunique()),
           "n_train_examples": len(train), "manifests": {"Kumo Tabular": man}, "models": {}}
    yb = blocks.groupby("row").target.sum()
    for k, p in preds.items():
        pb = pd.Series(p, index=test.index).groupby(test.row).sum()
        res["models"][k] = {"wape_block": wape(yb.to_numpy(), pb.to_numpy()), "bias_block": bias(yb.to_numpy(), pb.to_numpy()),
                            "wape_hour": wape(test.target.to_numpy(), p)}
        print(f"{k:40s} {res['models'][k]}", flush=True)

    # apply to real stockouts: estimated lost demand vs observed sales on those days
    out_r, _ = tabular(ctx[CFEATS + ["target"]].astype(as_str), real[CFEATS].astype(as_str), "target", "regression")
    real["kumo_latent"] = out_r["prediction"].to_numpy().clip(min=0)
    real["lgbm_latent"] = gbm.predict(real[CFEATS]).clip(min=0)
    panel, S, _ = parts["test"]
    days = real.row.unique()
    observed = S[days].sum()
    res["real_stockouts"] = {
        "n_stockout_days": int(len(days)), "n_stockout_hours": len(real),
        "observed_sales_on_those_days": float(observed),
        "kumo_lost_sales": float(real.kumo_latent.sum()), "lgbm_lost_sales": float(real.lgbm_latent.sum()),
        "profile_lost_sales": float(real.profile_estimate.sum()),
        "kumo_lost_share_of_observed": float(real.kumo_latent.sum() / observed),
        "lgbm_lost_share_of_observed": float(real.lgbm_latent.sum() / observed),
        "profile_lost_share_of_observed": float(real.profile_estimate.sum() / observed),
    }
    print(res["real_stockouts"], flush=True)
    test.assign(**{f"pred::{k}": v for k, v in preds.items()}).to_parquet(WORK / "censor_preds.parquet")
    real.to_parquet(WORK / "censor_real.parquet")
    save_results("fresh_censor", res, complete=True)


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    if step in ("prep", "all") and not done("fresh_dataset"):
        prep()
    if step in ("forecast", "all") and not done("fresh_forecast"):
        forecast()
    if step in ("censor", "all") and not done("fresh_censor"):
        censor()
