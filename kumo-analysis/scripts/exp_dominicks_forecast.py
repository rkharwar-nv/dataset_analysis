"""Dominick's OJ: local Kumo Forecast on the 12-week horizon rows written by exp_dominicks.py horizon.

History is weekly units for weeks 1-347 (gaps left as NaN), left-padded with NaN to the
model's 512-step context. Variants: units only; units + own price history as a covariate.
Runs in the learning_kumo venv.
"""

from __future__ import annotations

import json
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import sdm

ROOT = Path(__file__).resolve().parents[1]
W = ROOT / "data" / "work" / "dominicks"
OUT = ROOT / "results" / "dominicks_kumo_forecast.json"
ORIGIN, H, CTX = 347, 12, 512


def wape(y, p):
    return float(np.abs(y - p).sum() / max(np.abs(y).sum(), 1e-9))


def main():
    if OUT.exists() and json.loads(OUT.read_text()).get("complete"):
        print("[skip] dominicks_kumo_forecast complete")
        return
    torch.manual_seed(0)
    torch.set_num_threads(4)
    tgt = pd.read_parquet(W / "horizon_preds.parquet")
    m = pd.read_parquet(W / "panel.parquet", columns=["series", "WEEK", "MOVE", "price"])
    m = m[m.WEEK <= ORIGIN]
    units = m.pivot(index="series", columns="WEEK", values="MOVE").reindex(columns=range(1, ORIGIN + 1))
    price = m.pivot(index="series", columns="WEEK", values="price").reindex(columns=range(1, ORIGIN + 1)).ffill(axis=1)
    model = sdm.models.KumoForecast(device="cpu")
    xq = sdm.TableTensor.from_tensor(torch.empty(H, 0))
    pad = CTX - ORIGIN
    rows, t0 = [], time.time()
    for s in tgt.series.unique():
        y = np.concatenate([np.full(pad, np.nan), units.loc[s].to_numpy(float)]).astype("float32")
        pr = np.concatenate([np.full(pad, np.nan), price.loc[s].to_numpy(float)]).astype("float32")
        yc = sdm.TableTensor.from_tensor(torch.tensor(y).view(-1, 1), columns=["y"])
        x0 = sdm.TableTensor.from_tensor(torch.empty(CTX, 0))
        xp = sdm.TableTensor.from_tensor(torch.tensor(pr).view(-1, 1), columns=["price"])
        for name, xc in [("Kumo Forecast (units history only)", x0), ("Kumo Forecast (+ price history)", xp)]:
            p = model(xc, yc, xq).to_pandas()["y"].to_numpy()
            rows += [{"series": s, "WEEK": ORIGIN + h + 1, "model": name, "pred": max(float(v), 0.0)} for h, v in enumerate(p)]
    secs = time.time() - t0
    pred = pd.DataFrame(rows).merge(tgt[["series", "WEEK", "MOVE", "promo"]], on=["series", "WEEK"])
    res = {"models": {}, "manifests": {}}
    for name, g in pred.groupby("model"):
        y, p, pr = g.MOVE.to_numpy(float), g.pred.to_numpy(), g.promo.to_numpy(bool)
        res["models"][name] = {"wape": wape(y, p), "bias": float((p - y).sum() / y.sum()),
                               "wape_promo_weeks": wape(y[pr], p[pr]), "wape_regular_weeks": wape(y[~pr], p[~pr]),
                               "n": int(len(y)), "n_promo": int(pr.sum())}
        res["manifests"][name] = {
            "model": "Kumo Forecast, local SDM on CPU, weights nvidia/Kumo-Forecast (cross-channel checkpoint)",
            "endpoint": "none (not hosted on build.nvidia.com)",
            "context_window": f"512 weekly steps: {ORIGIN} observed weeks left-padded with {pad} NaN steps; 12-step horizon",
            "series": int(pred.series.nunique()), "future_covariates": "not supported (planned prices/promos unused)",
            "historical_covariates": "own price" if "price" in name else "none", "wall_s_both_variants": round(secs, 1)}
        print(name, res["models"][name], flush=True)
    res["complete"] = True
    res["peak_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)
    OUT.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
