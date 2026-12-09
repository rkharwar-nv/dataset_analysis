"""FreshRetailNet-50K: local Kumo Forecast (SDM, CPU) on the same 500 test series as exp_fresh.py.

Forecasts the 168 hours after the training window from the hourly history (2,160 steps; the
model reads the last 512), sums to daily, and scores the 7 eval days. Two variants: sales only,
and sales + hourly stock-status as a historical covariate (cross-channel attention).
Runs in the learning_kumo venv (structured-data-models installed).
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
WORK = ROOT / "data" / "work" / "fresh"
OUT = ROOT / "results" / "fresh_kumo_forecast.json"
HORIZON_H = 168


def wape(y, p):
    return float(np.abs(y - p).sum() / max(np.abs(y).sum(), 1e-9))


def bias(y, p):
    return float((p - y).sum() / max(np.abs(y).sum(), 1e-9))


def main():
    if OUT.exists() and json.loads(OUT.read_text()).get("complete"):
        print("[skip] fresh_kumo_forecast complete")
        return
    torch.manual_seed(0)
    torch.set_num_threads(4)
    tr = pd.read_parquet(WORK / "train_panel.parquet")
    ev = pd.read_parquet(WORK / "eval_panel.parquet")
    tr, ev = tr[tr.role == "test"].sort_values(["series", "dt"]), ev[ev.role == "test"].sort_values(["series", "dt"])
    model = sdm.models.KumoForecast(device="cpu")
    xq = sdm.TableTensor.from_tensor(torch.empty(HORIZON_H, 0))
    rows, t0 = [], time.time()
    for i, (s, g) in enumerate(tr.groupby("series", sort=True)):
        y = np.concatenate(g.hours_sale.to_numpy()).astype("float32")
        k = np.concatenate(g.hours_stock_status.to_numpy()).astype("float32")
        yc = sdm.TableTensor.from_tensor(torch.tensor(y).view(-1, 1), columns=["y"])
        preds = {}
        x0 = sdm.TableTensor.from_tensor(torch.empty(len(y), 0))
        preds["Kumo Forecast (sales history only)"] = model(x0, yc, xq).to_pandas()["y"].to_numpy()
        xk = sdm.TableTensor.from_tensor(torch.tensor(k).view(-1, 1), columns=["stockout"])
        preds["Kumo Forecast (+ stock-status history)"] = model(xk, yc, xq).to_pandas()["y"].to_numpy()
        days = ev[ev.series == s].dt.to_numpy()[:7]
        for name, p in preds.items():
            daily = np.clip(p, 0, None).reshape(7, 24).sum(1)
            for d, v in zip(days, daily):
                rows.append({"series": s, "dt": d, "model": name, "pred": float(v)})
        if i % 50 == 0:
            print(f"{i} series, {time.time() - t0:.0f}s", flush=True)
    secs = time.time() - t0
    pred = pd.DataFrame(rows).merge(ev[["series", "dt", "sale_amount", "stock_hour6_22_cnt"]], on=["series", "dt"])
    pred.to_parquet(WORK / "kumo_forecast_preds.parquet")
    res = {"models": {}, "manifests": {}}
    for name, g in pred.groupby("model"):
        y, p, ins = g.sale_amount.to_numpy(), g.pred.to_numpy(), (g.stock_hour6_22_cnt == 0).to_numpy()
        res["models"][name] = {"wape_all": wape(y, p), "bias_all": bias(y, p),
                               "wape_instock_days": wape(y[ins], p[ins]), "bias_instock_days": bias(y[ins], p[ins])}
        res["manifests"][name] = {
            "model": "Kumo Forecast, local SDM (structured-data-models) on CPU, weights nvidia/Kumo-Forecast "
                     "(cross-channel checkpoint run8_best_model_cr.pt, revision abff20a)",
            "endpoint": "none (not hosted on build.nvidia.com)",
            "context_window": "last 512 hourly steps (21 days) of the 2,160-step history; 168-step horizon "
                              "(72 direct + autoregressive extension)",
            "series": int(pred.series.nunique()), "historical_covariates": "stock status" if "stock" in name else "none",
            "future_covariates": "not supported by the model",
            "wall_s_both_variants": round(secs, 1)}
        print(name, res["models"][name], flush=True)
    res["complete"] = True
    res["peak_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)
    OUT.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
