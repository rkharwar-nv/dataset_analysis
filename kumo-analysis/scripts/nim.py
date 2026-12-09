"""Hosted Kumo NIM helpers (build.nvidia.com). Reads the API key from $BUILD_NVIDIA_API_KEY."""

from __future__ import annotations

import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sdm_client import KumoRelational, KumoTabular, Request, SDMClient

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
WORK = ROOT / "data" / "work"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
RELBENCH_CACHE = RAW / "sdm-relbench"
for p in (RESULTS, FIGURES, WORK):
    p.mkdir(parents=True, exist_ok=True)

ENDPOINTS = {m: f"https://ai.api.nvidia.com/v1/structured-data/nvidia/{m}/predictions"
             for m in ("kumo-relational", "kumo-tabular")}
MODEL_INFO = {
    "kumo-relational": "Kumo Relational, hosted NIM nvidia/kumo-relational (release 1.0.0)",
    "kumo-tabular": "Kumo Tabular, hosted NIM nvidia/kumo-tabular",
}


def client(model: str) -> SDMClient:
    return SDMClient(ENDPOINTS[model], api_key=os.environ["BUILD_NVIDIA_API_KEY"], exact_url=True,
                     bearer_token=True, timeout=900, max_retries=4)


def _transient(e: Exception) -> bool:
    s = str(e)
    return any(k in s for k in ("TRANSPORT_ERROR", "[429", "[500", "[502", "[503", "[504", "timed out", "Timeout"))


def predict(request, model: str, attempts: int = 6) -> tuple[pd.DataFrame, float]:
    handle = KumoRelational() if model == "kumo-relational" else KumoTabular()
    for i in range(attempts):
        t0 = time.time()
        try:
            with client(model) as c:
                out = c.predict(request, model=handle).to_pandas()
            return out, time.time() - t0
        except Exception as e:  # noqa: BLE001
            if i == attempts - 1 or not _transient(e):
                raise
            wait = 30 * 2 ** i
            print(f"  transient error ({str(e)[:120]}); retry {i + 1}/{attempts - 1} in {wait}s", flush=True)
            time.sleep(wait)


# ---------------------------------------------------------------- manifests


def request_manifest(req, model: str) -> dict:
    """What a request actually sends: per-call bytes and rows per table."""
    envs = req._envelopes or ()
    calls = []
    for e in envs:
        def rows(half):
            h = e.get(half, {})
            r = {"instance_table": len(h.get("instance_table", {}).get("rows", []))}
            for t, v in (h.get("related_tables") or {}).items():
                r[t] = len(v.get("rows", []))
            return r
        calls.append({"bytes": len(json.dumps(e, default=str)), "context_rows": rows("context"),
                      "predict_rows": rows("predict")})
    m = {"model": MODEL_INFO[model], "endpoint": ENDPOINTS[model], "n_calls": len(calls)}
    if calls:
        m |= {"bytes_per_call_max": max(c["bytes"] for c in calls),
              "bytes_total": sum(c["bytes"] for c in calls),
              "first_call": calls[0], "bytes_measured": "JSON size of the encoded request envelope"}
        inf = envs[0].get("inference", {})
        m["inference"] = inf.get("inference_config", {})
        sch = envs[0].get("schema", {})
        m["columns_sent"] = {t: {c: v.get("stype") for c, v in d.get("columns", {}).items()}
                             for t, d in [("instance_table", sch.get("instance_table", {})),
                                          *(sch.get("related_tables") or {}).items()]}
    return m


def tabular_manifest(context: pd.DataFrame, query: pd.DataFrame) -> dict:
    return {"model": MODEL_INFO["kumo-tabular"], "endpoint": ENDPOINTS["kumo-tabular"], "n_calls": 1,
            "context_rows": len(context), "predict_rows": len(query), "n_feature_columns": query.shape[1],
            "bytes_per_call_max": len(context.to_json(orient="values")) + len(query.to_json(orient="values")),
            "bytes_measured": "estimate: JSON array encoding of the context and query frames",
            "columns_sent": {c: str(t) for c, t in query.dtypes.items()}}


def frame_profile(name: str, df: pd.DataFrame, time_col: str | None = None, path: Path | None = None) -> dict:
    d = {"table": name, "rows": int(len(df)), "columns": int(df.shape[1])}
    if path is not None and Path(path).exists():
        d["disk_mb"] = round(Path(path).stat().st_size / 1e6, 1)
    if time_col and time_col in df:
        t = pd.to_datetime(df[time_col])
        d["time_span"] = [str(t.min().date()), str(t.max().date())]
    return d


def peak_rss_gb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)


# ---------------------------------------------------------------- calls


def relational_examples(schema, task, context: pd.DataFrame, query: pd.DataFrame,
                        rows_per_call: int = 4000, **kw) -> tuple[pd.DataFrame, dict]:
    """Supplied-label Kumo Relational call; halves rows_per_call on 413 (30 MB payload cap)."""
    from sdm_client.errors import NimRequestError

    while True:
        t0 = time.time()
        req = schema.materialize_examples(task, context, query, rows_per_call=rows_per_call, **kw)
        prep = time.time() - t0
        try:
            out, secs = predict(req, "kumo-relational")
            man = request_manifest(req, "kumo-relational") | {
                "prepare_s": round(prep, 1), "api_s": round(secs, 1), "rows_per_call": rows_per_call,
                "labeled_examples": len(context), "rows_scored": len(query),
                "num_neighbors": list(kw.get("num_neighbors") or []) or "client default (2 hops)"}
            return out, man
        except NimRequestError as e:
            if "413" not in str(e) or rows_per_call <= 250:
                raise
            rows_per_call //= 2
            print(f"  413 -> rows_per_call={rows_per_call}", flush=True)


def tabular(context: pd.DataFrame, query: pd.DataFrame, target: str, task: str,
            max_rows_per_call: int = 8000) -> tuple[pd.DataFrame, dict]:
    """task: 'classification' or 'regression'. Query must not contain the target. Splits large queries."""
    outs, secs = [], 0.0
    for s in range(0, len(query), max_rows_per_call):
        req = Request(context=context, predict=query.iloc[s:s + max_rows_per_call], target=target, task=task)
        o, t = predict(req, "kumo-tabular")
        outs.append(o)
        secs += t
    out = pd.concat(outs, ignore_index=True)
    man = tabular_manifest(context.drop(columns=[target]), query.iloc[:max_rows_per_call])
    man |= {"n_calls": len(outs), "api_s": round(secs, 1), "rows_scored": len(query), "task": task}
    return out, man


# ---------------------------------------------------------------- bookkeeping


def done(name: str) -> bool:
    p = RESULTS / f"{name}.json"
    if p.exists() and json.loads(p.read_text()).get("complete"):
        print(f"[skip] {name} already complete", flush=True)
        return True
    return False


def save_results(name: str, payload: dict, complete: bool = False) -> None:
    path = RESULTS / f"{name}.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    old.update(payload)
    if complete:
        old["complete"] = True
        old["peak_rss_gb"] = peak_rss_gb()
    path.write_text(json.dumps(old, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(f"[saved] {path.name}: {list(payload)}", flush=True)


# ---------------------------------------------------------------- metrics

from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402


def bootstrap(fn, y, p, n=200, seed=0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        try:
            vals.append(fn(y[i], p[i]))
        except ValueError:
            pass
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(p, float))))


def clf_report(y, p) -> dict:
    lo, hi = bootstrap(roc_auc_score, y, p)
    return {"auroc": float(roc_auc_score(y, p)), "auroc_ci": [lo, hi],
            "auprc": float(average_precision_score(y, p)), "base_rate": float(np.mean(y)), "n": int(len(y))}


def reg_report(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    lo, hi = bootstrap(mae, y, p)
    return {"mae": mae(y, p), "mae_ci": [lo, hi], "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
            "wape": float(np.abs(y - p).sum() / max(np.abs(y).sum(), 1e-9)),
            "spearman": float(pd.Series(y).corr(pd.Series(p), method="spearman")), "n": int(len(y))}


def prob_col(out: pd.DataFrame) -> np.ndarray:
    for c in ["probability_1", "probability_True", "probability_true", "probability_1.0"]:
        if c in out:
            return out[c].to_numpy()
    raise KeyError(list(out.columns))


if __name__ == "__main__":
    sys.exit("helper module")
