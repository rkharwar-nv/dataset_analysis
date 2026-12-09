"""Shared helpers for the retail Kumo experiments."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import sdm

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(4)


def seed(s: int = 0) -> None:
    torch.manual_seed(s)
    np.random.seed(s)


class Timer:
    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *exc):
        self.secs = time.time() - self.t0


def save_results(name: str, payload: dict) -> None:
    path = RESULTS / f"{name}.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    old.update(payload)
    path.write_text(json.dumps(old, indent=2, default=float))
    print(f"[saved] {path.name}: {list(payload)}")


# ---------------------------------------------------------------- tables


def to_tt(df: pd.DataFrame, pkey: str | None = None, fkeys=(), overrides=None) -> sdm.TableTensor:
    """DataFrame -> TableTensor, keys marked as `id`, text and unsupported columns dropped."""
    ov = {**({pkey: "id"} if pkey else {}), **dict.fromkeys(fkeys, "id"), **(overrides or {})}
    stypes = sdm.infer_stypes(df.head(20_000), overrides=ov, text="drop", unsupported="drop")
    return sdm.TableTensor.from_pandas(df=df[list(stypes)], stypes=stypes, device=DEVICE)


def build_relational(tables: dict[str, pd.DataFrame], pkeys: dict[str, str | None],
                     fkeys: dict[str, dict[str, str]], time_cols: dict[str, str],
                     overrides: dict[str, dict] | None = None):
    """tables: name -> df; fkeys: table -> {fk_col: parent_table}. Returns (RelationalData, sampler)."""
    overrides = overrides or {}
    tts = {n: to_tt(df, pkeys.get(n), fkeys.get(n, {}).keys(),
                    {**{c: "datetime" for c in [time_cols.get(n)] if c}, **overrides.get(n, {})})
           for n, df in tables.items()}
    rels = [{"left_table": t, "left_column": fk, "right_table": p, "right_column": pkeys[p]}
            for t, m in fkeys.items() for fk, p in m.items()]
    data = sdm.RelationalData(tables=tts, relationships=rels)
    sampler = data.sampler(time_columns=time_cols)
    for n, tt in tts.items():
        print(f"  table {n:14s} rows={tt.size(0):>10,}  stypes={dict(tt.stypes) if hasattr(tt, 'stypes') else ''}")
    return data, sampler


def task_tt(df: pd.DataFrame, entity: str, time_col: str, target: str, target_stype: str,
            extra: dict | None = None) -> sdm.TableTensor:
    st = {entity: "id", time_col: "datetime", target: target_stype, **(extra or {})}
    return sdm.TableTensor.from_pandas(df=df[list(st)], stypes=st, device=DEVICE)


def run_kumo_relational(model, sampler, ctx_df, qry_df, *, entity, table, table_col, time_col,
                        target, target_stype, num_neighbors=(8, 8), extra=None, batch=2000):
    """Fit on ctx_df (labelled), predict qry_df. Returns predictions DataFrame + seconds."""
    link = {"task_column": entity, "table": table, "table_column": table_col}
    ctx = task_tt(ctx_df, entity, time_col, target, target_stype, extra)
    if target_stype == "categorical":
        qdf = qry_df.copy()
        qdf[target] = ctx_df[target].iloc[0]  # placeholder, dropped before sampling
    else:
        qdf = qry_df.assign(**{target: 0.0})
    qry = task_tt(qdf, entity, time_col, target, target_stype, extra)
    with Timer() as t:
        c, c_rel = sampler(ctx, task_link=link, task_time_column=time_col, num_neighbors=list(num_neighbors))
        model.fit(x=c.drop_columns(target), y=c[target], related_tables=c_rel)
        outs = []
        for s in range(0, len(qry_df), batch):
            q, q_rel = sampler(qry[s:s + batch].drop_columns(target), task_link=link,
                               task_time_column=time_col, num_neighbors=list(num_neighbors))
            outs.append(model.predict(q, q_rel).to_pandas())
        model.clear()
    return pd.concat(outs, ignore_index=True), t.secs


def run_kumo_tabular(model, Xc: pd.DataFrame, yc: pd.Series, Xq: pd.DataFrame, target_stype: str,
                     overrides=None):
    df = pd.concat([Xc, Xq], ignore_index=True)
    st = sdm.infer_stypes(df.head(20_000), overrides=overrides or {}, text="drop", unsupported="drop")
    st = {k: v for k, v in st.items() if v != "id"}
    X = sdm.TableTensor.from_pandas(df=df[list(st)], stypes=st, device=DEVICE)
    y = sdm.TableTensor.from_pandas(df=yc.to_frame("y"), stypes={"y": target_stype}, device=DEVICE)
    xc, xq = X.split([len(Xc), len(Xq)])
    with Timer() as t:
        out = model(x_context=xc, y_context=y, x_query=xq)
    return out.to_pandas(), t.secs


def pos_prob(out: pd.DataFrame, positive="True") -> np.ndarray:
    cols = [c for c in out.columns]
    for cand in [positive, "1", "True", "1.0"]:
        if cand in cols:
            return out[cand].to_numpy()
    raise KeyError(f"no positive column among {cols}")


def median_pred(out: pd.DataFrame) -> np.ndarray:
    return out["q500"].to_numpy() if "q500" in out else out.mean(axis=1).to_numpy()


def latest(df: pd.DataFrame, time_col: str, k: int) -> pd.DataFrame:
    return df.sort_values(time_col, ascending=False).head(k)


# ---------------------------------------------------------------- metrics

from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score  # noqa: E402


def clf_metrics(y, p) -> dict:
    return {"auroc": float(roc_auc_score(y, p)), "auprc": float(average_precision_score(y, p)),
            "base_rate": float(np.mean(y))}


def reg_metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {"mae": float(mean_absolute_error(y, p)),
            "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
            "wape": float(np.abs(y - p).sum() / max(np.abs(y).sum(), 1e-9))}
