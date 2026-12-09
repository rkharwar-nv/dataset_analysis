"""Build REPORT.md and figures/*.png from results/*.json. Safe to re-run; missing results are skipped."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)
R = {p.stem: json.loads(p.read_text()) for p in RES.glob("*.json")}

GROUP1, GROUP2 = "Relational & behavioral", "Demand & pricing"

# id, group, dataset, use case, file, kumo model key, LightGBM key, simple baseline key, metric, higher is better
TASKS = [
    ("hm_churn", GROUP1, "RelBench rel-hm (H&M)", "Customer churn, 7 days", "relbench_rel-hm_user-churn",
     "Kumo Relational (ctx=5000)", "LightGBM + RFM features", None, "auroc", True),
    ("hm_sales", GROUP1, "RelBench rel-hm (H&M)", "Article sales, 7 days", "relbench_rel-hm_item-sales",
     "Kumo Relational (ctx=5000)", "LightGBM + RFM features", "Global median (train)", "mae", False),
    ("hm_recs", GROUP1, "RelBench rel-hm (H&M)", "Top-12 recommendations", "relhm_recs",
     "Kumo Relational (pairs table)", "LightGBM on pair features", "Popularity, last 7 days", "map@12", True),
    ("amz_uchurn", GROUP1, "RelBench rel-amazon", "Customer churn, 3 months", "relbench_rel-amazon_user-churn",
     "Kumo Relational (ctx=5000)", "LightGBM + RFM features", None, "auroc", True),
    ("amz_ultv", GROUP1, "RelBench rel-amazon", "Customer LTV, 3 months", "relbench_rel-amazon_user-ltv",
     "Kumo Relational (ctx=5000)", "LightGBM + RFM features", "Global median (train)", "mae", False),
    ("amz_ichurn", GROUP1, "RelBench rel-amazon", "Product churn, 3 months", "relbench_rel-amazon_item-churn",
     "Kumo Relational (ctx=5000)", "LightGBM + RFM features", None, "auroc", True),
    ("amz_iltv", GROUP1, "RelBench rel-amazon", "Product LTV, 3 months", "relbench_rel-amazon_item-ltv",
     "Kumo Relational (ctx=5000)", "LightGBM + RFM features", "Global median (train)", "mae", False),
    ("ar23_vol", GROUP1, "Amazon Reviews 2023 (All_Beauty)", "Product review volume, 90 days", "ar23_volume",
     "Kumo Relational (ctx=3000)", "LightGBM + review aggregates", "Global median (train)", "mae", False),
    ("ar23_neg", GROUP1, "Amazon Reviews 2023 (All_Beauty)", "Negative-review risk", "ar23_negative",
     "Kumo Relational (ctx=3000)", "LightGBM + product rating history", "Product's past negative share", "auroc", True),
    ("syn_churn", GROUP1, "Synerise RecSys 2025", "Buyer churn, 14 days", "synerise_churn",
     "Kumo Relational (ctx=3000)", "LightGBM + RFM features", "Recency only (days since last buy)", "auroc", True),
    ("syn_prop", GROUP1, "Synerise RecSys 2025", "Category propensity, 14 days", "synerise_propensity",
     "Kumo Relational (ctx=3000)", "LightGBM + RFM features", "Recency only (days since last buy)", "auroc", True),
    ("tb_click", GROUP1, "Taobao-MM", "Click propensity", "taobao_click",
     "Kumo Relational (ctx=3000)", "LightGBM + CTR features", "User's past CTR", "auroc", True),
    ("dom_demand", GROUP2, "Dominick's (orange juice)", "Next-week units at posted price", "dominicks_demand",
     "Kumo Tabular (10k context rows)", "LightGBM (Poisson, all train rows)", "Mean of last 8 weeks", "wape", False),
    ("dom_rel", GROUP2, "Dominick's (orange juice)", "Next-week units, raw tables", "dominicks_relational",
     "Kumo Relational (raw tables, 1.5k context)", ("dominicks_demand", "LightGBM (Poisson, all train rows)"),
     ("dominicks_demand", "Mean of last 8 weeks"), "wape", False),
    ("dom_h12", GROUP2, "Dominick's (orange juice)", "12-week forecast, promo plan known", "dominicks_horizon",
     "Kumo Tabular (planned price/promo known)", "LightGBM (planned price/promo known)", "Mean of last 8 weeks at origin", "wape", False),
    ("dom_kf", GROUP2, "Dominick's (orange juice)", "12-week forecast, history only", "dominicks_kumo_forecast",
     "Kumo Forecast (+ price history)", ("dominicks_horizon", "LightGBM (planned price/promo known)"),
     ("dominicks_horizon", "Mean of last 8 weeks at origin"), "wape", False),
    ("fr_fc", GROUP2, "FreshRetailNet-50K", "7-day daily forecast", "fresh_forecast",
     "Kumo Tabular (10k context rows)", "LightGBM (global, L1)", "Mean of last 7 days", "wape_all", False),
    ("fr_kf", GROUP2, "FreshRetailNet-50K", "7-day forecast, hourly history only", "fresh_kumo_forecast",
     "Kumo Forecast (+ stock-status history)", ("fresh_forecast", "LightGBM (global, L1)"),
     ("fresh_forecast", "Mean of last 7 days"), "wape_all", False),
    ("fr_censor", GROUP2, "FreshRetailNet-50K", "Stockout-censored demand recovery", "fresh_censor",
     "Kumo Tabular", "LightGBM", "Hourly-profile scaling", "wape_block", False),
]
METRIC_NAME = {"auroc": "AUROC", "mae": "MAE", "wape": "WAPE", "wape_all": "WAPE", "wape_block": "WAPE (masked block)",
               "map@12": "MAP@12"}


def get(file, model, metric):
    if isinstance(model, tuple):
        file, model = model
    try:
        ms = R[file]["models"]
        if model not in ms:
            model = next((m for m in ms if m.startswith(model)), model)
        return ms[model][metric]
    except (KeyError, TypeError):
        return None


def task_rows():
    rows = []
    for t in TASKS:
        tid, grp, ds, uc, f, km, lg, sb, met, hib = t
        if f not in R:
            continue
        k, l, s = get(f, km, met), get(f, lg, met), get(f, sb, met)
        if k is None:
            continue
        if met == "auroc" and s is None:
            s = 0.5
        rows.append(dict(id=tid, group=grp, ds=ds, uc=uc, file=f, km=km, k=k, l=l, s=s, met=met, hib=hib,
                         lname=lg[1] if isinstance(lg, tuple) else lg, sname=(sb[1] if isinstance(sb, tuple) else sb) or "random (0.5)"))
    return rows


def gain(r):
    """Kumo relative to LightGBM: 0 = parity, +0.1 = 10% better, -0.1 = 10% worse.
    AUROC is compared on lift above random (AUROC - 0.5); error metrics on the error ratio."""
    if r["l"] is None or r["k"] is None:
        return None
    if r["met"] == "auroc":
        return (r["k"] - 0.5) / (r["l"] - 0.5) - 1
    if r["hib"]:
        return r["k"] / r["l"] - 1
    return r["l"] / r["k"] - 1


def f3(x):
    return "–" if x is None else (f"{x:.3f}" if abs(x) < 100 else f"{x:,.0f}")


def mb(b):
    return f"{b / 1e6:.1f}"


# ---------------------------------------------------------------- figures


def fig_scoreboard(rows):
    rr = [r for r in rows if gain(r) is not None]
    rr.sort(key=lambda r: (r["group"] != GROUP1, -gain(r)))
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(rr) + 1.4))
    y = np.arange(len(rr))
    g = [100 * max(min(gain(r), 0.6), -0.8) for r in rr]
    col = ["#76b900" if r["group"] == GROUP1 else "#1f77b4" for r in rr]
    ax.barh(y, g, color=col)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y, [f"{r['ds'].split(' (')[0]}: {r['uc']}" for r in rr], fontsize=8)
    ax.invert_yaxis()
    for i, r in enumerate(rr):
        ax.text(g[i] + (1 if g[i] >= 0 else -1), i, f"{100 * gain(r):+.0f}%", va="center",
                ha="left" if g[i] >= 0 else "right", fontsize=7)
    ax.set_xlabel("Kumo vs tuned LightGBM (%): right of 0 = Kumo better\nAUROC compared on lift above random; WAPE/MAE on error ratio; bars clipped at -80%")
    ax.set_title("Kumo vs LightGBM per task\ngreen: relational & behavioral, blue: demand & pricing", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_scoreboard.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_auroc(rows):
    rr = [r for r in rows if r["met"] == "auroc"]
    fig, ax = plt.subplots(figsize=(13, 4.2))
    x = np.arange(len(rr))
    w = 0.27
    ax.bar(x - w, [r["k"] for r in rr], w, label="Kumo Relational", color="#76b900")
    ax.bar(x, [r["l"] or 0 for r in rr], w, label="LightGBM (engineered features)", color="#555")
    ax.bar(x + w, [r["s"] for r in rr], w, label="Simple baseline", color="#bbb")
    for i, r in enumerate(rr):
        pub = R.get(r["file"], {}).get("published_full_test", {}).get("RDL (GNN)")
        if pub:
            ax.plot([i - 1.5 * w, i + 1.5 * w], [pub / 100] * 2, color="#d62728", lw=1.5)
    ax.plot([], [], color="#d62728", label="Published RDL GNN (full test set)")
    ax.set_xticks(x, [f"{r['ds'].replace('RelBench ', '').split(' (')[0]}\n{r['uc']}" for r in rr], fontsize=7)
    ax.set_ylim(0.45, 0.9)
    ax.set_ylabel("AUROC (10,000 held-out rows)")
    ax.legend(fontsize=7, ncol=4, loc="upper left")
    ax.set_title("Classification tasks: churn, propensity, negative reviews, clicks", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_auroc.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def manifests():
    out = []
    for f, d in sorted(R.items()):
        for name, m in d.get("manifests", {}).items():
            if "bytes_per_call_max" in m:
                out.append((f, name, m))
    return out


def fig_payload():
    ms = manifests()
    fig, ax = plt.subplots(figsize=(10, 0.32 * len(ms) + 1.2))
    y = np.arange(len(ms))
    v = [m["bytes_per_call_max"] / 1e6 for _, _, m in ms]
    col = ["#76b900" if "relational" in m["model"].lower() else "#1f77b4" for _, _, m in ms]
    ax.barh(y, v, color=col)
    ax.axvline(31.46, color="#d62728", ls="--")
    ax.text(31.0, -0.6, "30 MB request cap", color="#d62728", ha="right", fontsize=8)
    ax.set_yticks(y, [f"{f.replace('relbench_', '')}: {n}" for f, n, _ in ms], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Largest single request (MB of JSON)  —  green: Kumo Relational, blue: Kumo Tabular")
    ax.set_title("How much was sent with each prediction call", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_payload.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_ctx():
    d = R.get("relbench_rel-hm_user-churn")
    if not d:
        return
    pts = sorted((int(k.split("=")[1].rstrip(")")), v["auroc"], v["auroc_ci"]) for k, v in d["models"].items() if "ctx=" in k)
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[[p[1] - p[2][0] for p in pts], [p[2][1] - p[1] for p in pts]],
                marker="o", color="#76b900", label="Kumo Relational (95% CI)")
    ax.axhline(d["models"]["LightGBM + RFM features"]["auroc"], color="#555", ls="--", label="LightGBM, 300k training rows")
    ax.axhline(0.6988, color="#d62728", ls=":", label="Published RDL GNN (full test)")
    ax.set_xscale("log")
    ax.set_xlabel("Labeled examples sent in context")
    ax.set_ylabel("AUROC")
    ax.set_title("rel-hm customer churn: more context did not help", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_context_size.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_demand():
    panels = [("Dominick's OJ: next-week units", "dominicks_demand", "wape", {}),
              ("Dominick's OJ: 12-week forecast", "dominicks_horizon", "wape", {"dominicks_kumo_forecast": None}),
              ("FreshRetailNet: 7-day forecast", "fresh_forecast", "wape_all", {"fresh_kumo_forecast": None}),
              ("FreshRetailNet: stockout recovery", "fresh_censor", "wape_block", {})]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    for ax, (title, f, met, extra) in zip(axes, panels):
        items = [(k, v[met]) for k, v in R.get(f, {}).get("models", {}).items() if met in v]
        if f == "dominicks_demand" and "dominicks_relational" in R:
            items += [(k, v["wape"]) for k, v in R["dominicks_relational"]["models"].items()]
        for ef in extra:
            items += [(k, v[met]) for k, v in R.get(ef, {}).get("models", {}).items() if met in v]
        items = [(k, v) for k, v in items if not k.startswith("Observed")]
        items.sort(key=lambda kv: kv[1])
        col = ["#76b900" if "Kumo" in k else "#555" if "LightGBM" in k or "Log-log" in k else "#bbb" for k, _ in items]
        ax.barh(range(len(items)), [v for _, v in items], color=col)
        ax.set_yticks(range(len(items)), [k.replace(" (", "\n(") for k, _ in items], fontsize=6.5)
        ax.invert_yaxis()
        for i, (_, v) in enumerate(items):
            ax.text(v, i, f" {v:.2f}", va="center", fontsize=7)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("WAPE (lower is better)", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig5_demand.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_elasticity():
    d = R.get("dominicks_elasticity")
    if not d:
        return
    models = list(d["by_model"])
    brands = sorted(d["by_model"][models[0]]["median_by_brand"])
    fig, ax = plt.subplots(figsize=(7, 3.6))
    w = 0.8 / len(models)
    colors = {"Kumo Tabular": "#76b900", "LightGBM": "#555", "Log-log ridge": "#bbb"}
    for i, m in enumerate(models):
        ax.bar(np.arange(len(brands)) + i * w, [d["by_model"][m]["median_by_brand"][b] for b in brands], w,
               label=m, color=colors.get(m))
    ax.axhspan(-4, -2, color="#ffdd99", alpha=0.4, label="Typical published range for this category")
    ax.set_xticks(np.arange(len(brands)) + w, brands, fontsize=8)
    ax.set_ylabel("Median own-price elasticity")
    ax.legend(fontsize=7)
    ax.set_title("Dominick's OJ: price elasticity from re-scoring at ±10% price", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig6_elasticity.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_recs():
    d = R.get("relhm_recs")
    if not d:
        return
    items = sorted(d["models"].items(), key=lambda kv: -kv[1]["map@12"])
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    ax.barh(range(len(items)), [v["map@12"] for _, v in items],
            color=["#76b900" if "Kumo" in k else "#555" if "LightGBM" in k else "#bbb" for k, _ in items])
    ax.set_yticks(range(len(items)), [k for k, _ in items], fontsize=7)
    ax.invert_yaxis()
    for i, (_, v) in enumerate(items):
        ax.text(v["map@12"], i, f" {v['map@12']:.3f}", va="center", fontsize=7)
    ax.set_xlabel("MAP@12 (200 customers, week of 2020-09-14)")
    ax.set_title("rel-hm: top-12 recommendations", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig7_recs.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- tables


def results_table(rows, group):
    out = ["| Dataset | Use case | Metric | Kumo | LightGBM | Simple baseline | Kumo vs LightGBM |",
           "|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["group"] != group:
            continue
        arrow = "↑" if r["hib"] else "↓"
        g = gain(r)
        out.append(f"| {r['ds']} | {r['uc']} | {METRIC_NAME[r['met']]} {arrow} | **{f3(r['k'])}** | {f3(r['l'])} | "
                   f"{f3(r['s'])} ({r['sname']}) | {'–' if g is None else f'{100 * g:+.0f}%'} |")
    return "\n".join(out)


def request_table():
    out = ["| Result file | Model / variant | Endpoint | Labeled examples in context | Rows scored | Calls | Largest call | Linked-table rows in first call (context + query) |",
           "|---|---|---|---|---|---|---|---|"]
    for f, name, m in manifests():
        ep = "kumo-relational" if "relational" in m["endpoint"] else "kumo-tabular"
        if "first_call" in m:
            fc = m["first_call"]
            linked = {t: fc["context_rows"].get(t, 0) + fc["predict_rows"].get(t, 0) for t in fc["context_rows"] if t != "instance_table"}
            ls = ", ".join(f"{t} {n:,}" for t, n in linked.items())
        else:
            ls = f"{m.get('n_feature_columns', '?')} feature columns, flat table"
        lab = m.get("labeled_examples", m.get("context_rows"))
        out.append(f"| {f} | {name} | {ep} | {lab:,} | {m.get('rows_scored', 0):,} | {m['n_calls']} | "
                   f"{mb(m['bytes_per_call_max'])} MB | {ls} |")
    return "\n".join(out)


def size_table():
    out = ["| Dataset | Full source | Subset used here |", "|---|---|---|"]

    def rb(ds, f):
        d = R.get(f, {}).get("dataset_profile")
        if not d:
            return
        src = ", ".join(f"{t['table']} {t.get('rows_in_source', t['rows']):,} rows" for t in d["tables"])
        sp = R[f]["split"]
        out.append(f"| {ds} | {src} | all tables as context graph; {sp['test_sample_rows']:,} of {sp['test_rows']:,} test rows scored; "
                   f"columns dropped: {', '.join(c for v in d['columns_dropped'].values() for c in v) or 'none'} |")

    rb("RelBench rel-hm (H&M)", "relbench_rel-hm_user-churn")
    rb("RelBench rel-amazon", "relbench_rel-amazon_user-churn")
    if "ar23_dataset" in R:
        d = R["ar23_dataset"]["dataset_profile"]
        out.append(f"| Amazon Reviews 2023 | 571M reviews across 33 categories; All_Beauty: {d['reviews_jsonl']['rows']:,} reviews, "
                   f"{d['meta']['rows']:,} products, {d['users']:,} users | All_Beauty in full; 3,000 labeled examples, 10,000 scored rows per task |")
    if "synerise_dataset" in R:
        d = R["synerise_dataset"]["dataset_profile"]
        ev = d["events"]
        out.append(f"| Synerise RecSys 2025 | {d['clients_total_relevant']:,} relevant clients; " +
                   ", ".join(f"{k} {v['rows']:,}" for k, v in ev.items()) +
                   f"; {d['products_total']:,} products | {d['clients_sampled']:,} sampled clients: " +
                   ", ".join(f"{k} {v['rows_sampled_clients']:,}" for k, v in ev.items() if "rows_sampled_clients" in v) +
                   " (page visits, search queries left out) |")
    if "taobao_dataset" in R:
        d = R["taobao_dataset"]["dataset_profile"]
        out.append(f"| Taobao-MM | {d['train_samples_rows']:,} train + {d['test_samples_rows']:,} test impressions, 8.79M users, 35.4M items "
                   f"(139 GB incl. behaviour sequences and embeddings) | {d['users_sampled']:,} test users: {d['impressions_sampled']['rows']:,} "
                   f"impressions, {d['history_rows']['rows']:,} history rows, {d['items']['rows']:,} items |")
    if "dominicks_dataset" in R:
        d = R["dominicks_dataset"]["dataset_profile"]
        t, s = d["tables"][0], d["subset"]
        out.append(f"| Dominick's (refrigerated orange juice file) | {t['rows']:,} store-UPC-weeks, {t['stores']} stores, {t['upcs']} UPCs, "
                   f"weeks 1–399 (1989–1997) | {s['rows']:,} rows: {s['upcs']} OJ UPCs × {s['stores']} stores ({s['series']:,} series) |")
    if "fresh_dataset" in R:
        d = R["fresh_dataset"]["dataset_profile"]
        s = d["subset"]
        out.append(f"| FreshRetailNet-50K | {d['tables'][0]['rows']:,} store-product-days ({d['tables'][0]['series']:,} series × 90 days, "
                   f"24 hourly values each) + 7-day eval | {s['test_series']} test series, {s['train_series_for_examples']:,} series for labeled examples |")
    return "\n".join(out)


# ---------------------------------------------------------------- report


def main():
    rows = task_rows()
    by = {r["id"]: r for r in rows}
    for fn in (fig_scoreboard, fig_auroc, fig_payload, fig_ctx, fig_demand, fig_elasticity, fig_recs):
        try:
            fn(rows) if fn in (fig_scoreboard, fig_auroc) else fn()
        except Exception as e:  # noqa: BLE001
            print(f"figure {fn.__name__} failed: {e}")

    def v(tid, key="k"):
        return f3(by[tid][key]) if tid in by and by[tid][key] is not None else "n/a"

    gains = [gain(r) for r in rows if gain(r) is not None]
    n_par = sum(g >= -0.1 for g in gains)
    n_beat = sum(g > 0 for g in gains)
    n_far = sum(g < -0.5 for g in gains)
    ms = manifests()
    tot_calls = sum(m["n_calls"] for _, _, m in ms)
    tot_bytes = sum(m.get("bytes_total", m["bytes_per_call_max"] * m["n_calls"]) for _, _, m in ms)
    tot_scored = sum(m.get("rows_scored", 0) for _, _, m in ms)
    el = R.get("dominicks_elasticity", {}).get("by_model", {})
    cz = R.get("fresh_censor", {})
    rs = R.get("relhm_recs")
    recs_line = ""
    if rs:
        km = rs["models"]["Kumo Relational (pairs table)"]
        pop = rs["models"]["Popularity, last 7 days"]
        rp = rs["models"]["Repurchase, then popularity"]
        lg = next(vv for kk, vv in rs["models"].items() if kk.startswith("LightGBM"))
        recs_line = (f"- **Recommendations (pairs table):** Kumo MAP@12 {km['map@12']:.3f} vs popularity {pop['map@12']:.3f}, "
                     f"repurchase-then-popularity {rp['map@12']:.3f}, LightGBM on the same pair features {lg['map@12']:.3f}. "
                     f"Kumo beats popularity but not a simple \"rebuy what you bought recently\" rule: with only "
                     f"{rs['task']['context_pairs']:,} labeled pairs per request (the payload cap), it does not pick up that rule as sharply.")
    hm_sales_diag = ""
    try:
        import pandas as pd
        from sklearn.metrics import roc_auc_score
        p = pd.read_parquet(ROOT / "data/work/pred_rel-hm_item-sales_kumo_5000.parquet")
        hm_sales_diag = (f"Kumo's item-sales predictions still rank well — AUROC {roc_auc_score(p.y > 0, p.p):.2f} for "
                         f"\"will this article sell next week\", Spearman {p.corr(method='spearman').iloc[0, 1]:.2f} — but the "
                         f"predicted amounts collapse toward zero (median prediction {p.p.median():.4f} vs mean target {p.y.mean():.3f}).")
    except Exception:  # noqa: BLE001
        pass

    L = []
    w = L.append
    w(f"# NVIDIA Kumo on public retail datasets\n\n*Generated {date.today().isoformat()} from `results/*.json` by "
      f"`scripts/make_report.py`. All numbers are on held-out data that the models never saw labels for.*\n")
    w("## 1. Overall summary\n")
    w(f"We ran **{len(rows)} retail prediction tasks on 7 public datasets** through NVIDIA's hosted Kumo endpoints "
      f"(`nvidia/kumo-relational` and `nvidia/kumo-tabular` on build.nvidia.com) and the open Kumo Forecast model, "
      f"and compared every result against a tuned LightGBM model with hand-engineered features plus a simple baseline. "
      f"In total we made **{tot_calls} hosted prediction calls**, sent **{tot_bytes / 1e9:.2f} GB** of request JSON and scored "
      f"**{tot_scored:,} rows**.\n")
    w(f"- **Kumo was within 10% of a tuned LightGBM on {n_par} of {len(gains)} tasks and ahead on {n_beat}, with no model training**; "
      f"on {n_far} tasks it was more than 50% worse. LightGBM was trained on up to 300,000 rows with features we designed per dataset. "
      f"Kumo saw 1,000–10,000 labeled examples per request: Kumo Relational read the raw tables with no feature engineering, "
      f"while Kumo Tabular received the same engineered features as LightGBM.")
    w(f"- **Strongest fit: customer-level classification on event logs** — churn and propensity on Synerise "
      f"(AUROC {v('syn_churn')} and {v('syn_prop')}, at or above LightGBM), H&M churn ({v('hm_churn')} vs {v('hm_churn', 'l')}), "
      f"and negative-review risk on Amazon 2023 ({v('ar23_neg')} vs {v('ar23_neg', 'l')}). These are exactly the "
      f"\"which customers should we act on\" questions retail CRM teams ask.")
    w(f"- **Tabular demand with engineered lags is close to LightGBM**: Dominick's next-week units WAPE {v('dom_demand')} vs "
      f"{v('dom_demand', 'l')}, FreshRetailNet 7-day forecast {v('fr_fc')} vs {v('fr_fc', 'l')}, and Kumo Tabular was the best "
      f"model for recovering stockout-censored demand ({v('fr_censor')} vs {v('fr_censor', 'l')}).")
    w(f"- **Weak spots: zero-heavy regression and long-horizon promo forecasting.** On sales, LTV and review-volume targets "
      f"where most entities are 0, the hosted model returns the median of its predicted distribution, which sits near 0, "
      f"so MAE barely beats a constant (H&M article sales {v('hm_sales')} vs median {v('hm_sales', 's')}; LightGBM {v('hm_sales', 'l')}). "
      f"For 12-week Dominick's forecasts, Kumo Tabular ({v('dom_h12')}) and history-only Kumo Forecast ({v('dom_kf')}) trail LightGBM ({v('dom_h12', 'l')}), "
      f"because promotions drive most of the volume.")
    w(f"- **Price elasticity looks economically sensible**: re-scoring held-out rows at ±10% price gives a median own-price elasticity "
      f"of {el.get('Kumo Tabular', {}).get('median_elasticity', float('nan')):.2f} for Kumo Tabular and "
      f"{el.get('LightGBM', {}).get('median_elasticity', float('nan')):.2f} for LightGBM, with only "
      f"{100 * el.get('Kumo Tabular', {}).get('share_wrong_sign', 0):.0f}% of rows having the wrong sign.")
    if recs_line:
        w(recs_line)
    w("- **Operationally**, the hosted endpoints are fast (seconds per call) but capped at 30 MB per request, one request at a time, "
      "with the context resent on every call. That limits context to roughly 1,000–5,000 labeled examples, depending on how much "
      "linked history each example pulls in.\n")
    w("![Scoreboard](figures/fig1_scoreboard.png)\n")
    w("## 2. The datasets in detail\n")
    w("This section explains, dataset by dataset, what the data is, which questions were asked, what was used or left out "
      "(and whether that applied to Kumo, LightGBM or both), and exactly what each model was given. The table below is the "
      "overview; the subsections that follow give the detail. How each LightGBM model was built is documented in `BASELINES.md`.\n")
    w("**At a glance: full dataset vs what was used**\n")
    w(size_table() + "\n")
    w((ROOT / "scripts" / "report_datasets.md").read_text().strip() + "\n")
    w("---\n")
    w("### 2.8 All results at a glance\n")
    w("**Relational and behavioral datasets**\n")
    w(results_table(rows, GROUP1) + "\n")
    w("![AUROC](figures/fig2_auroc.png)\n")
    w("**Demand and pricing datasets**\n")
    w(results_table(rows, GROUP2) + "\n")
    w("![Demand](figures/fig5_demand.png)\n")
    if el:
        w("![Elasticity](figures/fig6_elasticity.png)\n")
        w("Price sensitivity was measured by re-scoring 1,500 held-out store-weeks at 0.9×, 1.0× and 1.1× the posted price. "
          "The classic log-log economics model gives about −5.5, which is inflated because promotions coincide with deep price cuts; "
          "the Kumo and LightGBM estimates (about −1.6 to −1.8) are in the more plausible range.\n")
    if rs:
        w("![Recommendations](figures/fig7_recs.png)\n")

    w("## 3. What this means for retail customers\n")
    w("- **Start with customer-level churn, win-back and propensity.** On event logs (orders, carts, visits), Kumo Relational "
      "matched or beat a tuned gradient-boosting model with no feature pipeline, training job or model registry. A retailer can "
      "point it at existing order and cart tables, supply a few thousand labeled examples from last month, and score this month's "
      "customers in minutes.")
    w("- **Use it as a fast baseline and a feature-engineering check.** Where a mature LightGBM pipeline already exists, it was "
      "usually a few AUROC points ahead. Kumo is most valuable for the long tail of questions no team has built features for, such as "
      "new categories, new regions or one-off campaigns, and for validating that a hand-built model is not missing signal.")
    w("- **Demand planning: good for short-horizon what-if questions, not yet a replacement for the promo-aware forecaster.** "
      "Kumo Tabular gave sensible price elasticities and the best stockout-corrected demand estimates, which are useful for markdown, "
      "price-test and replenishment questions. For multi-week forecasts driven by a promo calendar, keep the supervised model, or "
      "feed the planned promotions to Kumo Tabular as features (Kumo Forecast ignores future covariates).")
    if rs:
        w("- **Recommendations: keep candidate generation and business rules, use Kumo as a re-ranker only after testing it.** "
          "Because the hosted model scores one customer-article pair per row, ranking needs a candidate list, and a plain "
          "repurchase rule beat it on H&M fashion data. Kumo does better on \"will this customer buy in this category\" "
          "propensity questions than on exact-item ranking.")
    w("- **Avoid the median trap on zero-heavy targets.** For revenue, LTV or units where most customers or items are 0, the hosted "
      "endpoint returns a median that is near 0. Rank by Kumo's score and calibrate amounts separately, or reframe the question "
      "as \"will they buy / sell\" (classification), where Kumo did well.")
    w("- **Plan for the payload cap.** Each call can carry about 30 MB. Larger graphs fit if you cap neighbor fan-out (we used "
      "16–48 linked rows per hop), keep text out (Kumo Relational ignores free-text columns), and batch the rows you score. The "
      "hosted service handles one request at a time per key, so nightly scoring of millions of customers needs either "
      "batching over hours or a self-hosted NIM.")
    w("- **Data readiness matters more than model choice.** Clean keys, timestamps, and categorical columns typed as categorical "
      "(not text) were the difference between a working and a silently degraded request.\n")

    w("## 4. How Kumo was used\n")
    w("Kumo models are **foundation models that learn in context**: each request carries labeled examples and the rows to score, "
      "and the model infers the pattern at prediction time. Nothing is trained or stored server-side, and the 'context window' is "
      "the set of labeled examples plus the linked rows sampled around each of them.\n")
    w("```mermaid\nflowchart LR\n  A[Your tables: customers, orders, products, events] --> B[sdm_client on our machine:<br/>time-correct graph sampling,<br/>k neighbors per hop]\n"
      "  L[Labeled examples:<br/>entity, anchor time, target] --> B\n  Q[Rows to score:<br/>entity, anchor time] --> B\n"
      "  B -->|JSON request up to 30 MB:<br/>context subgraphs + query subgraphs| C[build.nvidia.com<br/>nvidia/kumo-relational]\n"
      "  C -->|probability or quantiles per row| D[Predictions]\n"
      "  F[Flat feature table<br/>up to 10k labeled rows] -->|JSON request| E[build.nvidia.com<br/>nvidia/kumo-tabular] --> D\n"
      "  H[Series history<br/>512 steps] --> G[Kumo Forecast<br/>local CPU, open weights] --> D\n```\n")
    w("| Model | Where it ran | Endpoint | Context window used here | Used for |\n|---|---|---|---|---|")
    w("| **Kumo Relational** (release 1.0.0, about 31M parameters) | NVIDIA-hosted NIM | `https://ai.api.nvidia.com/v1/structured-data/nvidia/kumo-relational/predictions` | "
      "1,000–5,000 labeled entities per request, each with a time-correct sampled subgraph (2 hops; capped at 16–48 neighbors per hop where needed); query rows batched 2,000–8,000 per call with the context resent each time | "
      "churn, LTV, sales, propensity, negative reviews, clicks, recommendations (pairs table), Dominick's on raw tables |")
    w("| **Kumo Tabular** | NVIDIA-hosted NIM | `https://ai.api.nvidia.com/v1/structured-data/nvidia/kumo-tabular/predictions` | "
      "10,000 labeled rows × 20–30 engineered columns (one flat table, no joins) | Dominick's demand/elasticity/12-week, FreshRetailNet forecast and censored demand |")
    w("| **Kumo Forecast** | Locally on CPU with the open weights (not offered on build.nvidia.com) | none | 512 past steps per series (NaN left-padding for shorter histories), "
      "predicting 168 hours (FreshRetailNet) or 12 weeks (Dominick's); one series per call, about 0.7–2.4 s per series on 4 CPU threads | history-only forecasts |\n")
    w("**Why these context sizes?** The hosted relational endpoint rejects requests over 31,457,280 bytes. A labeled H&M customer "
      "brings about 20 transactions and articles with it, so 5,000 examples plus 4,000 query rows is about 25 MB. Our client "
      "halves the query batch automatically on a 413 error. More context did not help on H&M churn (1,000, 2,500 and 5,000 "
      "examples all scored 0.66–0.67), which suggests the model saturates early on this task.\n")
    w("![Context size](figures/fig4_context_size.png)\n")
    w("### Data sent with each prediction call\n")
    w(f"Totals: {tot_calls} calls, {tot_bytes / 1e9:.2f} GB, {tot_scored:,} rows scored. 'Linked-table rows' counts the rows of "
      "related tables that the client sampled and shipped with the first call, for both the labeled context and the query batch.\n")
    w(request_table() + "\n")
    w("![Payload](figures/fig3_payload.png)\n")

    w("## 5. Method details\n")
    w("- **No leakage by construction.** Every relational table has a time column, and the client only samples rows before each "
      "example's anchor time. Where a row's own value would otherwise be visible (Dominick's weekly sales, Amazon ratings), "
      "it is published with a `known_at` delay. Context examples are always from an earlier period than the scored rows, and "
      "for Taobao they come from a disjoint user group.")
    w("- **Baselines.** LightGBM uses time-correct RFM-style aggregates (counts, sums and means over 7/30/90/365 days, recency, tenure) "
      "plus entity attributes, trained on up to 300k rows from several earlier anchor dates. Regression uses an L1 objective. "
      "Simple baselines are a constant median, recency, persistence, the past click rate, or seasonal naive. On Synerise and Taobao we "
      "also trained LightGBM on the same 3,000 rows that Kumo saw. The full input list, training data and settings of every "
      "LightGBM model are documented in `BASELINES.md`.")
    w("- **Sampling.** 10,000 held-out rows per task (seed 0), with 95% bootstrap intervals in `results/*.json`. RelBench numbers "
      "are on a 10k sample of the official test split, so compare published full-test numbers with care.")
    w("- **Hosted-endpoint behavior we observed:** `inference_config` overrides (ensembles, mean output) are rejected; regression "
      "returns the median and deciles; free-text columns are silently skipped (we re-typed store names as categorical); "
      "classification must be named `binary_classification`; transient transport errors were retried with backoff.\n")

    w("## 6. Suitability ranking (for Kumo, from these runs)\n")
    rank = sorted({r["ds"] for r in rows}, key=lambda d: -np.mean([gain(r) for r in rows if r["ds"] == d and gain(r) is not None] or [0]))
    w("| Rank | Dataset | Mean Kumo vs LightGBM | Best use case for Kumo |\n|---|---|---|---|")
    for i, d in enumerate(rank, 1):
        rr = [r for r in rows if r["ds"] == d and gain(r) is not None]
        if not rr:
            continue
        best = max(rr, key=gain)
        w(f"| {i} | {d} | {100 * np.mean([gain(r) for r in rr]):+.0f}% | {best['uc']} ({100 * gain(best):+.0f}%) |")
    w("\n*Raw per-model metrics, confidence intervals and full request manifests: `results/*.json`. Code: `scripts/`.*")
    (ROOT / "REPORT.md").write_text("\n".join(L) + "\n")
    print(f"REPORT.md written: {len(rows)} tasks, {len(list(FIG.glob('*.png')))} figures")


if __name__ == "__main__":
    main()
