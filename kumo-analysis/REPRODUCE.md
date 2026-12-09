# Reproducing the results

This takes about 1.5–2 hours of compute after the downloads, on a 4-core, 16 GB RAM, CPU-only Linux machine (the one used here). You need:

- an NVIDIA API key from [build.nvidia.com](https://build.nvidia.com), for the hosted Kumo Relational and Kumo Tabular models;
- about 15 GB of free disk for the data.

## 1. Set up the two Python environments

Kumo Forecast runs locally from a different NVIDIA package that needs PyTorch, so it has its own environment.

```bash
# Main environment: every script except the two *_forecast.py scripts
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Kumo Forecast environment
python3.11 -m venv .venv-forecast
.venv-forecast/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.0
.venv-forecast/bin/pip install -r requirements-forecast.txt
```

`requirements.txt` and `requirements-forecast.txt` pin the exact versions used for the published results. That includes NVIDIA's [`structured-data-models-client`](https://github.com/NVIDIA/structured-data-models-client) 2.0.0 and [`structured-data-models`](https://github.com/NVIDIA/structured-data-models) at commit `b780fc9`.

## 2. Set the API key

```bash
export BUILD_NVIDIA_API_KEY=...   # your own key; never commit it
```

The scripts read only this environment variable. `run_all.py` uses it when it is set. Otherwise it looks for a line `export BUILD_NVIDIA_API_KEY=...` in `~/.env`.

## 3. Download the data

Accept each dataset's terms first. Licenses are listed in the [top-level README](../README.md).

```bash
.venv/bin/python scripts/download_hf.py                           # FreshRetailNet-50K, RelBench tasks, Amazon Reviews 2023 (All_Beauty), Taobao-MM
.venv/bin/python scripts/prefetch_relbench.py rel-hm rel-amazon   # RelBench database tables, checksum-verified by NVIDIA's client
bash scripts/fetch_manual_data.sh                                 # Dominick's orange juice and Synerise, with checksums
```

The Hugging Face downloads are pinned to the exact dataset versions used. Expected layout afterwards:

```
data/raw/
  FreshRetailNet-50K/data/{train,eval}.parquet
  relbench-v1/rel-{hm,amazon}/...          tasks (train/val/test) and small tables
  sdm-relbench/...                         RelBench database tables (incl. rel-amazon reviews)
  Amazon-Reviews-2023/raw/review_categories/All_Beauty.jsonl
  Amazon-Reviews-2023/raw_meta_All_Beauty/full-00000-of-00001.parquet
  Taobao-MM/raw/{train_samples,test_samples,item_features}.parquet
  dominicks/{wrfj.csv,upcrfj.txt,demo.dta}
  synerise/{input/*.parquet,input/relevant_clients.npy,target/*,product_properties.parquet}
```

Working subsets and predictions are written to `data/work/` as the experiments run.

## 4. Move the published results aside

Every experiment skips itself when `results/<name>.json` already says it is complete. Move the published files out of the way first, so they are re-run and can be compared afterwards:

```bash
mv results results_published
```

## 5. Run the experiments

Run everything in order with the queue runner. It resumes where it left off if interrupted.

```bash
export KUMO_FORECAST_PYTHON=$PWD/.venv-forecast/bin/python
.venv/bin/python scripts/run_all.py
```

Progress is written to `results/STATUS.md` and logs to `results/logs/`. The order is set in `scripts/steps.txt`, and matters in one place: `dominicks_kumo_forecast` needs the 12-week test rows written by `dominicks_all`.

You can also run single experiments from inside `scripts/`:

| Experiment | Command (from `scripts/`) | Time | Peak RAM |
|---|---|---|---|
| H&M churn (Kumo at 3 context sizes, then LightGBM) | `python exp_relbench.py rel-hm user-churn --part kumo --ctx-sizes 1000,2500,5000` then `--part baseline` | 6 min | 2 GB |
| H&M article sales | `python exp_relbench.py rel-hm item-sales --part kumo --ctx-sizes 1000,5000` then `--part baseline` | 2 min | 2.4 GB |
| Amazon books (4 questions) | `python exp_relbench.py rel-amazon <user-churn / user-ltv / item-churn / item-ltv> --part kumo` then `--part baseline` | 15 min | 3.2 GB |
| H&M recommendations | `python exp_recs.py` | 2 min | 4.8 GB |
| Amazon Reviews 2023 beauty | `python exp_ar23.py all` | 11 min | 2.9 GB |
| Synerise | `python exp_synerise.py all` | 2 min | 0.7 GB |
| Taobao-MM | `python exp_taobao.py all` | 5 min | 6.2 GB |
| Dominick's (demand, raw tables, elasticity, 12 weeks) | `python exp_dominicks.py all` | 2 min | 2.4 GB |
| Dominick's Kumo Forecast | `$KUMO_FORECAST_PYTHON exp_dominicks_forecast.py` | 5 min | 2.2 GB |
| FreshRetailNet (forecast, shelf recovery) | `python exp_fresh.py all` | 2 min | 7.5 GB |
| FreshRetailNet Kumo Forecast | `$KUMO_FORECAST_PYTHON exp_fresh_forecast.py` | 43 min | 2.9 GB |

Most of the time goes to hosted requests and local Kumo Forecast. The hosted service takes one request at a time, so run experiments one after another, not in parallel.

## 6. Rebuild the report and compare

```bash
.venv/bin/python scripts/make_report.py                                  # rewrites REPORT.md and figures/
.venv/bin/python scripts/compare_results.py results_published results    # published vs re-run, per model and metric
```

## What should match exactly, and what may not

- **Sampling, subsets and splits** use fixed random seeds, so the rows scored and the labeled examples sent are identical on a re-run.
- **LightGBM and the rules of thumb** should match to about 3 decimal places. LightGBM can differ very slightly across machines or thread counts.
- **Hosted Kumo** results depend on the model version served by build.nvidia.com on the day you run. If NVIDIA updates the hosted model, scores can move by a few thousandths or more. The published results were produced on 3 Dec 2026. Each result file's `manifests` records the endpoint, the number of requests and the bytes sent per request, so you can check the requests themselves were the same.
- **Kumo Forecast** runs locally from the pinned commit and should match closely.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `[skip] ... already complete` and nothing runs | Published results are still in `results/`. See step 4. |
| HTTP 413 from the hosted model | The request is over 30 MB. The helper halves the batch and retries automatically. If it keeps failing, lower the context size (`--ctx-sizes`) or the linked rows per hop (`num_neighbors` in the script). |
| HTTP 400 mentioning `inference_config` | The hosted service doesn't accept model settings. Don't pass them. |
| "the host sent a message the core cannot read" | Yes/no questions must use `binary_classification` with a true/false target. The scripts already do this. |
| A text column seems to be ignored | Kumo Relational skips free text. Columns that matter are re-typed as categorical in the scripts, for example Amazon `store`. |
| rel-amazon runs out of memory | `steps.txt` retries with `--max-history-years 4`. Use that flag directly on machines with less than 16 GB. |
| `UnicodeDecodeError` on Dominick's product list | Read with `encoding="latin1"`. The script does this. |

`scripts/run_relbench_all.sh` is an earlier runner kept for reference. Use `run_all.py` instead.
