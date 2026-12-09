"""Download the Hugging Face-hosted datasets used in the analysis (small files only).

Large files (rel-amazon review.parquet, Taobao-MM user features) are read remotely
with column / row-group pruning in their own experiment scripts.
"""

from pathlib import Path

from huggingface_hub import hf_hub_download

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

FILES = {
    "Dingdong-Inc/FreshRetailNet-50K": ["data/train.parquet", "data/eval.parquet"],
    "stanford-star/relbench-v1": [
        "rel-amazon/db/customer.parquet",
        *[f"rel-amazon/tasks/{t}/{s}.parquet" for t in ["user-churn", "user-ltv", "item-churn", "item-ltv"] for s in ["train", "val", "test"]],
        "rel-hm/db/article.parquet",
        "rel-hm/db/customer.parquet",
        "rel-hm/db/transactions.parquet",
        *[f"rel-hm/tasks/{t}/{s}.parquet" for t in ["user-churn", "item-sales"] for s in ["train", "val", "test"]],
    ],
    "McAuley-Lab/Amazon-Reviews-2023": [
        "raw/review_categories/All_Beauty.jsonl",
        "raw_meta_All_Beauty/full-00000-of-00001.parquet",
    ],
    "TaoBao-MM/Taobao-MM": [
        "README.md",
        "raw/item_features.parquet",
        "raw/train_samples.parquet",
        "raw/test_samples.parquet",
    ],
}

if __name__ == "__main__":
    for repo, files in FILES.items():
        for f in files:
            p = hf_hub_download(repo, f, repo_type="dataset", local_dir=RAW / repo.split("/")[1])
            print(repo, f, "->", p, flush=True)
