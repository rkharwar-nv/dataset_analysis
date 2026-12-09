"""Compare a re-run's results/*.json against the published copy, metric by metric.

usage: python scripts/compare_results.py results_published results
"""

import json
import sys
from pathlib import Path

METRICS = ("auroc", "wape", "wape_all", "mae", "rmse", "spearman", "map@12", "recall@12")


def flatten(models: dict) -> dict:
    out = {}
    for model, scores in models.items():
        if isinstance(scores, dict):
            for k, v in scores.items():
                if k in METRICS and isinstance(v, (int, float)):
                    out[(model, k)] = v
    return out


def main(old_dir: str, new_dir: str) -> None:
    old_dir, new_dir = Path(old_dir), Path(new_dir)
    print(f"{'file':34} {'model':52} {'metric':9} {'published':>10} {'re-run':>10} {'diff':>8}")
    for f in sorted(old_dir.glob("*.json")):
        new = new_dir / f.name
        if not new.exists():
            print(f"{f.stem:34} (not re-run)")
            continue
        a = flatten(json.loads(f.read_text()).get("models", {}))
        b = flatten(json.loads(new.read_text()).get("models", {}))
        for key in sorted(a):
            if key in b:
                print(f"{f.stem:34} {key[0][:52]:52} {key[1]:9} {a[key]:10.4f} {b[key]:10.4f} {b[key] - a[key]:+8.4f}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
