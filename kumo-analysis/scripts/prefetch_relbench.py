"""Pre-download the client's pinned RelBench parquet files (sha-checked) into data/raw/sdm-relbench."""

import sys
from pathlib import Path

from sdm_client._relbench import _HUB, _catalog, _fetch, _relative

CACHE = Path(__file__).resolve().parents[1] / "data" / "raw" / "sdm-relbench"

if __name__ == "__main__":
    registry, _ = _catalog()
    for dataset in sys.argv[1:]:
        entry = registry["datasets"][dataset]
        repo = entry["repository"]
        rev = registry["revisions"][repo]
        for table, spec in entry["tables"].items():
            rel = _relative(repo, rev, dataset, table)
            _fetch(CACHE / rel, f"{_HUB}/{repo}/resolve/{rev}/{dataset}/db/{table}.parquet", spec["sha256"], False)
            print(dataset, table, "ok", flush=True)
