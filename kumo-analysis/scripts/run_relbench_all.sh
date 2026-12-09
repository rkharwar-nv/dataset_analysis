#!/usr/bin/env bash
# Runs every RelBench experiment sequentially. Reads BUILD_NVIDIA_API_KEY from ~/.env.
set -u
source ~/.env
cd "$(dirname "$0")"
python exp_relbench.py rel-hm user-churn --ctx-sizes 1000,2500,5000
python exp_relbench.py rel-hm item-sales --ctx-sizes 1000,5000
while pgrep -f prefetch_relbench.py > /dev/null; do sleep 30; done
python exp_relbench.py rel-amazon user-churn --ctx-sizes 5000
python exp_relbench.py rel-amazon user-ltv --ctx-sizes 5000
python exp_relbench.py rel-amazon item-churn --ctx-sizes 5000
python exp_relbench.py rel-amazon item-ltv --ctx-sizes 5000
