#!/usr/bin/env bash
# Follow-up studies (docs/studies.md). Needs ./scripts/run_all.sh first (cached features) and, for
# the IEEE-CIS study, data/raw/ieee_cis.parquet (see README). ~1.5 h on a laptop, mostly `retrain`.
set -euo pipefail
for s in 7 8 9; do pixfraud pipeline --seed "$s" --no-drift --no-save > /dev/null; done  # control worlds
pixfraud study pu
pixfraud study retrain
pixfraud study drift
pixfraud study adaptive
pixfraud study graph
pixfraud study costs
pixfraud study ieee
