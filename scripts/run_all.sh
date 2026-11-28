#!/usr/bin/env bash
# Reproduces every number in the README (~6 min on a laptop).
set -euo pipefail
pixfraud pipeline --seed 7                              # main run, saves serving artifacts
pixfraud pipeline --seed 8 --no-save
pixfraud pipeline --seed 9 --no-save
pixfraud pipeline --seed 7 --aged-before 0 --no-save    # ablation: drift to unseen tactics
pixfraud benchmark                                      # real data (ULB)
pixfraud serve-bench --n 3000
python scripts/summarize.py
