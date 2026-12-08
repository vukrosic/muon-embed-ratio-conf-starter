#!/bin/sh
# Main protocol: grid.jsonl (12 runs of about 7 s each on a laptop CPU: sweeps of Figure 1, each loss checked against grid.jsonl).
set -e
cd "$(dirname "$0")"
[ -d data/fineweb_v1024 ] || python3 -I testbed/prepare_data.py --vocab 1024
rm -f runs/repro.jsonl
python3 analysis/run_grid.py grid.jsonl runs/repro.jsonl
python3 analysis/check_repro.py grid.jsonl runs/repro.jsonl
