#!/bin/bash
# Remaining family-study campaigns, run as a systemd user unit (not bound by the agent's
#   systemd-run --user --unit=accelfoam-family bash run_remaining.sh
# background-task limit). ax_batch.py resumes from results/<case>.jsonl.
cd "$(dirname "$0")"
source /usr/lib/openfoam/openfoam2406/etc/bashrc >/dev/null 2>&1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
for c in extreme_r05 case125_r05 case1_r05; do
    echo "=== $c start $(date)" >> results/$c.campaign.log
    taskset -c 8 ../../../.venv/bin/python ax_batch.py data/$c --out results/$c.jsonl \
        --cores 0-7 --panel panel_ax.json --noise 6 --sobol 7 --bo 49 2>&1 \
      | grep --line-buffered -v "FutureWarning\|warnings.warn\|INFO\|NumericalWarning\|DeprecationWarning\|ax = AxClient\|WARNING" \
      >> results/$c.campaign.log
    echo "=== $c end $(date) rc=${PIPESTATUS[0]}" >> results/$c.campaign.log
done
touch results/ALL_DONE
