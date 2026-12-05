#!/bin/bash
# Mass-flow-variant campaigns (make_mdot_variants.py), run as a systemd user
# unit (not bound by the agent's background-task limit). ax_batch.py resumes
# from results/<case>.jsonl, so re-launching continues where it stopped:
#   systemd-run --user --unit=accelfoam-mdot bash run_mdot.sh
cd "$(dirname "$0")"
source /usr/lib/openfoam/openfoam2406/etc/bashrc >/dev/null 2>&1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
FILTER="FutureWarning\|warnings.warn\|INFO\|NumericalWarning\|DeprecationWarning\|ax = AxClient\|WARNING"
for c in case125_r05_mtpl nominal_r05_m0.091 nominal_r05_m0.3 nominal_r05_m3.47; do
    echo "=== $c start $(date)" >> results/$c.campaign.log
    taskset -c 8 ../../../.venv/bin/python ax_batch.py data/$c --out results/$c.jsonl \
        --cores 0-7 --panel panel_ax.json --noise 6 --sobol 7 --bo 49 --timeout 7200 2>&1 \
      | grep --line-buffered -v "$FILTER" >> results/$c.campaign.log
    echo "=== $c end $(date) rc=${PIPESTATUS[0]}" >> results/$c.campaign.log
done
touch results/MDOT_DONE
