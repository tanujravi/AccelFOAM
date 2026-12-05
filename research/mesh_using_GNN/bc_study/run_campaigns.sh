#!/bin/bash
# BC-study campaigns, run as a systemd user unit (not bound by the agent's
# background-task limit). ax_batch.py resumes from results/<case>.jsonl, so
# re-launching continues where it stopped:
#   systemd-run --user --unit=accelfoam-bc bash run_campaigns.sh
cd "$(dirname "$0")"
source /usr/lib/openfoam/openfoam2406/etc/bashrc >/dev/null 2>&1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
AXB=../family_study/ax_batch.py
PANEL=../family_study/panel_ax.json
FILTER="FutureWarning\|warnings.warn\|INFO\|NumericalWarning\|DeprecationWarning\|ax = AxClient\|WARNING"
run() {  # case solver criterion default-smoother
    echo "=== $1 start $(date)" >> results/$1.campaign.log
    taskset -c 8 ../../../.venv/bin/python $AXB data/$1 --out results/$1.jsonl \
        --cores 0-7 --panel $PANEL --noise 6 --sobol 7 --bo 49 --timeout 3600 \
        --solver $2 --field p --criterion $3 --default-smoother $4 2>&1 \
      | grep --line-buffered -v "$FILTER" >> results/$1.campaign.log
    echo "=== $1 end $(date) rc=${PIPESTATUS[0]}" >> results/$1.campaign.log
}
for f in 0.1 0.3 1 3 10; do run steady_U$f simpleFoam residualControl GaussSeidel; done
for f in 0.1 0.3 1 3 5; do run transient_U$f pimpleFoam endTime DICGaussSeidel; done
for a in 5 15; do run transient_osc$a pimpleFoam endTime DICGaussSeidel; done
touch results/ALL_DONE
