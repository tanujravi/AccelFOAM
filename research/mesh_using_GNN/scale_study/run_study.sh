#!/bin/bash
# Scale study: every (mesh, ranks) point, one run at a time, smallest first.
#   systemd-run --user --unit=accelfoam-scale --working-directory=$PWD bash run_study.sh
# Resumable: confirm.py skips finished (config, repeat) pairs.
cd "$(dirname "$0")"
source /usr/lib/openfoam/openfoam2406/etc/bashrc >/dev/null 2>&1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
mkdir -p results
for p in S_np1 M_np1 M_np2 M_np6 L_np6 L_np2 L_np1; do
  echo "=== $p $(date)" >> results/study.log
  taskset -c 12 ../../../.venv/bin/python sweep.py $p --reps 2 >> results/study.log 2>&1
  echo "=== $p end rc=$? $(date)" >> results/study.log
done
touch results/STUDY_DONE
