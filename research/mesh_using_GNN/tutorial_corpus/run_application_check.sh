#!/bin/bash
# Step 3: application check, end to end, one case at a time. Meant to run as a
# systemd user unit (agent background tasks stop at 2 h; tmux is not installed):
#   systemd-run --user --unit=accelfoam-appcheck bash run_application_check.sh
# Every step resumes or is idempotent, so rerunning continues where it stopped.
cd "$(dirname "$0")"
source /usr/lib/openfoam/openfoam2406/etc/bashrc >/dev/null 2>&1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
PY=../../../.venv/bin/python
CORES=${CORES:-0-11}          # campaign workers: the 6 P-cores, both hyperthreads
DRIVER=${DRIVER:-12}          # Ax driver, outside CORES
CONFIRM_CORES=${CONFIRM_CORES:-0,2}   # 2 runs at once, distinct physical cores
LOG=results/application_check.log
mkdir -p results

# pairs: A (mesh source) B
PAIRS=(
  "incompressible/pimpleFoam/RAS/TJunction compressible/rhoPimpleFoam/RAS/TJunction"
  "incompressible/porousSimpleFoam/angledDuct/implicit compressible/rhoPorousSimpleFoam/angledDuct/implicit"
  "incompressible/simpleFoam/squareBend compressible/rhoSimpleFoam/squareBend"
)
cid() { echo "$1" | sed 's#/#__#g'; }

for pair in "${PAIRS[@]}"; do
  set -- $pair; A=$(cid "$1"); B=$(cid "$2")
  echo "=== $A vs $B $(date)" >> $LOG
  for t in "$1" "$2"; do
    [ -f meta/$(cid "$t")/prepare.json ] || $PY prepare.py "$t" --cores $CORES >> $LOG 2>&1
  done
  grep -q paired_mesh meta/$B/prepare.json || $PY pair_mesh.py $A $B >> $LOG 2>&1 || { echo "pair_mesh failed" >> $LOG; continue; }
  for c in $A $B; do
    [ -f meta/$c/smoke.json ] || $PY smoke.py $c --cores $CORES >> $LOG 2>&1
  done
  taskset -c $DRIVER $PY campaign.py $A $B --cores $CORES --driver-core $DRIVER >> $LOG 2>&1
  [ -f results/$A.done ] && [ -f results/$B.done ] || { echo "campaign incomplete" >> $LOG; continue; }
  $PY application_check.py confirm $A $B --cores $CONFIRM_CORES >> $LOG 2>&1
  $PY application_check.py analyse $A $B >> $LOG 2>&1
done
echo "=== all pairs done $(date)" >> $LOG
touch results/APPCHECK_DONE
