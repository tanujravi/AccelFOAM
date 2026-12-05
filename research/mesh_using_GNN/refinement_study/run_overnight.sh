#!/bin/bash
# Overnight run of the refinement study (Tests 1-3), 2026-10-02.
# Launched as a transient systemd user unit so it does not depend on the
# agent session (see ~/.claude/CLAUDE.md: nohup & has crashed agent tools):
#   systemd-run --user --unit=accelfoam-overnight bash run_overnight.sh
#
# Cores: 14 of the 15 Tanuj granted. Every simulation is SERIAL (no domain
# decomposition): 14 independent single-core campaigns at once, each pinned
# with taskset. Geometry -> core type is fixed so each geometry's whole
# ladder + variants stay on ONE microarchitecture:
#   squareBend -> P-cores 0 2 4 6 8 10 (one per physical core, no HT sharing)
#   pitzDaily  -> E-cores 12-19
source /usr/lib/openfoam/openfoam2406/etc/bashrc   # before set -u: the bashrc reads unset vars
set -u
S=/home/tanuj/projects/AccelFOAM/research/mesh_using_GNN/gamg_surrogate_test/scripts
PY=/home/tanuj/projects/AccelFOAM/.venv/bin/python
CORES=(--p-cores 0 2 4 6 8 10 --e-cores 12 13 14 15 16 17 18 19 --max-cores 14)
cd "$S"

echo "== $(date) stage 1: campaigns"
$PY run_refinement_study.py --stage campaign "${CORES[@]}" \
    --geom-core pitzDaily=E squareBend=P --sobol 10 --bo 50 --repeat 1
echo "== $(date) stage 2: cross-evaluation"
$PY run_refinement_study.py --stage cross "${CORES[@]}"
echo "== $(date) analysis"
$PY analyse_refinement.py > /dev/null
echo "== $(date) done"
