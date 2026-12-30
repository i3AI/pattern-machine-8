#!/bin/bash
set -eu
export PY=${PY:-python3}
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -p experiments/001/diagnostic
seq 80100 80119 | xargs -P ${JOBS:-5} -n1 bash -c 'for v in static ordered forced; do "$PY" experiment.py diagnostic "$0" "$v" anchor; done'
seq 80100 80119 | xargs -P ${JOBS:-5} -n1 "$PY" probe.py
