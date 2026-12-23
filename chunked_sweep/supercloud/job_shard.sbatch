#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive=user
# CHILD script of submit_single_geometry.sh with NODES > 1. Do not run it directly.
# Array task k solves shard k of ONE geometry's wavelengths (run_geometry.py --shard k; --n-shards is
# among the arguments). In job_geometry.sbatch an array task picks GEOMETRIES (--task, the sweeps), so
# the task id is taken out of the environment here before that script does the rest.
# Same arguments:   $1 = run folder, $2 = python, $3... = arguments of run_geometry.py.
RUN_DIR="$1"
PY="$2"
shift 2
SHARD="${SLURM_ARRAY_TASK_ID:?job_shard.sbatch must run as a job array}"
unset SLURM_ARRAY_TASK_ID
echo "=== shard $SHARD (array job ${SLURM_ARRAY_JOB_ID:-?})"
exec bash "$RUN_DIR/code/chunked_sweep/supercloud/job_geometry.sbatch" "$RUN_DIR" "$PY" --shard "$SHARD" "$@"
