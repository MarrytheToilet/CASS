#!/usr/bin/env bash
set -euo pipefail
# Usage: bash run.sh <job-name> <python args...>   (runs in background, log -> job_<name>.log)
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
name=${1:?Provide a job name and a Python script}
shift
: "${1:?Provide a Python script}"
nohup "${PYTHON:-python}" -u "$@" > "job_${name}.log" 2>&1 &
echo "started $name pid $!"
