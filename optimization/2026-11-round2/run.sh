#!/bin/bash
# Usage: bash run.sh <job-name> <python args...>   (runs in background, log -> job_<name>.log)
cd "$(dirname "$0")"
export CASS_MODELS_DIR=/root/autodl-tmp/CASS-rebuttal-20260927/models
export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false
name=$1; shift
nohup /root/miniconda3/bin/python -u "$@" > "job_${name}.log" 2>&1 &
echo "started $name pid $!"
