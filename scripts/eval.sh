#!/bin/bash
# Evaluate a checkpoint:  bash scripts/eval.sh <dataset> <checkpoint> [extra main.py options]
set -e
source "$(dirname "$0")/common.sh"
DATASET=$1; CKPT=$2; shift 2
python main.py ${COMMON} --dataset ${DATASET} --test_only --test_ckpt ${CKPT} \
    --checkpoint_dir $(dirname ${CKPT}) "$@"
