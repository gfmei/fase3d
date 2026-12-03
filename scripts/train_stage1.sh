#!/bin/bash
# Stage 1: joint training on ScanQA, SQA3D, ScanRefer and Nr3D (no evaluation).
set -e
source "$(dirname "$0")/common.sh"
python main.py ${COMMON} \
    --dataset qa_scanqa,qa_sqa3d,unified_densecap_scanrefer,unified_densecap_nr3d \
    --max_epoch 92 --max_iters_per_epoch 500 --eval_every_epoch 0 --skip_final_eval 1 \
    --checkpoint_dir ${CKPT_DIR:-ckpts/stage1} "$@"
