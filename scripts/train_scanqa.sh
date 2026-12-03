#!/bin/bash
# Stage 2: ScanQA, from the stage-1 checkpoint.
set -e
source "$(dirname "$0")/common.sh"
python main.py ${COMMON} --dataset qa_scanqa --pretrained_weights ${STAGE1:-ckpts/stage1/checkpoint.pth} \
    --max_epoch 10 --max_iters_per_epoch 200 --eval_every_epoch 1 \
    --checkpoint_dir ${CKPT_DIR:-ckpts/scanqa} "$@"
