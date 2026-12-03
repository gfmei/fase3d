#!/bin/bash
# Stage 2: SQA3D, from the stage-1 checkpoint (add --sqa3d_eval_split test to evaluate on the test split).
set -e
source "$(dirname "$0")/common.sh"
python main.py ${COMMON} --dataset qa_sqa3d --pretrained_weights ${STAGE1:-ckpts/stage1/checkpoint.pth} \
    --max_epoch 10 --max_iters_per_epoch 200 --eval_every_epoch 1 \
    --checkpoint_dir ${CKPT_DIR:-ckpts/sqa3d} "$@"
