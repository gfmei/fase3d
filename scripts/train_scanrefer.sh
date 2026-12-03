#!/bin/bash
# Stage 2: ScanRefer dense captioning, from the stage-1 checkpoint.  PROPOSALS=<dir> evaluates with Mask3D proposals.
set -e
source "$(dirname "$0")/common.sh"
PROP=""; [ -n "${PROPOSALS:-}" ] && PROP="--densecap_proposal_dir ${PROPOSALS}"
python main.py ${COMMON} --dataset unified_densecap_scanrefer ${PROP} \
    --pretrained_weights ${STAGE1:-ckpts/stage1/checkpoint.pth} \
    --max_epoch 28 --max_iters_per_epoch 250 --eval_every_epoch 2 \
    --checkpoint_dir ${CKPT_DIR:-ckpts/scanrefer} "$@"
