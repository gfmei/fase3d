# shared settings of the training / evaluation scripts
NGPUS=${NGPUS:-4}
ROOT_DIR=${ROOT_DIR:-data/scannet/scans}
PORT=${PORT:-$((20000 + RANDOM % 10000))}
COMMON="--root_dir ${ROOT_DIR} --ngpus ${NGPUS} --batchsize_per_gpu 8 --dist_url tcp://localhost:${PORT}"
