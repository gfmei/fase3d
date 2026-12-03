# Fase3D: Efficient Encoder-Free Fourier-based 3D Large Multimodal Model

[![arXiv](https://img.shields.io/badge/arXiv-2602.23153-b31b1b.svg)](https://arxiv.org/abs/2602.23153)
[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://tev-fbk.github.io/Fase3D/)

Official code of **"Efficient Encoder-Free Fourier-based 3D Large Multimodal Model"** (CVPR 2026).

Fase3D tokenizes a 3D scene without a pre-trained 3D encoder and feeds the tokens to a large language model.

<p align="center"><img src="assets/pipeline.png" alt="Fase3D pipeline" width="100%"></p>

* **Encoder-free tokenizer** (`models/pcd_model/`): a two-level submanifold sparse-conv stem with superpoint pooling, a
  Fourier context enhancer that filters the voxel features along Hilbert / Z-order serializations
  (`spectral_mixer.py`), and a superpoint graph merge that turns superpoints into a fixed number of tokens
  (`graph_merge.py`, FPS seeds on a fused Triton kernel, curve-window graph, learned merge weights).
* **Visual prompt** (`models/vprompt.py`): object-level tasks place 9 prompt tokens (geometry + 8 box octants) before
  the scene tokens.
* **3D RoPE** (`models/rope3d.py`): metric 3D rotary positions for the visual prompt and scene tokens inside the LLM.
* **Fourier-augmented LoRA** (`llms/fourier_lora.py`, `--lora_fft 1`): a global filter module on the vision tokens in
  front of the FFN of every LoRA layer.
* **Training-only losses** (no cost at inference): KL attention grounding (`models/kl_attention.py`), soft-CRF grouping
  of the vision tokens and prompt / object grounding (`models/losses.py`).

## Installation

Tested with Python 3.11, CUDA 12.6, PyTorch 2.8 and 4 x A100 64 GB.

```bash
git clone https://github.com/gfmei/fase3d.git
cd fase3d
conda create -n fase3d python=3.11 -y && conda activate fase3d
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

METEOR (caption evaluation) needs Java and its paraphrase table, e.g. from
[coco-caption](https://github.com/tylin/coco-caption/tree/master/pycocoevalcap/meteor/data):

```bash
wget -P libs/capeval/meteor/data https://github.com/tylin/coco-caption/raw/master/pycocoevalcap/meteor/data/paraphrase-en.gz
```

The language model (`Qwen/Qwen2.5-VL-3B-Instruct`) is downloaded from the Hugging Face Hub on first use.

## Data

```
data/
├── scannet/scans/               # processed ScanNet scenes (--root_dir)
├── ScanQA/                      # ScanQA_v1.0_{train,val}.json
├── SQA3D/                       # sqa3d_{train,val,test}.json
├── ScanRefer/                   # ScanRefer_filtered_{train,val}.{json,txt}
└── Nr3D/                        # nr3d_{train,val}.{json,txt}
```

**Scenes.** One file per scene, either `<scene>.npz` or the separate `.npy` files below (the
[LL3DA](https://github.com/Open3DA/LL3DA) ScanNet preprocessing format plus superpoints):

| array (`.npz` key / `.npy` suffix) | shape | content |
|---|---|---|
| `aligned_vert` / `_aligned_vert.npy` | N x 9+ | axis-aligned mesh vertices: xyz, rgb, normal |
| `ins_label` / `_ins_label.npy` | N | instance id per vertex (= object id + 1) |
| `sem_label` / `_sem_label.npy` | N | NYU40 semantic label per vertex |
| `aligned_bbox` / `_aligned_bbox.npy` | M x 8 | axis-aligned boxes: centre, size, NYU40 label, object id |
| `spt` / `_spt.npy` | N | superpoint id per vertex (mesh over-segmentation, -1 = none) |

**Annotations.** [ScanQA](https://github.com/ATR-DBI/ScanQA), [SQA3D](https://github.com/SilongYong/SQA3D) (the
situated question is stored as `prompt` and the answers as `ref_captions`), [ScanRefer](https://github.com/daveredrum/ScanRefer)
and [Nr3D](https://referit3d.github.io/) in the ScanRefer json format (`scene_id`, `object_id`, `object_name`, `token`),
with a `.txt` list of the scenes of each split.

**Mask3D proposals** (optional, dense-captioning evaluation with predicted boxes): one `<scene>.npz` per validation scene
with `aligned_boxes` [P, 6] (centre, size) and `scores` [P]; pass the folder with `--densecap_proposal_dir`.

## Training

All defaults of `main.py` are the released configuration; the scripts in `scripts/` set the dataset-specific options
(4 GPUs, 8 samples per GPU).

**Stage 1**: joint training on the four datasets.

```bash
bash scripts/train_stage1.sh            # -> ckpts/stage1/checkpoint.pth
```

**Stage 2**: per-dataset fine-tuning from the stage-1 checkpoint (evaluated during training; the best checkpoint is
`checkpoint_best.pth`).

```bash
bash scripts/train_scanqa.sh
bash scripts/train_sqa3d.sh
bash scripts/train_scanrefer.sh         # Mask3D proposals: set PROPOSALS=/path/to/mask3d_proposals
bash scripts/train_nr3d.sh
```

`--lora_fft 1` enables the Fourier-augmented LoRA.

## Evaluation

```bash
bash scripts/eval.sh qa_scanqa ckpts/scanqa/checkpoint_best.pth
bash scripts/eval.sh unified_densecap_scanrefer ckpts/scanrefer/checkpoint_best.pth --densecap_proposal_dir /path/to/mask3d_proposals
```

QA reports BLEU-1..4, CIDEr, ROUGE-L, METEOR and exact match; dense captioning reports the same caption metrics (at IoU
0.25 / 0.5 with proposals).  Predictions are written to the checkpoint folder.

## Acknowledgements

This code builds on [LL3DA](https://github.com/Open3DA/LL3DA), [3DETR](https://github.com/facebookresearch/3detr) /
[VoteNet](https://github.com/facebookresearch/votenet) (data loading and box utilities),
[Point Transformer V3](https://github.com/Pointcept/PointTransformerV3) and [O-CNN](https://github.com/octree-nn/ocnn-pytorch)
(space-filling-curve serialization, `serialization/`), [coco-caption](https://github.com/tylin/coco-caption)
(`libs/capeval/`), [spconv](https://github.com/traveller59/spconv) and [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL).

## License

The code is released under the Apache 2.0 license (see [LICENSE](LICENSE)); third-party components keep their
own licenses.

## Citation

```bibtex
@inproceedings{mei2026fase3d,
  title={Efficient Encoder-Free Fourier-based 3D Large Multimodal Model},
  author={Mei, Guofeng and Lin, Wei and Riz, Luigi and Wu, Yujiao and Wang, Yiming and Poiesi, Fabio},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2026}
}
```
