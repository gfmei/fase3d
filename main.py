"""Fase3D training / evaluation entry point.

    python main.py --dataset qa_scanqa --checkpoint_dir ckpts/scanqa ...        # train (+ evaluate every epoch)
    python main.py --dataset qa_scanqa --test_only --test_ckpt <ckpt> ...       # evaluate a checkpoint
"""
import argparse
import importlib
import math
import os
from multiprocessing import set_start_method

import numpy as np
import torch

from datasets.data_config import DatasetConfig
from datasets.dloader import collate_fn
from datasets.joint_sampler import TaskGroupedBatchSampler
from libs.dist import get_rank, init_distributed, is_distributed
from libs.misc import resume_if_possible, worker_init_fn
from llms.lora import expand_lora_rank
from models.engine import do_train
from models.fase3d import Fase3D


# ============================================================
# data
# ============================================================
def build_dataloader(args, dataset, split):
    if split == "train" and isinstance(dataset, torch.utils.data.ConcatDataset) and len(dataset.datasets) > 1:
        # joint multi-task training: every batch comes from a single dataset
        sampler = TaskGroupedBatchSampler(
            dataset, args.batchsize_per_gpu, num_replicas=torch.distributed.get_world_size() if is_distributed() else 1,
            rank=get_rank(), shuffle=True, drop_last=True)
        loader = torch.utils.data.DataLoader(
            dataset, batch_sampler=sampler, num_workers=args.dataset_num_workers, worker_init_fn=worker_init_fn,
            collate_fn=collate_fn, pin_memory=True, persistent_workers=args.dataset_num_workers > 0)
        return sampler, loader

    if is_distributed():
        sampler = torch.utils.data.DistributedSampler(dataset, shuffle=(split == "train"))
    elif split == "train":
        sampler = torch.utils.data.RandomSampler(dataset)
    else:
        sampler = torch.utils.data.SequentialSampler(dataset)
    # training batches; evaluation: one scene per step for captioning, --eval_batchsize questions for QA
    batch_size = args.batchsize_per_gpu if split == "train" else 1
    if split != "train" and getattr(dataset.eval_func, "__module__", "") == "eval_utils.evaluate_qa":
        batch_size = max(1, args.eval_batchsize)
    if split != "train" and args.eval_max_samples > 0:     # quick tests: the first N evaluation samples
        idx = list(range(min(args.eval_max_samples, len(dataset))))
        if is_distributed():
            idx = idx[get_rank()::torch.distributed.get_world_size()]
        sampler = idx
    loader = torch.utils.data.DataLoader(
        dataset, sampler=sampler, batch_size=batch_size, num_workers=args.dataset_num_workers,
        worker_init_fn=worker_init_fn, collate_fn=collate_fn, pin_memory=True,
        persistent_workers=args.dataset_num_workers > 0)
    return sampler, loader


def build_dataset(args):
    dataset_config = DatasetConfig(args)
    train_sets, test_sets = [], []
    for name in args.dataset.split(","):
        module = importlib.import_module(f"datasets.{name.strip()}")
        kw = dict(use_color=args.use_color, use_normal=args.use_normal, use_height=not args.no_height)
        train_sets.append(module.Dataset(args, dataset_config, split_set="train", augment=True, **kw))
        test_sets.append(module.Dataset(args, dataset_config, split_set="val", augment=False, **kw))
    train_sampler, train_loader = build_dataloader(args, torch.utils.data.ConcatDataset(train_sets), "train")
    dataloaders = {"train": train_loader, "train_sampler": train_sampler,
                   "test": [build_dataloader(args, ds, "test")[1] for ds in test_sets]}
    return dataset_config, dataloaders


# ============================================================
# arguments
# ============================================================
def parse_args():
    p = argparse.ArgumentParser()
    # optimization
    p.add_argument("--base_lr", default=1e-4, type=float, help="peak LR of the schedule (shape reference)")
    p.add_argument("--final_lr", default=1e-6, type=float)
    p.add_argument("--warm_lr", default=1e-6, type=float)
    p.add_argument("--warm_lr_epochs", default=2, type=int)
    p.add_argument("--auto_lr_scale", default=1, type=int,
                   help="scale base_lr / final_lr by effective_batch / lr_ref_batch (1 linear, 2 sqrt, 0 off)")
    p.add_argument("--lr_ref_batch", default=40, type=float)
    p.add_argument("--tokenizer_lr", default=3e-5, type=float, help="peak LR of the point tokenizer")
    p.add_argument("--projector_lr", default=5e-5, type=float, help="peak LR of the projector + visual prompt")
    p.add_argument("--lora_lr", default=3e-5, type=float, help="peak LR of LoRA and the other heads")
    p.add_argument("--wd_vision", default=0.05, type=float, help="weight decay of tokenizer + projector")
    p.add_argument("--wd_lora", default=0.0, type=float, help="weight decay of LoRA and the other heads")
    p.add_argument("--clip_gradient", default=0.1, type=float, help="max L2 norm of the gradient")
    p.add_argument("--batchsize_per_gpu", default=8, type=int)
    p.add_argument("--grad_accum", default=1, type=int)
    p.add_argument("--pretrained_weights", default=None, type=str, help="warm-start checkpoint (e.g. stage 1)")

    # data
    p.add_argument("--dataset", default="qa_scanqa", type=str,
                   help="comma-separated: qa_scanqa, qa_sqa3d, unified_densecap_scanrefer, unified_densecap_nr3d")
    p.add_argument("--root_dir", default="data/scannet/scans", type=str, help="processed ScanNet scenes")
    p.add_argument("--grid_size_3d", default=255, type=int)
    p.add_argument("--max_prompts", default=128, type=int, help="max captioned objects per validation scene")
    p.add_argument("--dataset_num_workers", default=6, type=int)
    p.add_argument("--use_color", default=1, type=int)
    p.add_argument("--use_normal", default=1, type=int)
    p.add_argument("--no_height", action="store_true", default=False)
    p.add_argument("--in_dim", default=7, type=int, help="point features: rgb(3) + normal(3) + height(1)")
    p.add_argument("--max_full_len", default=192, type=int, help="max text tokens (instruction + answer)")
    p.add_argument("--densecap_click_prob", default=0.5, type=float, help="training: click instead of box prompt")
    p.add_argument("--densecap_proposal_dir", default="", type=str,
                   help="Mask3D proposal caches <scene>.npz (aligned_boxes, scores); empty = GT-box prompts")
    p.add_argument("--densecap_proposal_nms", default=0.5, type=float)
    p.add_argument("--densecap_proposal_match", default="best", choices=["best", "exclusive"])
    p.add_argument("--sqa3d_eval_split", default="val", choices=["val", "test"])

    # language model
    p.add_argument("--vocab", default="Qwen/Qwen2.5-VL-3B-Instruct", type=str)
    p.add_argument("--amp", default="bf16", type=str)
    p.add_argument("--grad_ckpt", default=0, type=int, help="gradient checkpointing of the LLM")
    p.add_argument("--lora_layers", default="8", type=str, help="k (first k decoder layers) | all | i,j,...")
    p.add_argument("--lora_r", default=768, type=int)
    p.add_argument("--lora_alpha", default=768, type=float)
    p.add_argument("--lora_dropout", default=0.1, type=float)
    p.add_argument("--lora_targets", default="", type=str, help="comma-separated linear names (default: all 7)")
    p.add_argument("--lora_fft", default=0, type=int, help="Fourier-augmented LoRA (global filter module)")
    p.add_argument("--lora_fft_heads", default=8, type=int)

    # tokenizer + projector
    p.add_argument("--num_tokens", default=256, type=int, help="scene tokens")
    p.add_argument("--voxel_size", default=0.05, type=float)
    p.add_argument("--sp_kernel", default="3,3", type=str, help="sparse-conv kernel per level")
    p.add_argument("--superpoint_pool", default=1, type=int, help="superpoint pooling after the first conv level")
    p.add_argument("--fft_mixer", default=1, type=int, help="Fourier context enhancer on the voxels")
    p.add_argument("--fft_window", default=128, type=int)
    p.add_argument("--fft_layers", default=2, type=int)
    p.add_argument("--fft_qk_gate", default=1, type=int)
    p.add_argument("--graph_k", default=4, type=int, help="superpoint graph merge: neighbours per seed")
    p.add_argument("--graph_window", default=16, type=int, help="superpoint graph merge: curve window")
    p.add_argument("--graph_stride", default=8, type=int, help="superpoint graph merge: curve stride")
    p.add_argument("--embed_dim", default=1024, type=int, help="projector bottleneck")
    p.add_argument("--rope3d", default=1, type=int, help="3D RoPE on the [visual prompt][scene tokens] prefix")
    p.add_argument("--rope3d_res", default=0.1, type=float, help="metres per RoPE position")

    # object prompt + training-only losses
    p.add_argument("--highlight", default=1, type=int, help="highlight the scene tokens of the prompted object")
    p.add_argument("--highlight_k", default=4, type=int)
    p.add_argument("--ground_weight", default=0.5, type=float, help="prompt <-> object InfoNCE")
    p.add_argument("--ground_hard_neg", default=48, type=int)
    p.add_argument("--loc_head_weight", default=0.5, type=float, help="object-centre regression from the prompt")
    p.add_argument("--kl_weight", default=0.3, type=float, help="KL attention grounding")
    p.add_argument("--kl_layers", default="12-23", type=str)
    p.add_argument("--kl_smooth", default=0.05, type=float)
    p.add_argument("--softcrf_weight", default=0.2, type=float, help="soft-CRF grouping loss")
    p.add_argument("--softcrf_dim", default=256, type=int)
    p.add_argument("--softcrf_margin", default=0.2, type=float)
    p.add_argument("--softcrf_sem_weight", default=1.0, type=float)
    p.add_argument("--softcrf_sem_tau", default=0.1, type=float)
    p.add_argument("--sem_classes", default=41, type=int)

    # schedule / logging
    p.add_argument("--max_epoch", default=24, type=int)
    p.add_argument("--max_iters_per_epoch", default=0, type=int, help="cap the iterations per epoch (0 = full)")
    p.add_argument("--start_eval_after", default=0, type=int)
    p.add_argument("--eval_every_iteration", default=0, type=int)
    p.add_argument("--eval_every_epoch", default=1, type=int)
    p.add_argument("--skip_final_eval", default=0, type=int)
    p.add_argument("--save_every", default=100000, type=int)
    p.add_argument("--keep_checkpoints", default=2, type=int)
    p.add_argument("--log_every", default=10, type=int)
    p.add_argument("--seed", default=0, type=int)
    p.add_argument("--checkpoint_dir", default="ckpts", type=str)
    p.add_argument("--criterion", default="CiDEr", type=str,
                   help="best-checkpoint metric (of the first dataset; '<metric>@<dataset>' for another)")

    # evaluation
    p.add_argument("--test_only", action="store_true")
    p.add_argument("--test_ckpt", default="", type=str)
    p.add_argument("--num_beams", default=4, type=int)
    p.add_argument("--eval_batchsize", default=1, type=int, help="questions per QA evaluation step")
    p.add_argument("--eval_max_samples", default=0, type=int, help="evaluate only the first N samples (tests)")
    p.add_argument("--ll3da_eval", default=1, type=int, help="QA n-gram metrics on raw answers (LL3DA protocol)")
    p.add_argument("--qa_bleu", default="corpus_short", choices=["corpus_short", "corpus"],
                   help="QA BLEU: corpus = coco-caption corpus BLEU; corpus_short = answers shorter than 4 words "
                        "count as one whole-answer n-gram at their missing orders")

    # distributed
    p.add_argument("--ngpus", default=1, type=int)
    p.add_argument("--dist_url", default="tcp://localhost:12345", type=str)
    return p.parse_args()


def maybe_scale_lr(args):
    """base_lr / final_lr are calibrated at effective batch lr_ref_batch; scale them by the actual effective batch
    (linear or sqrt).  Every parameter group follows the schedule shape relative to base_lr."""
    if args.auto_lr_scale <= 0:
        return args
    eff_batch = args.batchsize_per_gpu * args.ngpus * max(1, args.grad_accum)
    ratio = eff_batch / max(1.0, args.lr_ref_batch)
    scale = math.sqrt(ratio) if args.auto_lr_scale == 2 else ratio
    args.base_lr, args.final_lr = args.base_lr * scale, args.final_lr * scale
    print(f"[lr] effective batch {eff_batch}: base_lr {args.base_lr:.2e}, final_lr {args.final_lr:.2e}", flush=True)
    return args


def build_param_groups(model, args):
    """Per-module peak LR / weight decay (tokenizer, projector + visual prompt, LoRA + other heads); biases, norms
    and 1-D parameters get no weight decay."""
    cfg = {"tokenizer": (args.tokenizer_lr, args.wd_vision), "projector": (args.projector_lr, args.wd_vision),
           "lora": (args.lora_lr, args.wd_lora), "other": (args.lora_lr, args.wd_lora)}

    def bucket(name):
        if "vision_tower" in name:
            return "tokenizer"
        if "vision_projector" in name or name.startswith("vprompt."):
            return "projector"
        if "lora_" in name:
            return "lora"
        return "other"

    gmap = {}
    for n, p in model.named_parameters():
        if p.requires_grad:
            gmap.setdefault((bucket(n), p.ndim >= 2), []).append(p)
    groups = []
    for (mod, decay), ps in gmap.items():
        lr, wd = cfg[mod]
        groups.append({"params": ps, "lr": lr, "base_lr": lr, "weight_decay": wd if decay else 0.0,
                       "name": f"{mod}{'' if decay else '.nodecay'}"})
    return groups


def load_weights(model, path, args):
    """Load a checkpoint, skipping unknown and shape-mismatched tensors (a smaller LoRA rank is expanded)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    state_dict = dict(ckpt.get("model", ckpt))
    model_sd = model.state_dict()
    ck_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    ck_args = ck_args if isinstance(ck_args, dict) else vars(ck_args)
    try:
        old_scale = float(ck_args["lora_alpha"]) / max(1, int(ck_args["lora_r"]))
    except (KeyError, TypeError, ValueError):
        old_scale = None
    expand_lora_rank(state_dict, model_sd, old_scale, float(args.lora_alpha) / max(1, int(args.lora_r)))
    kept = {k: v for k, v in state_dict.items() if k in model_sd and tuple(model_sd[k].shape) == tuple(v.shape)}
    model.load_state_dict(kept, strict=False)
    if get_rank() == 0:
        print(f"[ckpt] {path}: loaded {len(kept)}/{len(state_dict)} tensors", flush=True)


def main(local_rank, args):
    if args.ngpus > 1:
        init_distributed(local_rank, global_rank=local_rank, world_size=args.ngpus, dist_url=args.dist_url,
                         dist_backend="nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    np.random.seed(args.seed + get_rank())
    torch.manual_seed(args.seed + get_rank())
    torch.cuda.manual_seed_all(args.seed + get_rank())
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    model = Fase3D(args)
    dataset_config, dataloaders = build_dataset(args)
    if args.test_only:
        load_weights(model, args.test_ckpt, args)
    elif args.pretrained_weights:
        load_weights(model, args.pretrained_weights, args)
    model_no_ddp = model.to(device)
    model = model_no_ddp
    if is_distributed():
        # different tasks use different heads -> find_unused_parameters
        model = torch.nn.parallel.DistributedDataParallel(model_no_ddp, device_ids=[local_rank],
                                                          output_device=local_rank, find_unused_parameters=True,
                                                          gradient_as_bucket_view=True)

    if args.test_only:
        for test_loader in dataloaders["test"]:
            test_loader.dataset.eval_func(args, -1, model, dataset_config, test_loader)
    else:
        param_groups = build_param_groups(model_no_ddp, args)
        if get_rank() == 0:
            for g in param_groups:
                print(f"[opt] {g['name']}: {len(g['params'])} tensors, lr {g['lr']:.2e}, wd {g['weight_decay']}")
        optimizer = torch.optim.AdamW(param_groups)
        loaded_epoch, best_val_metrics = resume_if_possible(args.checkpoint_dir, model_no_ddp, optimizer)
        args.start_epoch = loaded_epoch + 1
        do_train(args, model, model_no_ddp, optimizer, dataset_config, dataloaders, best_val_metrics)

    if is_distributed():
        torch.distributed.destroy_process_group()


def launch_distributed(args):
    if args.ngpus == 1:
        main(local_rank=0, args=args)
    else:
        torch.multiprocessing.spawn(main, nprocs=args.ngpus, args=(args,), join=True)


if __name__ == "__main__":
    args = maybe_scale_lr(parse_args())
    torch.backends.cudnn.benchmark = True
    try:
        set_start_method("spawn")
    except RuntimeError:
        pass
    launch_distributed(args)
