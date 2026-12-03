# Copyright (c) Facebook, Inc. and its affiliates.
import glob
import os
import tempfile
import time
from collections import deque

import numpy as np
import torch

from libs.dist import all_reduce_sum, barrier, is_distributed, is_primary


def _atomic_save(state, dst_path, retries=3):
    """torch.save to a temporary file in the destination directory, fsync, then os.replace (with retries)."""
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".ckpt_", suffix=".pt", dir=os.path.dirname(dst_path))
    os.close(fd)
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            torch.save(state, tmp_path)
            with open(tmp_path, "rb") as f:
                os.fsync(f.fileno())
            os.replace(tmp_path, dst_path)
            return
        except Exception as e:  # transient file-system errors
            last_err = e
            time.sleep(0.25 * attempt)
    if os.path.exists(tmp_path):
        os.remove(tmp_path)
    raise RuntimeError(f"checkpoint save failed after {retries} retries: {last_err}")


def _prune_checkpoints(checkpoint_dir, keep=2):
    """Keep the `keep` most recent numbered checkpoints (checkpoint.pth / checkpoint_best.pth are never removed)."""
    protected = {"checkpoint.pth", "checkpoint_best.pth"}
    files = sorted((f for f in glob.glob(os.path.join(checkpoint_dir, "checkpoint_*.pth"))
                    if os.path.basename(f) not in protected), key=os.path.getmtime)
    for f in (files[:-keep] if keep > 0 else files):
        try:
            os.remove(f)
        except OSError:
            pass


def save_checkpoint(checkpoint_dir, model_no_ddp, optimizer, epoch, args, best_val_metrics, filename=None):
    """Rank 0 saves the trainable parameters and all buffers (the frozen LLM weights are reloaded from the
    pretrained model at construction) + optimizer state, and refreshes the ``checkpoint.pth`` resume pointer."""
    if not is_primary():
        return
    filename = filename or f"checkpoint_{epoch:04d}.pth"
    checkpoint_name = os.path.join(checkpoint_dir, filename)
    latest_name = os.path.join(checkpoint_dir, "checkpoint.pth")
    params = dict(model_no_ddp.named_parameters())
    trainable = {n for n, p in params.items() if p.requires_grad}
    weights = {k: v for k, v in model_no_ddp.state_dict().items() if k in trainable or k not in params}
    sd = {
        "model": weights,
        "optimizer": optimizer.state_dict(),
        "epoch": int(epoch),
        "args": vars(args) if hasattr(args, "__dict__") else args,
        "best_val_metrics": best_val_metrics,
    }
    _atomic_save(sd, checkpoint_name)
    # the best checkpoint may be written mid-epoch: do not move the resume pointer to it
    if os.path.abspath(checkpoint_name) != os.path.abspath(latest_name) \
            and os.path.basename(checkpoint_name) != "checkpoint_best.pth":
        _atomic_save(sd, latest_name)
    _prune_checkpoints(checkpoint_dir, keep=int(getattr(args, "keep_checkpoints", 2)))


def resume_if_possible(checkpoint_dir, model_no_ddp, optimizer):
    """Resume from ``checkpoint_dir/checkpoint.pth`` if it exists.  Returns (epoch, best_val_metrics); epoch -1 if
    there is nothing to resume."""
    last_checkpoint = os.path.join(checkpoint_dir, "checkpoint.pth")
    if not os.path.isfile(last_checkpoint):
        return -1, {}
    sd = torch.load(last_checkpoint, map_location="cpu", weights_only=False, mmap=True)
    model_no_ddp.load_state_dict(sd["model"], strict=False)
    optimizer.load_state_dict(sd["optimizer"])
    print(f"Resumed model and optimizer from {last_checkpoint} (epoch {sd['epoch']}).", flush=True)
    return sd["epoch"], sd["best_val_metrics"]


def worker_init_fn(worker_id):
    np.random.seed(np.random.get_state()[1][0] + worker_id)


# From https://github.com/facebookresearch/detr/blob/master/util/misc.py
class SmoothedValue(object):
    """Track a series of values and provide access to smoothed values over a window or the global series average."""

    def __init__(self, window_size=20, fmt=None):
        self.deque = deque(maxlen=window_size)
        self.total = 0.0
        self.count = 0
        self.fmt = fmt or "{median:.4f} ({global_avg:.4f})"

    def update(self, value, n=1):
        self.deque.append(value)
        self.count += n
        self.total += value * n

    def synchronize_between_processes(self):
        """Synchronize count and total across processes (not the deque)."""
        if not is_distributed():
            return
        t = torch.tensor([self.count, self.total], dtype=torch.float64, device="cuda")
        barrier()
        all_reduce_sum(t)
        t = t.tolist()
        self.count = int(t[0])
        self.total = t[1]

    @property
    def median(self):
        return torch.tensor(list(self.deque)).median().item()

    @property
    def avg(self):
        return torch.tensor(list(self.deque), dtype=torch.float32).mean().item()

    @property
    def global_avg(self):
        return self.total / self.count

    @property
    def max(self):
        return max(self.deque)

    @property
    def value(self):
        return self.deque[-1]

    def __str__(self):
        return self.fmt.format(median=self.median, avg=self.avg, global_avg=self.global_avg, max=self.max,
                               value=self.value)
