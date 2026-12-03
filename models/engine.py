import datetime
import math
import os
import time

import torch

from libs.dist import all_reduce_average, barrier, get_rank, get_world_size, is_distributed, is_primary
from libs.misc import SmoothedValue, save_checkpoint


class Logger:
    def __init__(self, args):
        exp_name = os.path.split(args.checkpoint_dir)[-1]
        self.logger = open(os.path.join(args.checkpoint_dir, f"{exp_name}-logger.log"), "a")

    def __call__(self, info_str):
        self.logger.write(info_str + "\n")
        self.logger.flush()
        print(info_str)


def compute_learning_rate(args, curr_epoch_normalized):
    """Linear warmup over ``warm_lr_epochs``, then cosine decay from base_lr to final_lr over the rest."""
    assert 1.0 >= curr_epoch_normalized >= 0.0
    warm_frac = (args.warm_lr_epochs / args.max_epoch) if args.warm_lr_epochs > 0 else 0.0
    if args.warm_lr_epochs > 0 and curr_epoch_normalized <= warm_frac:
        return args.warm_lr + curr_epoch_normalized * args.max_epoch * (
            (args.base_lr - args.warm_lr) / args.warm_lr_epochs)
    progress = (curr_epoch_normalized - warm_frac) / max(1e-8, (1.0 - warm_frac))
    return args.final_lr + 0.5 * (args.base_lr - args.final_lr) * (1 + math.cos(math.pi * progress))


def adjust_learning_rate(args, optimizer, curr_epoch):
    """The schedule is normalized to args.base_lr and applied to every group's own peak lr ('base_lr')."""
    ref = compute_learning_rate(args, curr_epoch)
    mult = ref / max(1e-12, args.base_lr)
    for param_group in optimizer.param_groups:
        param_group["lr"] = param_group.get("base_lr", args.base_lr) * mult
    return ref


def move_to_device(x, device):
    if torch.is_tensor(x):
        return x.to(device, non_blocking=True)
    if isinstance(x, dict):
        return {k: move_to_device(v, device) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(move_to_device(v, device) for v in x)
    return x


def evaluate(args, curr_epoch, model, dataset_config, dataloaders, logout, curr_iter):
    """Run every test set.  Metrics are stored as '<metric>@<dataset module>' and, for the first test set, also
    under the plain metric name (so --criterion CiDEr selects on the first dataset of --dataset)."""
    eval_metrics = {}
    model.eval()
    for ti, test_loader in enumerate(dataloaders["test"]):
        task_metrics = test_loader.dataset.eval_func(
            args, curr_epoch, model, dataset_config, test_loader, logout, curr_train_iter=curr_iter)
        tname = type(test_loader.dataset).__module__.split(".")[-1]
        for k, v in task_metrics.items():
            eval_metrics[f"{k}@{tname}"] = v
        if ti == 0:
            eval_metrics.update(task_metrics)
    model.train()
    return eval_metrics


def do_train(args, model, model_no_ddp, optimizer, dataset_config, dataloaders, best_val_metrics=None):
    logout = Logger(args)
    best_val_metrics = best_val_metrics or {}
    if is_primary():
        logout(f"call with args: {args}")

    # --max_iters_per_epoch N caps every epoch (rounded down to a multiple of grad_accum); 0 = full epochs
    accum_steps = max(1, int(args.grad_accum))
    ep_len = len(dataloaders["train"])
    if args.max_iters_per_epoch > 0:
        ep_len = max(accum_steps, min(ep_len, args.max_iters_per_epoch - args.max_iters_per_epoch % accum_steps))
    if args.start_epoch >= args.max_epoch:
        args.start_epoch = 0
    curr_iter = args.start_epoch * ep_len
    max_iters = args.max_epoch * ep_len
    net_device = next(model.parameters()).device

    time_delta = SmoothedValue(window_size=10)
    loss_avg = SmoothedValue(window_size=10)
    model.train()
    barrier()

    max_tolerant_nan, curr_nan_times = 4, 0
    if is_primary():
        world = get_world_size() if is_distributed() else 1
        logout(f"[train] effective batch {args.batchsize_per_gpu * world * accum_steps} "
               f"(bs{args.batchsize_per_gpu} x {world} gpu x {accum_steps} accum)")
    curr_epoch = args.start_epoch
    for curr_epoch in range(args.start_epoch, args.max_epoch):
        if is_distributed():
            dataloaders["train_sampler"].set_epoch(curr_epoch)
        for batch_idx, batch_data_label in enumerate(dataloaders["train"]):
            if batch_idx >= ep_len:
                break
            curr_time = time.time()
            curr_iter = curr_epoch * ep_len + batch_idx
            curr_lr = adjust_learning_rate(args, optimizer, curr_iter / max_iters)
            batch_data_label = move_to_device(batch_data_label, net_device)
            if batch_idx % accum_steps == 0:
                optimizer.zero_grad()

            loss = model(batch_data_label, is_eval=False)["loss"]
            if not torch.isfinite(loss):
                optimizer.zero_grad()
                if curr_nan_times < max_tolerant_nan:
                    logout("Loss is not finite. Skip this training step.")
                    curr_nan_times += 1
                    continue
                logout("Loss is not finite. Terminate training.")
                exit(-1)
            curr_nan_times = 0
            (loss / accum_steps).backward()
            loss = all_reduce_average(loss.detach())
            if (batch_idx + 1) % accum_steps == 0:
                if args.clip_gradient > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_gradient)
                optimizer.step()
            time_delta.update(time.time() - curr_time)
            loss_avg.update(loss.item())

            if is_primary() and curr_iter % args.log_every == 0:
                mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
                eta_str = str(datetime.timedelta(seconds=int((max_iters - curr_iter) * time_delta.avg)))
                kl = getattr(model_no_ddp, "_last_kl", None)
                kl_str = f"KL {kl:0.3f}; " if kl is not None else ""
                logout(f"Epoch [{curr_epoch}/{args.max_epoch}]; Iter [{curr_iter}/{max_iters}]; "
                       f"Loss {loss_avg.avg:0.2f}; {kl_str}LR {curr_lr:0.2e}; Iter time {time_delta.avg:0.2f}; "
                       f"ETA {eta_str}; Mem {mem_mb:0.2f}MB")

            barrier()
            if is_primary() and (curr_iter + 1) % args.save_every == 0:
                save_checkpoint(args.checkpoint_dir, model_no_ddp, optimizer, curr_epoch, args, best_val_metrics,
                                filename=f"checkpoint_{(curr_iter + 1) // 1000}k.pth")

            # evaluation: every --eval_every_iteration iterations and / or at the end of every --eval_every_epoch
            hit_iter = args.eval_every_iteration > 0 and (curr_iter + 1) % args.eval_every_iteration == 0
            hit_epoch = args.eval_every_epoch > 0 and (batch_idx + 1) == ep_len \
                and (curr_epoch + 1) % args.eval_every_epoch == 0
            if (hit_iter or hit_epoch) and (curr_iter + 1) > args.start_eval_after:
                try:
                    eval_metrics = evaluate(args, curr_epoch, model, dataset_config, dataloaders, logout, curr_iter)
                except Exception as e:
                    print(f"[rank={get_rank()}] Eval fails: Exception: {e}", flush=True)
                    raise
                if not best_val_metrics or best_val_metrics[args.criterion] < eval_metrics[args.criterion]:
                    best_val_metrics = eval_metrics
                    save_checkpoint(args.checkpoint_dir, model_no_ddp, optimizer, curr_epoch, args, best_val_metrics,
                                    filename="checkpoint_best.pth")
                    if is_primary():
                        logout(f"Epoch [{curr_epoch}/{args.max_epoch}] saved best checkpoint; "
                               f"{args.criterion} {eval_metrics[args.criterion]}")

        save_checkpoint(args.checkpoint_dir, model_no_ddp, optimizer, curr_epoch, args, best_val_metrics,
                        filename="checkpoint.pth")

    # final evaluation unless disabled or the last epoch was just evaluated
    if args.skip_final_eval or (args.eval_every_epoch > 0 and args.max_epoch % args.eval_every_epoch == 0):
        return
    evaluate(args, curr_epoch, model, dataset_config, dataloaders, logout, curr_iter)
