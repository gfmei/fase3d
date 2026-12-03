import json
import os
import time
from collections import OrderedDict, defaultdict

import torch

from eval_utils.helper import score_captions
from libs.dist import barrier, get_world_size, is_distributed, is_primary
from libs.misc import SmoothedValue
from llms.filter import clean_answer

MODEL_KEYS = ("point_clouds", "spts", "prompt_data", "prompt_mask", "prompt_type", "prompt_obj_mask", "object_ids",
              "instruction", "instruction_mask", "prompt_bbox", "point_cloud_dims_min", "point_cloud_dims_max",
              "obj_instruction", "obj_instruction_mask")


def prepare_corpus(raw_data, max_len: int = 30):
    corpus = defaultdict(list)
    object_id_to_name = defaultdict(lambda: "unknown")
    for data in raw_data:
        scene_id, object_id, object_name = data["scene_id"], int(data["object_id"]), data["object_name"]
        corpus[f"{scene_id}|{object_id}|{object_name}"].append(" ".join(["sos"] + data["token"][:max_len] + ["eos"]))
        object_id_to_name[f"{scene_id}|{object_id}"] = object_name
    return corpus, object_id_to_name


@torch.no_grad()
def evaluate(args, curr_epoch, model, dataset_config, dataset_loader, logout=print, curr_train_iter=-1):
    """Caption every referred object of every validation scene and score against the references (Scan2Cap
    sos / eos convention, corpus BLEU).  With Mask3D proposals a caption counts at IoU k only if its proposal
    overlaps the object with IoU >= k (else "sos eos"); the selection metrics are the ones at IoU 0.5."""
    dataset = dataset_loader.dataset
    scene_list = dataset.scan_names
    corpus, object_id_to_name = prepare_corpus(dataset.raw_annotations)
    cap_model = getattr(model, "module", model)
    tokenizer = cap_model.tokenizer
    net_device = next(model.parameters()).device
    num_batches = len(dataset_loader)
    time_delta = SmoothedValue(window_size=10)
    model.eval()
    barrier()
    epoch_str = f"[{curr_epoch}/{args.max_epoch}]" if curr_epoch > 0 else ""
    candidates = OrderedDict()
    ious = {}                       # key -> IoU of the prompted proposal box (proposal mode)

    for curr_iter, batch in enumerate(dataset_loader):
        start_time = time.time()
        model_input = {k: (batch[k].to(net_device, non_blocking=True) if torch.is_tensor(batch[k]) else batch[k])
                       for k in MODEL_KEYS if k in batch}
        # each rank captions its own shard (the unwrapped module, no DDP); shards are merged after the loop
        outputs = cap_model(model_input, is_eval=True, task_name="dense-cap")
        output_ids = outputs["output_ids"].detach().cpu()                  # [B, Kobj, L]
        object_ids = batch["object_ids"].cpu()
        prompt_obj_mask = batch["prompt_obj_mask"].cpu().bool()
        scan_idx = batch["scan_idx"].cpu().tolist()
        prompt_iou = batch["prompt_iou"].cpu() if "prompt_iou" in batch else None
        B, Kobj, L = output_ids.shape
        flat = tokenizer.batch_decode(output_ids.reshape(B * Kobj, L), skip_special_tokens=True,
                                      clean_up_tokenization_spaces=False)
        flat = [clean_answer(x) for x in flat]
        ptr = 0
        for b in range(B):
            scene_name = scene_list[int(scan_idx[b])]
            for k in range(Kobj):
                pred = flat[ptr].strip()
                ptr += 1
                obj_id = int(object_ids[b, k])
                if not bool(prompt_obj_mask[b, k]) or obj_id < 0:
                    continue
                key = f"{scene_name}|{obj_id}|{object_id_to_name[f'{scene_name}|{obj_id}']}"
                candidates[key] = [f"sos {pred} eos" if pred else "sos eos"]
                if prompt_iou is not None:
                    ious[key] = float(prompt_iou[b, k])
        time_delta.update(time.time() - start_time)
        if is_primary() and curr_iter % args.log_every == 0:
            mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
            logout(f"Evaluate {epoch_str}; Batch [{curr_iter}/{num_batches}]; Iter {curr_train_iter}; "
                   f"Time {time_delta.avg:0.2f}; Mem {mem_mb:0.2f}MB")
        barrier()

    if is_distributed():
        gathered = [None] * get_world_size()
        torch.distributed.all_gather_object(gathered, (candidates, ious))
        candidates, ious = OrderedDict(), {}
        for c, i in gathered:
            candidates.update(c)
            ious.update(i)

    total_captions = len(corpus)
    missing = corpus.keys() - candidates.keys()
    for k in missing:
        candidates[k] = ["sos eos"]
    candidates = OrderedDict((k, v) for k, v in sorted(candidates.items()) if not k.endswith("unknown"))
    ordered_corpus = OrderedDict((k, corpus[k]) for k in candidates)
    per_caption, message, eval_metric = score_captions(ordered_corpus, candidates)
    if args.densecap_proposal_dir:
        msgs = ["---- captions of the matched proposals, not IoU-gated ----", message]
        for thr in (0.25, 0.5):
            gated = OrderedDict((k, v if ious.get(k, 0.0) >= thr else ["sos eos"]) for k, v in candidates.items())
            sp, m, em = score_captions(ordered_corpus, gated)
            recall = sum(ious.get(k, 0.0) >= thr for k in candidates) / max(len(candidates), 1)
            msgs += [f"---- Mask3D proposals @IoU {thr} (proposal recall {recall:.4f}) ----", m]
            if thr == 0.5:
                per_caption, eval_metric = sp, em
        message = "\n".join(msgs)

    if is_primary():
        logout("\n----------------------Evaluation-----------------------\n"
               f"INFO: evaluated objects: [{total_captions - len(missing)} / {total_captions}]")
        logout(message)
        os.makedirs(args.checkpoint_dir, exist_ok=True)
        pred_gt = {key: {"pred": candidates[key], "gt": ordered_corpus[key], "iou": ious.get(key),
                         "score": {name: vals[i] for name, vals in per_caption.items()}}
                   for i, key in enumerate(candidates)}
        with open(os.path.join(args.checkpoint_dir, dataset.task_name + "_densecap_pred_gt_val.json"), "w") as f:
            json.dump(pred_gt, f, indent=4)
    return eval_metric
