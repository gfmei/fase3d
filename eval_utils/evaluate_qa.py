import json
import os
import time
from collections import OrderedDict

import torch
import torch.distributed as dist

from eval_utils.helper import exact_match_any_ref, normalize_answer, refined_match_any_ref, score_captions
from libs.dist import barrier, is_distributed, is_primary
from libs.misc import SmoothedValue

MODEL_KEYS = ("point_clouds", "spts", "instruction", "instruction_mask", "scan_idx", "point_cloud_dims_min",
              "point_cloud_dims_max", "prompt_data", "prompt_mask", "prompt_type", "prompt_obj_mask", "object_ids")


def _all_gather_object(obj):
    if not is_distributed():
        return [obj]
    gathered = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(gathered, obj)
    return gathered


@torch.no_grad()
def evaluate(args, curr_epoch, model, dataset_config, dataset_loader, logout=print, curr_train_iter=-1):
    """Answer every question, then score BLEU / CIDEr / ROUGE-L / METEOR and exact match (EM, refined EM).
    With --ll3da_eval 1 the n-gram metrics use the raw references and predictions (LL3DA protocol); otherwise both
    sides are normalized.  EM always uses normalized answers."""
    annotations = dataset_loader.dataset.annotations
    corpus = OrderedDict(("-".join((ann["question_id"], ann["question"])), ann["answers"]) for ann in annotations)
    candidates = OrderedDict()
    device = next(model.parameters()).device
    num_batches = len(dataset_loader)
    time_delta = SmoothedValue(window_size=10)
    model.eval()
    barrier()
    epoch_str = f"[{curr_epoch}/{args.max_epoch}]" if curr_epoch > 0 else ""

    for curr_iter, batch in enumerate(dataset_loader):
        t0 = time.time()
        model_input = {k: (batch[k].to(device, non_blocking=True) if torch.is_tensor(batch[k]) else batch[k])
                       for k in MODEL_KEYS if k in batch}
        outputs = model(model_input, is_eval=True, task_name="qa")
        local_answers = outputs["output_text"]
        local_scan_idx = batch["scan_idx"].detach().cpu().tolist()
        for ans_list, idx_list in zip(_all_gather_object(local_answers), _all_gather_object(local_scan_idx)):
            for pred, scan_i in zip(ans_list, idx_list):
                ann = annotations[int(scan_i)]
                candidates["-".join((ann["question_id"], ann["question"]))] = [" ".join(str(pred).strip().split())]
        time_delta.update(time.time() - t0)
        if is_primary() and curr_iter % args.log_every == 0:
            mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
            logout(f"Evaluate {epoch_str}; Batch [{curr_iter}/{num_batches}]; Evaluating on iter: {curr_train_iter}; "
                   f"Iter time {time_delta.avg:0.2f}; Mem {mem_mb:0.2f}MB")
        barrier()

    norm_candidates = OrderedDict((k, [normalize_answer(v[0])]) for k, v in candidates.items())
    norm_corpus = OrderedDict((k, [normalize_answer(c) for c in corpus[k]]) for k in candidates)
    if bool(args.ll3da_eval):
        ng_corpus, ng_cands = OrderedDict((k, corpus[k]) for k in candidates), candidates
    else:
        ng_corpus, ng_cands = norm_corpus, norm_candidates
    per_caption, message, eval_metric = score_captions(ng_corpus, ng_cands, bleu_mode=str(args.qa_bleu))
    em = [float(exact_match_any_ref(norm_candidates[k][0], norm_corpus[k])) for k in candidates]
    em_ref = [float(refined_match_any_ref(norm_candidates[k][0], norm_corpus[k])) for k in candidates]
    eval_metric["EM"] = sum(em) / max(1, len(em))
    eval_metric["EM_refined"] = sum(em_ref) / max(1, len(em_ref))

    if is_primary():
        logout("\n----------------------Evaluation-----------------------\n")
        logout(message)
        logout(f"[EM] {eval_metric['EM']:.4f}   [EM-refined] {eval_metric['EM_refined']:.4f}")
        tag = type(dataset_loader.dataset).__module__.split(".")[-1]
        os.makedirs(args.checkpoint_dir, exist_ok=True)
        pred_gt = {key: {"pred": candidates[key], "gt": corpus[key], "EM": em[i],
                         "score": {name: vals[i] for name, vals in per_caption.items()}}
                   for i, key in enumerate(candidates)}
        with open(os.path.join(args.checkpoint_dir, f"{tag}_qa_pred_gt_val.json"), "w") as f:
            json.dump(pred_gt, f, indent=4)
    return eval_metric
