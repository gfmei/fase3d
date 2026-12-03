"""ScanRefer dense captioning (``data/ScanRefer/ScanRefer_filtered_{train,val}.{json,txt}``).

Training: one referred object per sample, prompted by a click (one random object point, prob ``densecap_click_prob``)
or by its box.  The instruction text carries the object's box: "Target object location: <box>...</box>. ...".
Validation: every referred object of a scene is captioned, prompted by its GT box or, with ``--densecap_proposal_dir``,
by its matched Mask3D proposal (the evaluator gates the captions by the proposal IoU).
"""
import json
import os
import random
from collections import defaultdict
from typing import Dict, Optional, Tuple

import numpy as np
from transformers import AutoTokenizer

from datasets.scannet_base_dataset import ScanNetBaseDataset
from datasets.task_prompts import BOX_FORMAT, DENSECAP_TEMPLATES, SPECIAL_TOKENS, TASK_SYSTEM_PROMPTS
from eval_utils.evaluate_densecap import evaluate
from llms.template import render_prompt

IGNORE_INDEX = -100
NUM_PROMPT_POINTS = 8
# 8 unit-cube corner sign vectors -> box corners = centre + s * size
_CORNER_SIGNS = np.array([[dx, dy, dz] for dx in (-0.5, 0.5) for dy in (-0.5, 0.5) for dz in (-0.5, 0.5)],
                         dtype=np.float32)


class Dataset(ScanNetBaseDataset):
    # annotation source (Nr3D subclasses this): data/<ANN_DIR>/<ANN_STEM>.{json,txt}
    ANN_DIR = "ScanRefer"
    ANN_STEM = "ScanRefer_filtered_{split}"
    TASK_NAME = "scanrefer"
    LABEL = "ScanRefer"

    def __init__(self, args, dataset_config, split_set="train", use_color=False, use_normal=False, use_height=False,
                 augment=False):
        super().__init__(args, dataset_config, split_set=split_set, use_color=use_color, use_normal=use_normal,
                         use_height=use_height, augment=augment)
        assert split_set in ["train", "val"]
        self.task_name = self.TASK_NAME
        self.split = split_set
        self.grid_size_3d = float(args.grid_size_3d)
        self.eval_func = evaluate
        self.max_prompts = int(args.max_prompts)
        self.click_prob = float(args.densecap_click_prob)
        self.proposal_dir = str(args.densecap_proposal_dir or "") if split_set == "val" else ""
        self.proposal_nms = float(args.densecap_proposal_nms)
        # proposal -> GT assignment: "exclusive" (each proposal serves only its best-IoU GT object, Scan2Cap) or
        # "best" (every GT object takes its best-IoU proposal)
        self.proposal_match = str(args.densecap_proposal_match)
        self.system_prompt = TASK_SYSTEM_PROMPTS["dense-cap"]

        self.tokenizer = AutoTokenizer.from_pretrained(args.vocab, add_bos_token=False, trust_remote_code=True,
                                                       use_fast=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"
        self.tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})
        self._tok_cfg = dict(max_length=int(args.max_full_len), padding="max_length", truncation=True,
                             return_tensors="np", add_special_tokens=False)

        stem = os.path.join("data", self.ANN_DIR, self.ANN_STEM.format(split=split_set))
        with open(stem + ".json", "r") as f:
            annotations = json.load(f)
        with open(stem + ".txt", "r") as f:
            scan_names = f.read().splitlines()
        root = args.root_dir
        avail = {s for s in scan_names if s and (os.path.exists(os.path.join(root, f"{s}.npz")) or
                                                  os.path.exists(os.path.join(root, f"{s}_aligned_vert.npy")))}
        self.scan_names = [s for s in scan_names if s in avail]
        annotations = [a for a in annotations if str(a.get("scene_id")) in avail]
        self.raw_annotations = annotations      # the reference captions (evaluation corpus)

        if split_set == "train":
            self.annotations = annotations
        else:   # one sample per scene, captioning every referred object
            self.scene2obj = defaultdict(set)
            for ann in annotations:
                self.scene2obj[str(ann["scene_id"])].add(int(ann["object_id"]))
            self.scene2obj = {k: sorted(v) for k, v in self.scene2obj.items()}
            self.annotations = [{"scene_id": sid} for sid in self.scan_names]
        print(f"[{self.LABEL}] {split_set}: {len(self.annotations)} samples / {len(self.scan_names)} scans")

    # ------------------------------------------------------------
    # geometry
    # ------------------------------------------------------------
    def _gt_box_normalized(self, ret: Dict, obj_id: int):
        sel = (np.asarray(ret["gt_object_ids"], np.int64) == int(obj_id)) & \
              (np.asarray(ret["gt_box_present"], np.float32) > 0.5)
        if not np.any(sel):
            return None
        return (np.asarray(ret["gt_box_centers_normalized"])[sel][0].astype(np.float32),
                np.asarray(ret["gt_box_sizes_normalized"])[sel][0].astype(np.float32))

    def _encode_box_coords(self, obj_id: int, ret: Dict) -> str:
        """The object's box (centre, size) in the [0, grid_size] frame, as text."""
        override = ret.get("_box_text_override")
        if override is not None and int(obj_id) in override:
            return override[int(obj_id)]
        sel = (np.asarray(ret["gt_object_ids"], np.int64) == int(obj_id)) & \
              (np.asarray(ret["gt_box_present"], np.float32) > 0.5)
        if not np.any(sel):
            return ""
        box = np.concatenate([ret["gt_box_centers_normalized"], ret["gt_box_sizes_normalized"]], axis=1)[sel]
        return " ".join(BOX_FORMAT.format(*b) for b in (box * self.grid_size_3d).astype(np.float32))

    def _xyz_to_grid(self, xyz: np.ndarray, ret: Dict) -> np.ndarray:
        mn = np.asarray(ret["point_cloud_dims_min"], np.float32).reshape(1, 3)
        mx = np.asarray(ret["point_cloud_dims_max"], np.float32).reshape(1, 3)
        xyz = np.asarray(xyz, np.float32).reshape(-1, 3)
        return ((xyz - mn) / np.maximum(mx - mn, 1e-6) * self.grid_size_3d).astype(np.float32)

    def _points_in_object(self, ret: Dict, obj_id: int) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """xyz / rgb of the object's points (instance label = object id + 1; falls back to the points inside its
        GT box)."""
        pc = np.asarray(ret["point_clouds"])
        inst = np.asarray(ret["gt_ins_cls_label"]).reshape(-1)
        sel = inst == (int(obj_id) + 1)
        if not np.any(sel):
            box = self._gt_box_normalized(ret, obj_id)
            if box is None:
                return None, None
            c, s = box
            mn = np.asarray(ret["point_cloud_dims_min"], np.float32).reshape(1, 3)
            mx = np.asarray(ret["point_cloud_dims_max"], np.float32).reshape(1, 3)
            xyz_n = (pc[:, :3].astype(np.float32) - mn) / np.maximum(mx - mn, 1e-6)
            sel = ((xyz_n >= (c - 0.5 * s)[None]) & (xyz_n <= (c + 0.5 * s)[None])).all(axis=1)
            if not np.any(sel):
                sel = np.zeros((xyz_n.shape[0],), dtype=bool)
                sel[np.argsort(((xyz_n - c[None]) ** 2).sum(axis=1))[:128]] = True
        idx = np.where(sel)[0]
        rgb = pc[idx, 3:6].astype(np.float32) if pc.shape[1] >= 6 else np.zeros((idx.size, 3), np.float32)
        return pc[idx, :3].astype(np.float32), rgb

    def _object_bbox_abs(self, ret: Dict, obj_id: int) -> np.ndarray:
        """Metric axis-aligned box [centre(3), size(3)] of the object's own points (the visual-prompt box)."""
        pts, _ = self._points_in_object(ret, obj_id)
        if pts is None or pts.shape[0] == 0:
            return np.zeros(6, np.float32)
        pmin, pmax = pts.min(0), pts.max(0)
        return np.concatenate([(pmin + pmax) * 0.5, (pmax - pmin)]).astype(np.float32)

    def _build_prompt(self, ret: Dict, obj_id: int, is_click: bool) -> Tuple[np.ndarray, np.ndarray]:
        """[Kp,6] grid-frame prompt points (xyz + rgb) and mask: a click is one random object point, a box prompt
        its 8 GT box corners with the mean object colour.  The model uses the centroid as the object centre."""
        K = NUM_PROMPT_POINTS
        out = np.zeros((K, 6), np.float32)
        mask = np.zeros((K,), np.float32)
        pts_xyz, pts_rgb = self._points_in_object(ret, obj_id)
        if pts_xyz is None or pts_xyz.shape[0] == 0:
            return out, mask
        box = None if is_click else self._gt_box_normalized(ret, obj_id)
        if box is None:                      # click (or no GT box)
            j = int(np.random.randint(pts_xyz.shape[0]))
            out[0, :3] = self._xyz_to_grid(pts_xyz[j][None], ret)[0]
            out[0, 3:] = pts_rgb[j]
            mask[0] = 1.0
            return out, mask
        c, s = box
        corners = ((c[None] + _CORNER_SIGNS * s[None]) * self.grid_size_3d).astype(np.float32)
        take = min(K, 8)
        out[:take, :3] = corners[:take]
        out[:take, 3:] = pts_rgb.mean(0)[None] if pts_rgb.shape[0] else 0.0
        mask[:take] = 1.0
        return out, mask

    def _build_prompt_from_box(self, ret: Dict, box: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Box prompt for a metric box (Mask3D proposal), same layout as the GT box prompt."""
        from datasets.densecap_proposals import box_normalized
        K = NUM_PROMPT_POINTS
        out = np.zeros((K, 6), np.float32)
        mask = np.zeros((K,), np.float32)
        c_n, s_n = box_normalized(np.asarray(box, np.float64), ret)
        corners = ((c_n[None] + _CORNER_SIGNS * s_n[None]) * self.grid_size_3d).astype(np.float32)
        pc = np.asarray(ret["point_clouds"])
        inside = (np.abs(pc[:, :3] - box[None, :3]) <= box[None, 3:6] / 2 + 1e-6).all(1)
        mcol = pc[inside, 3:6].mean(0).astype(np.float32) if inside.any() and pc.shape[1] >= 6 \
            else np.zeros(3, np.float32)
        take = min(K, 8)
        out[:take, :3] = corners[:take]
        out[:take, 3:] = mcol[None]
        mask[:take] = 1.0
        return out, mask

    # ------------------------------------------------------------
    # text
    # ------------------------------------------------------------
    def _instruction(self, ret: Dict, obj_id: Optional[int], template: str) -> str:
        if obj_id is not None:
            box = self._encode_box_coords(obj_id, ret)
            if box:
                return f"Target object location: {box}. {template}"
        return template

    def _tokenize(self, instruction_text: str, answer_text: Optional[str]):
        """Returns instruction ids / mask (generation prefix) and input ids / mask / labels (prefix + caption + eos;
        labels are -100 outside the caption).  The prefix is a token prefix of the full sequence."""
        prefix_tok = self.tokenizer(render_prompt(instruction_text, None, system=self.system_prompt), **self._tok_cfg)
        instruction_ids = prefix_tok["input_ids"][0].astype(np.int64)
        instruction_mask = prefix_tok["attention_mask"][0].astype(np.int64)
        if answer_text is None:
            return (instruction_ids, instruction_mask, instruction_ids.copy(), instruction_mask.copy(),
                    np.full_like(instruction_ids, IGNORE_INDEX))
        prefix_len = int(instruction_mask.sum())
        eos = self.tokenizer.eos_token or ""
        full_text = render_prompt(instruction_text, answer_text, system=self.system_prompt)
        if not full_text.endswith(eos):
            full_text = full_text + eos
        full_tok = self.tokenizer(full_text, **self._tok_cfg)
        input_ids = full_tok["input_ids"][0].astype(np.int64)
        attention_mask = full_tok["attention_mask"][0].astype(np.int64)
        labels = np.full_like(input_ids, IGNORE_INDEX)
        labels[prefix_len:] = input_ids[prefix_len:]
        labels[attention_mask == 0] = IGNORE_INDEX
        return instruction_ids, instruction_mask, input_ids, attention_mask, labels

    # ------------------------------------------------------------
    # dataset
    # ------------------------------------------------------------
    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        ann = self.annotations[idx]
        scene_id = ann["scene_id"]
        ret = self._get_scan_data(scene_id)
        if self.split == "train":
            return self._train_item(ret, ann, scene_id, idx)
        return self._val_item(ret, scene_id, idx)

    def _train_item(self, ret, ann, scene_id, idx):
        obj_id = int(ann["object_id"])
        is_click = random.random() < self.click_prob
        pd, pm = self._build_prompt(ret, obj_id, is_click=is_click)
        instruction_text = self._instruction(ret, obj_id, random.choice(DENSECAP_TEMPLATES))
        target_text = " ".join(ann.get("token", [])) or None
        instruction_ids, instruction_mask, input_ids, attention_mask, labels = \
            self._tokenize(instruction_text, target_text)
        ret.update({
            "instruction": instruction_ids,
            "instruction_mask": instruction_mask,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "instruction_text": instruction_text,
            "target_text": target_text,
            "task_name": "dense-cap",
            "prompt_data": pd[None],
            "prompt_mask": pm[None],
            "prompt_bbox": self._object_bbox_abs(ret, obj_id),
            "prompt_obj_mask": np.array([1.0 if pm.sum() > 0 else 0.0], np.float32),
            "prompt_type": np.array([1 if is_click else 0], dtype=np.int64),
            "object_ids": np.array([obj_id], dtype=np.int64),
            "scene_id": scene_id,
            "scan_idx": np.int64(idx),
        })
        return ret

    def _val_item(self, ret, scene_id, idx):
        obj_ids = self.scene2obj.get(scene_id, [])[: self.max_prompts]
        Kmax, Kp = self.max_prompts, NUM_PROMPT_POINTS
        pd = np.zeros((Kmax, Kp, 6), np.float32)
        pm = np.zeros((Kmax, Kp), np.float32)
        pom = np.zeros((Kmax,), np.float32)
        object_ids = np.full((Kmax,), -1, np.int64)
        pbbox = np.zeros((Kmax, 6), np.float32)
        piou = np.ones((Kmax,), np.float32)                 # GT-box prompts: IoU 1
        props = excl = None
        if self.proposal_dir:
            from datasets.densecap_proposals import (ExclusiveMatcher, box_normalized, gt_box_metric, match,
                                                     scene_proposals)
            props = scene_proposals(self.proposal_dir, scene_id, self.proposal_nms)
            excl = ExclusiveMatcher(ret, props) if self.proposal_match == "exclusive" else None
            ret["_box_text_override"] = {}
        for i, oid in enumerate(obj_ids):
            cur_pd, cur_pm = self._build_prompt(ret, int(oid), is_click=False)
            pbbox[i] = self._object_bbox_abs(ret, int(oid))
            if props is not None:
                pbox, iou = excl(int(oid)) if excl is not None else match(gt_box_metric(ret, int(oid)), props)
                piou[i] = iou
                if pbox is not None:                          # caption the matched proposal
                    cur_pd, cur_pm = self._build_prompt_from_box(ret, pbox)
                    pbbox[i] = pbox.astype(np.float32)
                    c_n, s_n = box_normalized(pbox, ret)
                    ret["_box_text_override"][int(oid)] = BOX_FORMAT.format(
                        *(np.concatenate([c_n, s_n]) * self.grid_size_3d).astype(np.float32))
            pd[i], pm[i] = cur_pd, cur_pm
            pom[i] = 1.0 if cur_pm.sum() > 0 else 0.0
            object_ids[i] = int(oid)

        # one instruction per object (its own box in the text); padded rows keep the plain instruction
        template = DENSECAP_TEMPLATES[0]
        instruction_text = self._instruction(ret, None, template)
        instruction_ids, instruction_mask, _, _, _ = self._tokenize(instruction_text, None)
        Ti = instruction_ids.shape[0]
        obj_instr = np.tile(instruction_ids[None], (Kmax, 1))
        obj_mask = np.tile(instruction_mask[None], (Kmax, 1))
        for i, oid in enumerate(obj_ids):
            ids_i, msk_i, _, _, _ = self._tokenize(self._instruction(ret, int(oid), template), None)
            obj_instr[i, :Ti], obj_mask[i, :Ti] = ids_i[:Ti], msk_i[:Ti]
        ret.pop("_box_text_override", None)
        ret.update({
            "instruction": instruction_ids,
            "instruction_mask": instruction_mask,
            "obj_instruction": obj_instr,
            "obj_instruction_mask": obj_mask,
            "instruction_text": instruction_text,
            "target_text": None,
            "task_name": "dense-cap",
            "prompt_data": pd,
            "prompt_mask": pm,
            "prompt_bbox": pbbox,
            "prompt_obj_mask": pom,
            "prompt_type": np.zeros((Kmax,), np.int64),
            "object_ids": object_ids,
            "prompt_iou": piou,
            "scene_id": scene_id,
            "scan_idx": np.int64(idx),
        })
        return ret
