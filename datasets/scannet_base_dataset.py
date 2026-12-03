# Copyright (c) Facebook, Inc. and its affiliates.
"""ScanNet scene loader shared by all datasets (modified from VoteNet / 3DETR / LL3DA).

Every scene is either one ``<scene>.npz`` (arrays aligned_vert, ins_label, sem_label, aligned_bbox, spt) or the
LL3DA-style files ``<scene>_aligned_vert.npy``, ``_ins_label.npy``, ``_sem_label.npy``, ``_aligned_bbox.npy`` and
``_spt.npy`` (superpoint ids).  All points are kept: the tokenizer voxelizes internally.
"""
import os

import numpy as np
from torch.utils.data import Dataset

import libs.lib_utils as pc_util
from libs.lib_spts import num_to_natural_numpy
from libs.lib_utils import scale_points, shift_scale_points

MEAN_COLOR_RGB = np.array([109.8, 97.2, 83.8])
DATASET_METADATA_DIR = os.path.join(".", "datasets", "scannet", "meta_data")


class ScanNetBaseDataset(Dataset):
    def __init__(self, args, dataset_config, split_set="train", use_color=False, use_normal=False, use_height=False,
                 augment=False):
        assert split_set in ["train", "val", "test"]
        self.dataset_config = dataset_config
        self.data_path = args.root_dir
        all_scan_names = {os.path.basename(x)[0:12] for x in os.listdir(self.data_path) if x.startswith("scene")}
        with open(os.path.join(DATASET_METADATA_DIR, f"scannetv2_{split_set}.txt"), "r") as f:
            self.scan_names = f.read().splitlines()
        num_scans = len(self.scan_names)
        self.scan_names = [s for s in self.scan_names if s in all_scan_names]
        print(f"kept {len(self.scan_names)} scans out of {num_scans}")
        self.use_color = use_color
        self.use_normal = use_normal
        self.use_height = use_height
        self.augment = augment
        self.center_normalizing_range = [np.zeros((1, 3), dtype=np.float32), np.ones((1, 3), dtype=np.float32)]

    def __len__(self):
        return len(self.scan_names)

    def _load_scene(self, scan_name):
        base = os.path.join(self.data_path, scan_name)
        if os.path.exists(base + ".npz"):
            z = np.load(base + ".npz")
            return (z["aligned_vert"].astype(np.float32), z["ins_label"], z["sem_label"], z["aligned_bbox"],
                    z["spt"].reshape(-1))
        return (np.load(base + "_aligned_vert.npy"), np.load(base + "_ins_label.npy"),
                np.load(base + "_sem_label.npy"), np.load(base + "_aligned_bbox.npy"),
                np.load(base + "_spt.npy").reshape(-1))

    def _get_scan_data(self, scan_name):
        mesh_vertices, instance_labels, semantic_labels, instance_bboxes, spt_labels = self._load_scene(scan_name)
        spt_labels = num_to_natural_numpy(spt_labels, void_number=-1)

        # point features: xyz, (rgb), (normal), (height above the floor)
        if self.use_color:
            point_cloud = mesh_vertices[:, 0:6]
            point_cloud[:, 3:] = (point_cloud[:, 3:] - MEAN_COLOR_RGB) / 256.0
        else:
            point_cloud = mesh_vertices[:, 0:3]
        if self.use_normal:
            point_cloud = np.concatenate([point_cloud, mesh_vertices[:, 6:9]], 1)
        if self.use_height:
            floor_height = np.percentile(point_cloud[:, 2], 0.99)
            point_cloud = np.concatenate([point_cloud, np.expand_dims(point_cloud[:, 2] - floor_height, 1)], 1)

        # boxes (axis aligned: centre + size), padded to max_num_obj
        max_num_obj = self.dataset_config.max_num_obj
        target_bboxes = np.zeros((max_num_obj, 6), dtype=np.float32)
        target_bboxes_mask = np.zeros((max_num_obj,), dtype=np.float32)
        object_ids = np.zeros((max_num_obj,), dtype=np.int64)
        target_bboxes_mask[0: instance_bboxes.shape[0]] = 1
        target_bboxes[0: instance_bboxes.shape[0], :] = instance_bboxes[:, 0:6]
        object_ids[:instance_bboxes.shape[0]] = instance_bboxes[:, -1]
        spt_labels = num_to_natural_numpy(spt_labels)

        if self.augment:
            if np.random.random() > 0.5:      # flip along the YZ plane
                point_cloud[:, 0] = -1 * point_cloud[:, 0]
                target_bboxes[:, 0] = -1 * target_bboxes[:, 0]
            if np.random.random() > 0.5:      # flip along the XZ plane
                point_cloud[:, 1] = -1 * point_cloud[:, 1]
                target_bboxes[:, 1] = -1 * target_bboxes[:, 1]
            rot_angle = (np.random.random() * np.pi / 18) - np.pi / 36   # rotation about z, -5 ~ +5 degrees
            rot_mat = pc_util.rotz(rot_angle)
            point_cloud[:, 0:3] = np.dot(point_cloud[:, 0:3], np.transpose(rot_mat))
            target_bboxes = self.dataset_config.rotate_aligned_boxes(target_bboxes, rot_mat)

        raw_sizes = target_bboxes[:, 3:6]
        point_cloud_dims_min = point_cloud[..., :3].min(axis=0)
        point_cloud_dims_max = point_cloud[..., :3].max(axis=0)
        box_centers = target_bboxes.astype(np.float32)[:, 0:3]
        box_centers_normalized = shift_scale_points(
            box_centers[None, ...], src_range=[point_cloud_dims_min[None, ...], point_cloud_dims_max[None, ...]],
            dst_range=self.center_normalizing_range).squeeze(0) * target_bboxes_mask[..., None]
        mult_factor = point_cloud_dims_max - point_cloud_dims_min
        box_sizes_normalized = scale_points(raw_sizes.astype(np.float32)[None, ...],
                                            mult_factor=1.0 / mult_factor[None, ...]).squeeze(0)

        return {
            "point_clouds": point_cloud.astype(np.float32),
            "spts": spt_labels[:, None].astype(np.int64),
            "gt_box_centers": box_centers.astype(np.float32),
            "gt_box_centers_normalized": box_centers_normalized.astype(np.float32),
            "gt_box_sizes_normalized": box_sizes_normalized.astype(np.float32),
            "gt_box_present": target_bboxes_mask.astype(np.float32),
            "gt_object_ids": object_ids.astype(np.int64),
            "point_cloud_dims_min": point_cloud_dims_min.astype(np.float32),
            "point_cloud_dims_max": point_cloud_dims_max.astype(np.float32),
            "gt_sem_cls_label": semantic_labels,
            "gt_ins_cls_label": instance_labels.astype(np.int64),
        }

    def __getitem__(self, idx):
        ret_dict = self._get_scan_data(self.scan_names[idx])
        ret_dict["scan_idx"] = np.array(idx).astype(np.int64)
        return ret_dict
