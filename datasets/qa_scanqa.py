"""ScanQA (``data/ScanQA/ScanQA_v1.0_{train,val}.json``)."""
import json
import os

from datasets.qa_base import QADataset


class Dataset(QADataset):
    has_objects = True

    def __init__(self, args, dataset_config, split_set="train", **kw):
        super().__init__(args, dataset_config, split_set=split_set, **kw)
        self.task_name = "scanqa"
        with open(os.path.join("data", "ScanQA", f"ScanQA_v1.0_{split_set}.json"), "r") as f:
            self.annotations = json.load(f)
        print(f"[ScanQA] {split_set}: {len(self.annotations)} questions / {len(self.scan_names)} scans")
