"""SQA3D (``data/SQA3D/sqa3d_{train,val,test}.json``): the situated prompt (situation + question) is the question,
``ref_captions`` are the answers.  ``--sqa3d_eval_split test`` evaluates on the test questions (ScanNet val scenes)."""
import json
import os

from datasets.qa_base import QADataset


class Dataset(QADataset):
    def __init__(self, args, dataset_config, split_set="train", **kw):
        super().__init__(args, dataset_config, split_set=split_set, **kw)
        self.task_name = "sqa3d"
        ann_split = str(args.sqa3d_eval_split) if split_set == "val" else split_set
        with open(os.path.join("data", "SQA3D", f"sqa3d_{ann_split}.json"), "r") as f:
            annotations = json.load(f)
        scans = set(self.scan_names)
        self.annotations = [a for a in annotations if a.get("scene_id") in scans]
        for i, ann in enumerate(self.annotations):
            ann["question"] = str(ann.get("prompt", ann.get("question", "")))
            ann["answers"] = ann.get("ref_captions", ann.get("answers", []))
            ann["object_ids"] = []
            # the evaluation keys every question by "question_id-question"
            ann["question_id"] = str(ann["question_id"]) if ann.get("question_id") is not None \
                else f"sqa-{ann_split}-{i}"
        print(f"[SQA3D] {ann_split}: {len(self.annotations)} questions / {len(self.scan_names)} scans")
