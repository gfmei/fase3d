"""Shared question-answering dataset (ScanQA / SQA3D): one question per sample, no object prompt."""
import random
from typing import Optional

import numpy as np
from transformers import AutoTokenizer

from datasets.scannet_base_dataset import ScanNetBaseDataset
from datasets.task_prompts import QA_TEMPLATES, SPECIAL_TOKENS, TASK_SYSTEM_PROMPTS, ensure_special_spans
from eval_utils.evaluate_qa import evaluate

IGNORE_INDEX = -100
NUM_PROMPT_POINTS = 8
MAX_QA_OBJECTS = 8


class QADataset(ScanNetBaseDataset):
    has_objects = False      # the annotations name the objects of every question

    def __init__(self, args, dataset_config, split_set="train", use_color=False, use_normal=False, use_height=False,
                 augment=False):
        super().__init__(args, dataset_config, split_set=split_set, use_color=use_color, use_normal=use_normal,
                         use_height=use_height, augment=augment)
        assert split_set in ["train", "val"]
        self.split = split_set
        self.eval_func = evaluate
        self.tokenizer = AutoTokenizer.from_pretrained(args.vocab, add_bos_token=False, trust_remote_code=True,
                                                       use_fast=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"
        self.tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})
        self._tok_cfg = dict(max_length=int(args.max_full_len), padding="max_length", truncation=True,
                             return_tensors="np", add_special_tokens=False)
        self.annotations = []

    @staticmethod
    def _normalize_answer(answer: str) -> str:
        answer = str(answer).strip().lower()
        return answer[:-1].strip() if answer.endswith(".") else answer

    def _render(self, instruction_text: str, answer_text: Optional[str]) -> str:
        messages = [{"role": "system", "content": TASK_SYSTEM_PROMPTS["qa"]},
                    {"role": "user", "content": instruction_text}]
        if answer_text is not None:
            messages.append({"role": "assistant", "content": str(answer_text).strip()})
        return self.tokenizer.apply_chat_template(messages, tokenize=False,
                                                  add_generation_prompt=answer_text is None)

    def _tokenize_qa(self, instruction_text: str, answer_text: Optional[str]):
        """Returns instruction ids / mask (generation prefix) and input ids / mask / labels (prefix + answer + eos;
        labels are -100 outside the answer)."""
        prefix_tok = self.tokenizer(self._render(instruction_text, None), **self._tok_cfg)
        instruction_ids = prefix_tok["input_ids"][0].astype(np.int64)
        instruction_mask = prefix_tok["attention_mask"][0].astype(np.int64)
        if answer_text is None:
            return (instruction_ids, instruction_mask, instruction_ids.copy(), instruction_mask.copy(),
                    np.full_like(instruction_ids, IGNORE_INDEX))
        prefix_len = int(instruction_mask.sum())
        eos = self.tokenizer.eos_token or ""
        full_text = self._render(instruction_text, answer_text)
        if not full_text.endswith(eos):
            full_text = full_text + eos
        full_tok = self.tokenizer(full_text, **self._tok_cfg)
        input_ids = full_tok["input_ids"][0].astype(np.int64)
        attention_mask = full_tok["attention_mask"][0].astype(np.int64)
        labels = np.full_like(input_ids, IGNORE_INDEX)
        labels[prefix_len:] = input_ids[prefix_len:]
        labels[attention_mask == 0] = IGNORE_INDEX
        return instruction_ids, instruction_mask, input_ids, attention_mask, labels

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx: int):
        ann = self.annotations[idx]
        scene_id = ann["scene_id"]
        ret = self._get_scan_data(scene_id)
        obj_ids = [int(o) for o in ann.get("object_ids", [])]
        answers = ann.get("answers", [""])
        answer = None
        if self.split == "train":
            answer = self._normalize_answer(random.choice(answers) if answers else "")
        template = random.choice(QA_TEMPLATES)
        instruction_text = ensure_special_spans(template.format(question=str(ann["question"]).strip()),
                                                has_prompt=True)
        instruction_ids, instruction_mask, input_ids, attention_mask, labels = self._tokenize_qa(
            instruction_text, answer)
        K = NUM_PROMPT_POINTS
        ret.update({
            "instruction": instruction_ids,
            "instruction_mask": instruction_mask,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "instruction_text": instruction_text,
            "target_text": answer,
            "task_name": "qa",
            # no object prompt for QA (empty prompt fields keep the batch layout shared with captioning)
            "prompt_data": np.zeros((1, K, 6), np.float32),
            "prompt_mask": np.zeros((1, K), np.float32),
            "prompt_obj_mask": np.zeros((1,), np.float32),
            "prompt_type": np.zeros((1,), np.int64),
            "object_ids": np.array([obj_ids[0] if obj_ids else -1], np.int64),
            "scene_id": scene_id,
            "scan_idx": np.int64(idx),
        })
        if self.has_objects:     # the objects of the question: target of the training-only KL attention loss
            oids = obj_ids[:MAX_QA_OBJECTS]
            ret["qa_object_ids"] = np.array(oids + [-1] * (MAX_QA_OBJECTS - len(oids)), np.int64)
        return ret
