"""Fase3D: encoder-free 3D large multimodal model.

    points --SpTokenizer--> scene tokens --projector--> LLM input
    LLM input = [visual prompt (9 tokens, object-level tasks only)] [scene tokens (256)] [text]

The language model is the text decoder of Qwen2.5-VL (its 2D vision tower is unused), adapted with LoRA.
Training-only components (dropped at inference): KL attention grounding, prompt <-> object grounding with a
localization head, and the soft-CRF grouping loss.
"""
from contextlib import nullcontext
from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoTokenizer

from llms import fourier_lora
from llms.filter import clean_answer
from llms.lora import DEFAULT_TARGETS, apply_lora
from models import kl_attention, rope3d
from models.losses import prompt_ground_loss, soft_crf_loss
from models.pcd_model.sptokenizer import SpTokenizer
from models.vprompt import CLICK_BOX_SIZE, KIND_BOX, KIND_CLICK, VisualPromptEncoder

# generation lengths per task (dense captions / QA answers fit well under these)
MAX_NEW_TOKENS = {"dense-cap": 64, "qa": 16}


def language_stack(vlm: nn.Module) -> nn.Module:
    """The text decoder of the VLM (the module holding ``.layers``)."""
    for path in ("model.language_model", "language_model", "model"):
        obj = vlm
        for a in path.split("."):
            obj = getattr(obj, a, None)
            if obj is None:
                break
        if obj is not None and hasattr(obj, "layers"):
            return obj
    raise RuntimeError("could not locate the decoder layers of the language model")


def prompt_points_to_metric(p_xyz, batch, grid_size, scene_coords, scene_mask):
    """Map prompt points from the dataset's [0, grid_size] grid frame to the metric frame of the scene tokens."""
    dev = p_xyz.device
    xyz = p_xyz[..., :3]
    pcd_min, pcd_max = batch.get("point_cloud_dims_min"), batch.get("point_cloud_dims_max")
    if pcd_min is not None and pcd_max is not None:
        mn = torch.as_tensor(pcd_min, device=dev, dtype=xyz.dtype)
        mx = torch.as_tensor(pcd_max, device=dev, dtype=xyz.dtype)
    else:
        big = torch.finfo(scene_coords.dtype).max / 4
        v = scene_mask.bool().unsqueeze(-1)
        mn = torch.where(v, scene_coords, torch.full_like(scene_coords, big)).amin(1)
        mx = torch.where(v, scene_coords, torch.full_like(scene_coords, -big)).amax(1)
    while mn.dim() < xyz.dim():
        mn, mx = mn.unsqueeze(-2), mx.unsqueeze(-2)
    return (xyz / float(grid_size)) * (mx - mn).clamp_min(1e-6) + mn


class Fase3D(nn.Module):
    def __init__(self, cfgs):
        super().__init__()
        self.cfgs = cfgs
        self.amp_mode = str(cfgs.amp).lower()
        self.n_vtoks = int(cfgs.num_tokens)
        self._config_llm()

        # ---- encoder-free tokenizer (conv width hidden/4, projected up to the LLM width by tok_up) ----
        sp_c_out = self.hidden_size // 4
        self.vision_tower = SpTokenizer(
            coord_in=3, c_in=cfgs.in_dim, c_out=sp_c_out, target_tokens=self.n_vtoks,
            fine_voxel=float(cfgs.voxel_size), kernel=[int(k) for k in str(cfgs.sp_kernel).split(",")],
            superpoint_pool=bool(cfgs.superpoint_pool),
            fft_mixer=bool(cfgs.fft_mixer), fft_window=int(cfgs.fft_window), fft_layers=int(cfgs.fft_layers),
            fft_qk_gate=bool(cfgs.fft_qk_gate),
            graph_k=int(cfgs.graph_k), graph_window=int(cfgs.graph_window), graph_stride=int(cfgs.graph_stride))
        self.tok_up = nn.Linear(sp_c_out, self.hidden_size)
        embed_dim = int(cfgs.embed_dim)
        self.vision_projector = nn.Sequential(
            nn.RMSNorm(self.hidden_size), nn.Linear(self.hidden_size, embed_dim), nn.GELU(),
            nn.RMSNorm(embed_dim), nn.Linear(embed_dim, self.hidden_size))
        n_tok = sum(p.numel() for p in self.vision_tower.parameters()) + sum(p.numel() for p in self.tok_up.parameters())
        print(f"[fase3d] tokenizer {n_tok / 1e6:.2f}M params -> {self.n_vtoks} tokens", flush=True)

        # ---- object prompt: highlight + training-only prompt <-> object grounding ----
        self.highlight = bool(cfgs.highlight)
        self.highlight_k = int(cfgs.highlight_k)
        self.highlight_embed = nn.Parameter(torch.randn(self.hidden_size) * 0.02)
        self.ground_weight = float(cfgs.ground_weight)
        self.ground_hard_neg = int(cfgs.ground_hard_neg)
        self.loc_head_weight = float(cfgs.loc_head_weight)
        if self.loc_head_weight > 0.0:
            self.loc_head = nn.Sequential(nn.Linear(self.hidden_size, self.hidden_size // 4), nn.GELU(),
                                          nn.Linear(self.hidden_size // 4, 3))
        self._ground_ctx = None

        # ---- visual prompt (box / click): 1 geometry + 8 octant tokens placed first ----
        self.vprompt = VisualPromptEncoder(self.hidden_size)
        self.vision_tower.return_fine = True
        self._fine_cache = None
        self._scene_frame = None

        # ---- KL attention grounding (training only) ----
        self.kl_weight = float(cfgs.kl_weight)
        self.kl_smooth = float(cfgs.kl_smooth)
        self._kl_mods = []
        if self.kl_weight > 0.0:
            layers = kl_attention.parse_layers(cfgs.kl_layers, len(self.lm.layers))
            self._kl_mods = kl_attention.install(self.lm, layers=layers)
            print(f"[fase3d] KL attention: weight {self.kl_weight}, layers {layers[0]}-{layers[-1]}", flush=True)

        # ---- 3D RoPE on the [visual prompt][scene tokens] prefix (tokenizer coordinate PE off) ----
        self.use_rope3d = bool(cfgs.rope3d)
        self.rope3d_res = float(cfgs.rope3d_res)
        self._rope3d_rot = self._rope3d_ctx = self._rope3d_pbox = None
        if self.use_rope3d:
            self._rope3d_rot = rope3d.install(self.lm)
            self.vision_tower.use_coord_pe = False

        # ---- soft-CRF heads (training only) ----
        self.softcrf_weight = float(cfgs.softcrf_weight)
        if self.softcrf_weight > 0.0:
            d = int(cfgs.softcrf_dim)
            self.sem_classes = int(cfgs.sem_classes)
            self.to_proto = nn.Linear(self.hidden_size, d)
            self.to_sem = nn.Linear(self.hidden_size, d)
            self.sem_protos = nn.Parameter(F.normalize(torch.randn(self.sem_classes, d), dim=-1))
        self._voxel_cache = {}

    # ------------------------------------------------------------------
    # language model
    # ------------------------------------------------------------------
    def _config_llm(self):
        cfgs = self.cfgs
        self.tokenizer = AutoTokenizer.from_pretrained(cfgs.vocab, trust_remote_code=True, use_fast=True)
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(self.amp_mode, torch.float32)
        # the full VLM is loaded and used text-only (inputs_embeds, no pixel_values)
        self.llm = AutoModelForImageTextToText.from_pretrained(
            cfgs.vocab, trust_remote_code=True, torch_dtype=dtype, low_cpu_mem_usage=True, device_map=None)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"
        cfg = self.llm.config
        hs = getattr(cfg, "hidden_size", None) or getattr(getattr(cfg, "text_config", cfg), "hidden_size", None)
        self.hidden_size = int(hs or self.llm.get_input_embeddings().weight.shape[1])

        for p in self.llm.parameters():
            p.requires_grad_(False)
        targets = [t.strip() for t in str(cfgs.lora_targets).split(",") if t.strip()] or list(DEFAULT_TARGETS)
        lora_layers = apply_lora(self.lm, cfgs.lora_layers, r=int(cfgs.lora_r), alpha=float(cfgs.lora_alpha),
                                 dropout=float(cfgs.lora_dropout), targets=targets)
        self.use_lora_fft = bool(cfgs.lora_fft)
        if self.use_lora_fft:
            n = fourier_lora.install(self.lm, lora_layers, heads=int(cfgs.lora_fft_heads))
            print(f"[fase3d] Fourier-LoRA (GFM, {cfgs.lora_fft_heads} heads) on {len(lora_layers)} layers, "
                  f"{n / 1e6:.3f}M params", flush=True)
        if bool(cfgs.grad_ckpt):
            self.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            self.llm.config.use_cache = False

    @property
    def embed_tokens(self):
        return self.llm.get_input_embeddings()

    @property
    def lm(self):
        """The decoder stack of the LLM (a property, so it is not registered twice as a submodule)."""
        return language_stack(self.llm)

    def _dev(self):
        return self.embed_tokens.weight.device

    def _amp(self):
        if torch.cuda.is_available() and self.amp_mode in ("bf16", "fp16"):
            return torch.autocast("cuda", dtype=torch.bfloat16 if self.amp_mode == "bf16" else torch.float16)
        return nullcontext()

    # ------------------------------------------------------------------
    # scene tokens
    # ------------------------------------------------------------------
    def _encode_scene(self, batch):
        """Tokenize the scene and project it to the LLM space -> v_embeds [B,Nv,H], v_coords [B,Nv,3], v_masks [B,Nv]."""
        dev = self._dev()
        pc = batch["point_clouds"].to(dev)
        bs = int(pc.shape[0])
        spts = batch["spts"].to(dev)
        if spts.dim() == 3:
            spts = spts.squeeze(-1)
        want_soft = self.training and (self.kl_weight > 0.0 or self.softcrf_weight > 0.0)
        with self._amp():
            kw = {}
            if want_soft:
                il = batch.get("gt_ins_cls_label", batch.get("instance_labels"))
                sl = batch.get("gt_sem_cls_label")
                kw = {"return_soft": True, "ins_labels": il.to(dev) if il is not None else None,
                      "sem_labels": sl.to(dev) if sl is not None else None}
            out = self.vision_tower(xyz=pc[..., :3], feats=pc[..., 3:self.cfgs.in_dim + 3], spts=spts, **kw)
            self._voxel_cache = {"sel_P": out.get("sel_P"), "sp_ins": out.get("sp_ins"),
                                 "sp_sem": out.get("sp_sem")} if want_soft else {}
            self._fine_cache = out.get("fine")
            self._scene_frame = (out.get("pe_mean"), out.get("pe_scale"))
            v_embeds = self.vision_projector(self.tok_up(out["sel_tokens"]))
            v_coords = out["sel_coords"]
            v_masks = out["sel_masks"].to(dev).long() if out.get("sel_masks") is not None \
                else torch.ones((bs, v_embeds.size(1)), device=dev, dtype=torch.long)
        return v_embeds, v_coords, v_masks

    # ------------------------------------------------------------------
    # object prompt
    # ------------------------------------------------------------------
    def _object_center_metric(self, p_xyz_grid, batch, v_coords, v_masks):
        return prompt_points_to_metric(p_xyz_grid, batch, float(self.cfgs.grid_size_3d), v_coords, v_masks)

    def _vprompt_boxes(self, batch, centers, bs, dev):
        """Metric prompt boxes [B,K,6] + kinds [B,K] from the object boxes (``prompt_bbox``); clicks and objects
        without a box become a CLICK_BOX_SIZE cube at the prompt centre.  ``centers`` [B,K,3] metric."""
        K = centers.size(1)
        click_box = torch.cat([centers.float(), torch.full_like(centers.float(), CLICK_BOX_SIZE)], -1)
        pb = batch.get("prompt_bbox")
        if pb is None:
            boxes, is_click = click_box, torch.ones(bs, K, dtype=torch.bool, device=dev)
        else:
            boxes = torch.as_tensor(pb, device=dev).float().reshape(bs, K, 6)
            is_click = boxes[..., 3:6].sum(-1) <= 0
            pt = batch.get("prompt_type")
            if pt is not None and K == 1:
                is_click = is_click | (torch.as_tensor(pt, device=dev).reshape(bs, -1)[:, :1] == 1)
            boxes = torch.where(is_click.unsqueeze(-1), click_box, boxes)
        kinds = torch.where(is_click, torch.full_like(is_click, KIND_CLICK, dtype=torch.long),
                            torch.full_like(is_click, KIND_BOX, dtype=torch.long))
        return boxes, kinds

    def _vprompt_embed(self, boxes, kinds):
        """Visual-prompt tokens [B,K,9,H] for metric boxes [B,K,6]: the octant features are mapped by the same
        tok_up + projector as the scene tokens (shared by training and inference)."""
        cell_feat, cell_cnt, mu, sd, bc = VisualPromptEncoder.octant_stats(self._fine_cache, boxes)
        ct = self.vision_projector(self.tok_up(cell_feat.to(self.vision_projector[1].weight.dtype)))
        pm, ps = self._scene_frame
        return self.vprompt(boxes, kinds, pm, ps, ct, cell_cnt, mu, sd, bc)

    def _nearest_vtoks(self, center, v_coords, v_masks, k):
        """Indices [...,k] of the k valid scene tokens nearest ``center`` [B,3] or [B,K,3] (metric)."""
        B = v_coords.size(0)
        d = torch.cdist(center.reshape(B, -1, 3).float(), v_coords.float())
        d = d.masked_fill(~v_masks.bool().unsqueeze(1), float("inf"))
        idx = d.topk(min(int(k), v_coords.size(1)), dim=-1, largest=False).indices
        return idx.reshape(*center.shape[:-1], idx.size(-1))

    def _object_prompt(self, batch, bs, dev, dtype, v_coords, v_masks):
        """Training: one object per sample.  Returns has_prompt [B], prompt tokens [B,9,H] (or None), centre [B,3]."""
        pm = batch.get("prompt_mask")
        if pm is None:
            return torch.zeros(bs, dtype=torch.bool, device=dev), None, None
        pm = torch.as_tensor(pm, device=dev).reshape(bs, -1)
        has_prompt = (pm > 0).any(dim=1)
        if not bool(has_prompt.any()):
            return has_prompt, None, None
        p_data = torch.as_tensor(batch["prompt_data"], device=dev).float()
        p_data = p_data.reshape(bs, -1, p_data.size(-1))
        if pm.size(1) == p_data.size(1):
            w = (pm > 0).to(p_data.dtype).unsqueeze(-1)
            anchor = (p_data * w).sum(1) / w.sum(1).clamp(min=1.0)
        else:
            anchor = p_data.mean(1)
        center = self._object_center_metric(anchor[:, :3].unsqueeze(1), batch, v_coords, v_masks).squeeze(1)
        boxes, kinds = self._vprompt_boxes(batch, center.unsqueeze(1), bs, dev)
        self._rope3d_pbox = boxes[:, 0]
        return has_prompt, self._vprompt_embed(boxes, kinds)[:, 0].to(dtype), center

    def _highlight_and_ground(self, v_embeds, v_coords, v_masks, center, has_prompt):
        """Add ``highlight_embed`` to the k scene tokens nearest the prompted object and store the grounding context
        (object-token mask, has_prompt, normalized centre, same-scene hard negatives)."""
        B, N, H = v_embeds.shape
        vm = v_masks.bool()
        hik = self._nearest_vtoks(center, v_coords, v_masks, self.highlight_k)
        omask = torch.zeros(B, N, device=v_coords.device, dtype=torch.bool).scatter_(1, hik, True) & vm
        if self.training and self.ground_weight > 0.0:
            m1 = vm.unsqueeze(-1)
            cmn = torch.where(m1, v_coords, v_coords.new_full((1,), 1e9)).amin(1)
            cmx = torch.where(m1, v_coords, v_coords.new_full((1,), -1e9)).amax(1)
            cnorm = ((center - cmn) / (cmx - cmn).clamp_min(1e-6)).clamp(0.0, 1.0)
            neg_idx = None
            if self.ground_hard_neg > 0:
                score = torch.rand(B, N, device=vm.device).masked_fill(~(vm & ~omask), -1.0)
                neg_idx = score.topk(min(self.ground_hard_neg, N), dim=1).indices
            self._ground_ctx = (omask, has_prompt.clone(), cnorm, neg_idx)
        if self.highlight:
            gate = (omask & has_prompt.view(B, 1)).unsqueeze(-1).to(v_embeds.dtype)
            v_embeds = v_embeds + gate * self.highlight_embed.view(1, 1, H).to(v_embeds.dtype)
        return v_embeds

    def _encode_prefix(self, batch):
        """[visual prompt][scene tokens] embeddings + attention mask (text is appended by the caller).
        Returns prefix [B,Lp,H], prefix_attn [B,Lp], p_len (number of prompt tokens, 0 without a prompt)."""
        dev = self._dev()
        v_embeds, v_coords, v_masks = self._encode_scene(batch)
        bs = v_embeds.size(0)
        self._rope3d_pbox = None
        self._ground_ctx = None
        with self._amp():
            has_prompt, p_embed, center = self._object_prompt(batch, bs, dev, v_embeds.dtype, v_coords, v_masks)
            if p_embed is not None:
                v_embeds = self._highlight_and_ground(v_embeds, v_coords, v_masks, center, has_prompt)
        if p_embed is not None:
            P = p_embed.size(1)
            prefix = torch.cat([p_embed.to(v_embeds.dtype), v_embeds], dim=1)
            prefix_attn = torch.cat([has_prompt.view(bs, 1).expand(bs, P).long(), v_masks], dim=1)
        else:
            P, prefix, prefix_attn = 0, v_embeds, v_masks.long()
        if self.use_rope3d:
            pxyz = rope3d.prompt_positions(self._rope3d_pbox, P) if P > 0 else None
            self._rope3d_ctx, _ = rope3d.prefix_context(pxyz, v_coords, v_masks, self.rope3d_res)
        if self.use_lora_fft:
            fourier_lora.set_vis_len(prefix.size(1))
        return prefix, prefix_attn, P

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def forward(self, batch: Dict[str, Any], is_eval: bool = False, task_name: str = "qa"):
        bt = batch.get("task_name")
        if isinstance(bt, (list, tuple)):
            bt = bt[0] if len(bt) else None
        if bt:
            task_name = str(bt)
        if not is_eval:
            return self.forward_training(batch)
        kl_attention.set_context(self._kl_mods, None)
        max_new = MAX_NEW_TOKENS.get(task_name, 32)
        if task_name == "dense-cap":
            return self.predict_densecap(batch, max_new_tokens=max_new)
        if task_name == "qa":
            return self.predict_answer(batch, max_new_tokens=max_new)
        raise ValueError(f"unknown task {task_name!r}")

    @staticmethod
    def _trim_text_pad(batch):
        """Drop the trailing text columns that are padding in every row (attention 0, label -100).  With causal
        attention no real token attends to them, so logits, loss and gradients are unchanged."""
        ids, att, lbl = batch.get("input_ids"), batch.get("attention_mask"), batch.get("labels")
        if not (torch.is_tensor(ids) and torch.is_tensor(att) and torch.is_tensor(lbl)) or ids.dim() != 2:
            return
        used = ((att > 0) | (lbl != -100)).any(0)
        if not bool(used.any()):
            return
        T, keep = ids.size(1), int(used.nonzero().max().item()) + 1
        if keep < T:
            for k in ("input_ids", "attention_mask", "labels"):
                batch[k] = batch[k][:, :keep]

    def _kl_context(self, batch, labels, attn_full, p_len):
        """KL attention target: each scene token's occupancy by the target object(s), from the soft superpoint
        histogram of the token and the majority instance of every superpoint, smoothed with uniform mass.
        Query rows: the rows predicting every supervised answer token after the vision block."""
        Nv = self.n_vtoks
        bs, L = labels.shape
        dev = labels.device
        vm = attn_full[:, p_len:p_len + Nv].bool()
        selP, sp_ins = self._voxel_cache.get("sel_P"), self._voxel_cache.get("sp_ins")
        if selP is None or sp_ins is None:
            return None
        S = min(selP.size(-1), sp_ins.size(1))
        qa_ids = batch.get("qa_object_ids")
        if qa_ids is not None:          # QA: union of the objects of the question
            ids = torch.as_tensor(qa_ids, device=dev).long().view(bs, -1)
            hit = (sp_ins[:, :S].unsqueeze(-1) == (ids + 1).unsqueeze(1)) & (ids >= 0).unsqueeze(1)
            frac = torch.einsum("bns,bs->bn", selP[:, :Nv, :S].float(), hit.any(-1).float())
        else:                           # captioning: the prompted object
            obj = batch.get("object_ids")
            if obj is None:
                return None
            tgt = torch.as_tensor(obj, device=dev).long().view(bs, -1)[:, 0] + 1    # instance label = object id + 1
            onehot = ((sp_ins[:, :S] == tgt.view(bs, 1)) & (tgt.view(bs, 1) > 0)).float()
            frac = torch.einsum("bns,bs->bn", selP[:, :Nv, :S].float(), onehot)
        frac = frac * vm.float()
        mass = frac.sum(1)
        special = torch.tensor(sorted(set(self.tokenizer.all_special_ids)), device=dev)
        ar = torch.arange(L, device=dev).view(1, L)
        ok = (labels != -100) & ~torch.isin(labels, special)
        last = torch.where(ok, ar, torch.full_like(labels, -1)).amax(1)
        has = (mass > 0) & (last > p_len + Nv)
        pm = batch.get("prompt_mask")
        if pm is not None and qa_ids is None:
            has = has & (torch.as_tensor(pm, device=dev).reshape(bs, -1) > 0).any(1)
        rows = has.nonzero(as_tuple=True)[0]
        if rows.numel() == 0:
            return None
        eps = self.kl_smooth
        nval = vm.float().sum(1, keepdim=True).clamp_min(1.0)
        tg = ((1.0 - eps) * frac / mass.clamp_min(1e-6).unsqueeze(1) + eps / nval) * vm.float()
        vis_pos = (p_len + torch.arange(Nv, device=dev)).view(1, Nv).expand(rows.numel(), Nv)
        okr = (ok & (ar > p_len + Nv))[rows]
        Q = max(int(okr.sum(1).max().item()), 1)
        pos = torch.where(okr, ar, torch.full_like(ar, L)).sort(1).values[:, :Q]
        qmask = pos < L
        qpos = torch.where(qmask, pos - 1, torch.zeros_like(pos))         # label t is predicted by row t - 1
        return kl_attention.KLAttnContext(rows=rows, query_pos=qpos, vis_pos=vis_pos, targets=tg[rows],
                                          region_mask=vm[rows], query_mask=qmask)

    def _soft_crf(self, hidden_last, p_len):
        sel_P, sp_ins, sp_sem = (self._voxel_cache.get(k) for k in ("sel_P", "sp_ins", "sp_sem"))
        if sel_P is None or sp_ins is None or sp_sem is None:
            return hidden_last.sum() * 0.0
        vis = hidden_last[:, p_len:p_len + self.n_vtoks].float()
        z = F.normalize(self.to_proto(vis), dim=-1)
        sem_logits = torch.einsum("bnd,cd->bnc", F.normalize(self.to_sem(vis), dim=-1),
                                  F.normalize(self.sem_protos, dim=-1)) / float(self.cfgs.softcrf_sem_tau)
        return self.softcrf_weight * soft_crf_loss(
            z, sem_logits, sel_P, sp_ins, sp_sem, self.sem_classes, margin=float(self.cfgs.softcrf_margin),
            sem_weight=float(self.cfgs.softcrf_sem_weight))

    def forward_training(self, batch: Dict[str, Any]):
        # a stale ``rope_deltas`` left by generation would shift the positions of the next training forward
        for m in self.llm.modules():
            if getattr(m, "rope_deltas", None) is not None:
                m.rope_deltas = None
        self._trim_text_pad(batch)
        prefix, prefix_attn, p_len = self._encode_prefix(batch)
        dev = prefix.device
        bs, prefix_len, _ = prefix.shape
        input_ids = torch.as_tensor(batch["input_ids"], device=dev).long()
        text_att = torch.as_tensor(batch["attention_mask"], device=dev).long()
        lbl = torch.as_tensor(batch["labels"], device=dev).long()
        embeds = torch.cat([prefix, self.embed_tokens(input_ids).to(prefix.dtype)], dim=1)
        attn = torch.cat([prefix_attn, text_att], dim=1).long()
        labels = torch.cat([torch.full((bs, prefix_len), -100, dtype=torch.long, device=dev), lbl], dim=1)

        want_ground = self.ground_weight > 0.0 and self._ground_ctx is not None
        want_hidden = want_ground or self.softcrf_weight > 0.0
        kl_ctx = self._kl_context(batch, labels, attn, p_len) if self._kl_mods else None
        kl_attention.set_context(self._kl_mods, kl_ctx)        # stays set through a checkpointed recompute
        if self.use_rope3d:
            rope3d.set_context(self._rope3d_rot, self._rope3d_ctx)
        with self._amp():
            outputs = self.llm(inputs_embeds=embeds, attention_mask=attn, use_cache=False, return_dict=True,
                               output_hidden_states=want_hidden)

        # next-token loss on the supervised positions only
        logits_s = outputs.logits[:, :-1, :]
        labels_s = labels[:, 1:]
        sel = (labels_s != -100).nonzero(as_tuple=True)
        if sel[0].numel() == 0:
            loss = logits_s.sum() * 0.0
        else:
            loss = F.cross_entropy(logits_s[sel], labels_s[sel])
            if not torch.isfinite(loss):
                raise ValueError("Cross-entropy loss is not finite.")
        if self.softcrf_weight > 0.0:
            loss = loss + self._soft_crf(outputs.hidden_states[-1], p_len)
        if kl_ctx is not None:
            kl_rows = kl_attention.layer_mean(kl_ctx, len(self._kl_mods))
            self._last_kl = float(kl_rows.detach().mean())
            loss = loss + self.kl_weight * kl_rows.sum() / float(bs)
        if want_ground:
            omask, hp, cnorm, neg_idx = self._ground_ctx
            h = outputs.hidden_states[-1]
            vis = h[:, p_len:p_len + omask.size(1)]
            prompt_h = h[:, :p_len].mean(1)
            om = omask.unsqueeze(-1).to(vis.dtype)
            obj_h = (vis * om).sum(1) / om.sum(1).clamp_min(1.0)
            hard = None if neg_idx is None else \
                torch.gather(vis, 1, neg_idx.unsqueeze(-1).expand(-1, -1, vis.size(-1)))
            loss = loss + self.ground_weight * prompt_ground_loss(prompt_h, obj_h, hp, hard_neg=hard)
            if self.loc_head_weight > 0.0 and bool(hp.any()):
                pred = torch.sigmoid(self.loc_head(prompt_h.float()))
                l1 = (pred.float() - cnorm.float()).abs().sum(-1)
                hpf = hp.float()
                loss = loss + self.loc_head_weight * (l1 * hpf).sum() / hpf.sum().clamp_min(1.0)
        return {"loss": loss}

    # ------------------------------------------------------------------
    # inference
    # ------------------------------------------------------------------
    def _generate(self, embeds, attn, max_new_tokens):
        """Beam search over ``inputs_embeds``; returns the generated ids only."""
        nb = max(int(self.cfgs.num_beams), 1)
        kw = dict(do_sample=False, num_beams=nb, min_new_tokens=1)
        if nb > 1:
            kw.update(early_stopping=True, repetition_penalty=1.0, no_repeat_ngram_size=0)
        rctx = getattr(self._rope3d_rot, "_rope3d_ctx", None) if self._rope3d_rot is not None else None
        if rctx is not None:
            rctx.cumsum = True              # generate() builds positions as the attention-mask cumsum
        try:
            with self._amp():
                return self.llm.generate(inputs_embeds=embeds, attention_mask=attn.long(),
                                         max_new_tokens=int(max_new_tokens), use_cache=True,
                                         pad_token_id=int(self.tokenizer.pad_token_id),
                                         eos_token_id=int(self.tokenizer.eos_token_id), **kw)
        finally:
            if rctx is not None:
                rctx.cumsum = False

    @torch.no_grad()
    def predict_answer(self, batch: Dict[str, Any], max_new_tokens: int = 16):
        self.llm.config.use_cache = True
        prefix, prefix_attn, _ = self._encode_prefix(batch)
        dev = prefix.device
        instr = torch.as_tensor(batch["instruction"], device=dev).long()
        instr_att = torch.as_tensor(batch["instruction_mask"], device=dev).long()
        if bool(instr_att.any()):
            keep_cols = int(instr_att.sum(0).nonzero().max().item()) + 1
            instr, instr_att = instr[:, :keep_cols], instr_att[:, :keep_cols]
            # right-align every instruction ([prefix][pads][instruction]) so that generation starts right after a
            # real token; the pads are masked and skipped by the position ids
            T = instr.size(1)
            shift = (T - instr_att.sum(1)).view(-1, 1)
            src = (torch.arange(T, device=dev).view(1, T) - shift) % T
            instr, instr_att = instr.gather(1, src), instr_att.gather(1, src)
        embeds = torch.cat([prefix, self.embed_tokens(instr).to(prefix.dtype)], dim=1)
        attn = torch.cat([prefix_attn, instr_att], dim=1).long()
        if self.use_rope3d:
            rope3d.set_context(self._rope3d_rot, self._rope3d_ctx)
        gen_ids = self._generate(embeds, attn, max_new_tokens)
        if self.use_rope3d:
            rope3d.set_context(self._rope3d_rot, None)
        out_text = self.tokenizer.batch_decode(gen_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        batch["output_ids"] = gen_ids
        batch["output_text"] = [clean_answer(s) for s in out_text]
        return batch

    @torch.no_grad()
    def predict_densecap(self, batch: Dict[str, Any], max_new_tokens: int = 64, chunk_size: int = 16):
        """Caption every prompted object of every scene: [visual prompt][scene tokens][object instruction]."""
        self.llm.eval()
        self.llm.config.use_cache = True
        dev = self._dev()
        pad_id = int(self.tokenizer.pad_token_id)
        v_embeds, v_coords, v_masks = self._encode_scene(batch)
        B = v_embeds.size(0)

        p_data = torch.as_tensor(batch["prompt_data"], device=dev).float()
        p_mask = torch.as_tensor(batch["prompt_mask"], device=dev).float()
        if p_data.dim() == 4:              # [B,K,Kp,6] multi-point prompts -> one anchor per object
            pm4 = p_mask.unsqueeze(-1)
            p_data = (p_data * pm4).sum(2) / pm4.sum(2).clamp_min(1e-6)
            p_mask = (p_mask.sum(-1) > 0).float()
        Kmax = int(p_data.size(1))
        keep = p_mask > 0.5
        obj_ids = batch.get("object_ids")
        if obj_ids is not None:
            obj_ids = torch.as_tensor(obj_ids, device=dev).long()

        obj_instr = torch.as_tensor(batch["obj_instruction"], device=dev).long()     # [B,K,Ti]
        obj_att = torch.as_tensor(batch["obj_instruction_mask"], device=dev).long()
        if bool(obj_att.any()):
            kc = int(obj_att.reshape(-1, obj_att.size(-1)).sum(0).nonzero().max().item()) + 1
            obj_instr, obj_att = obj_instr[..., :kc], obj_att[..., :kc]

        with self._amp():
            centers = self._object_center_metric(p_data[..., :3], batch, v_coords, v_masks)     # [B,K,3]
            boxes, kinds = self._vprompt_boxes(batch, centers, B, dev)
            p_embed = self._vprompt_embed(boxes, kinds).to(v_embeds.dtype)                    # [B,K,9,H]
        rope_origin = None
        if self.use_rope3d:
            _, rope_origin = rope3d.prefix_context(None, v_coords, v_masks, self.rope3d_res)
        hi_idx = self._nearest_vtoks(centers, v_coords, v_masks, self.highlight_k) if self.highlight else None

        P = int(p_embed.size(2))
        l_prefix = int(v_embeds.size(1) + P + obj_instr.size(-1))
        l_out = l_prefix + int(max_new_tokens)
        output_ids = torch.full((B, Kmax, l_out), pad_id, dtype=torch.long, device=dev)

        # decode objects with identical instruction length together, so no chunk contains padding
        b_idx, k_idx = torch.where(keep)
        obj_len = obj_att[b_idx, k_idx].sum(-1)
        order = torch.argsort(obj_len, stable=True)
        b_idx, k_idx, obj_len = b_idx[order], k_idx[order], obj_len[order]
        n_objs = int(b_idx.numel())
        start = 0
        while start < n_objs:
            end = min(start + int(chunk_size), n_objs)
            Lc = int(obj_len[start].item())
            end = start + int((obj_len[start:end] == Lc).sum().item())
            bi, ki = b_idx[start:end], k_idx[start:end]
            m = int(bi.numel())
            v_e = v_embeds.index_select(0, bi)
            v_m = v_masks.index_select(0, bi)
            if hi_idx is not None:
                hl = torch.zeros(m, v_e.size(1), device=dev, dtype=torch.bool).scatter_(1, hi_idx[bi, ki], True)
                v_e = v_e + hl.unsqueeze(-1).to(v_e.dtype) * self.highlight_embed.view(1, 1, -1).to(v_e.dtype)
            emb = torch.cat([p_embed[bi, ki].to(v_e.dtype), v_e, self.embed_tokens(obj_instr[bi, ki, :Lc])], dim=1)
            att = torch.cat([torch.ones(m, P, dtype=torch.long, device=dev), v_m, obj_att[bi, ki, :Lc]], dim=1)
            if rope_origin is not None:
                ctx, _ = rope3d.prefix_context(rope3d.prompt_positions(boxes[bi, ki], P), v_coords.index_select(0, bi),
                                               v_m, self.rope3d_res, origin=rope_origin.index_select(0, bi))
                rope3d.set_context(self._rope3d_rot, ctx)
            if self.use_lora_fft:
                fourier_lora.set_vis_len(P + v_embeds.size(1))
            gen_ids = self._generate(emb, att, max_new_tokens)
            if rope_origin is not None:
                rope3d.set_context(self._rope3d_rot, None)
            take = min(int(gen_ids.size(1)), l_out - l_prefix)
            output_ids[bi, ki, l_prefix:l_prefix + take] = gen_ids[:, :take]
            start = end

        return {
            "output_ids": output_ids,
            "prefix_len": l_prefix,
            "object_ids": obj_ids.detach().cpu().tolist() if obj_ids is not None else None,
            "prompt_mask": keep.detach().cpu().tolist(),
        }
