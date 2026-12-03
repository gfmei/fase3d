"""Training-only auxiliary losses (no parameters or computation at inference).

prompt_ground_loss -- prompt <-> object InfoNCE on the LLM hidden states (dense captioning).

soft_crf_loss -- grouping loss on the vision tokens at the LLM output.

Every vision token carries a soft, id-free target from the tokenizer: its superpoint histogram ``sel_P[n, :]`` (the
graph-merge pooling weights) and, through the per-superpoint majority labels, an instance histogram and a semantic
class distribution.  Two terms are computed on the tokens that cover at least one superpoint:

  * edge: soft chi-square target Y_ij = w_sp * s(h_sp_i, h_sp_j) + w_ins * s(h_ins_i, h_ins_j) on the token affinity
    A_ij = z_i . z_j; similar tokens are pulled together, dissimilar ones pushed below a margin.
    s(a, b) = 1 - 1/2 sum_k (a_k - b_k)^2 / (a_k + b_k + eps), in [0, 1].
  * semantic: soft Jaccard between the predicted class distribution of each token and its class histogram.

Instance ids are never predicted (the edge term is a similar / dissimilar signal only).
"""
import torch
import torch.nn.functional as F


def chi2_similarity(H: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Pairwise soft chi-square similarity of the rows of a histogram set H [T, K] -> [T, T]."""
    a, b = H.unsqueeze(1), H.unsqueeze(0)
    d = 0.5 * ((a - b) ** 2 / (a + b + eps)).sum(-1)
    return (1.0 - d).clamp(0.0, 1.0)


def soft_crf_loss(z, sem_logits, sel_P, sp_ins, sp_sem, n_classes: int, w_sp: float = 0.5, w_ins: float = 0.5,
                  margin: float = 0.2, sem_weight: float = 1.0) -> torch.Tensor:
    """z [B,Nv,d] unit-norm token embeddings, sem_logits [B,Nv,C], sel_P [B,Nv,S] per-token superpoint histogram
    (all-zero rows = tokens without a superpoint, excluded), sp_ins / sp_sem [B,S] per-superpoint majority instance /
    semantic label (-1 = void).  Returns the mean loss over the samples with at least two valid tokens."""
    B, Nv, _ = sel_P.shape
    dev = sel_P.device
    eps, C = 1e-6, int(n_classes)
    sel_P = sel_P.float()
    I = max(int(sp_ins.max().item()) + 1, 1) if sp_ins.numel() else 1
    eye = torch.eye(Nv, device=dev)
    loss = torch.zeros((), device=dev)
    n_ok = torch.zeros((), device=dev)
    for b in range(B):
        spi, sps = sp_ins[b].long(), sp_sem[b].long()
        S = min(sel_P.size(-1), spi.numel(), sps.numel())
        P, spi, sps = sel_P[b, :, :S], spi[:S], sps[:S]                     # [Nv,S]
        keep = (sel_P[b].sum(-1) > 0).float()                               # [Nv]
        T = keep.sum()
        with torch.no_grad():
            h_ins = torch.zeros(Nv, I, device=dev).index_add_(1, spi.clamp_min(0), P * (spi >= 0).float())
            vs = ((sps >= 0) & (sps < C)).float()
            m_cls = torch.zeros(Nv, C, device=dev).index_add_(1, sps.clamp(0, C - 1), P * vs)
            Y = w_sp * chi2_similarity(P) + w_ins * chi2_similarity(h_ins)    # [Nv,Nv]
            pair = keep.view(Nv, 1) * keep.view(1, Nv) * (1.0 - eye)
        A = z[b] @ z[b].t()
        term = Y * (1.0 - A) + (1.0 - Y) * torch.relu(A - margin)
        lb = (term * pair).sum() / (T * (T - 1.0)).clamp_min(1.0)         # mean over valid off-diagonal pairs
        Pc = F.softmax(sem_logits[b].float(), dim=-1) * keep.view(Nv, 1)
        inter = (Pc * m_cls).sum(0)
        union = (Pc + m_cls - Pc * m_cls).sum(0)
        lb = lb + sem_weight * (1.0 - (inter / (union + eps)).mean())
        ok = (T >= 2).float()
        loss = loss + ok * lb
        n_ok = n_ok + ok
    anchor = z.sum() * 0.0 + sem_logits.sum() * 0.0                        # keeps the heads in the DDP graph
    return loss / n_ok.clamp_min(1.0) + anchor


def prompt_ground_loss(prompt, obj, valid, temp: float = 0.1, hard_neg=None):
    """Symmetric InfoNCE between the pooled visual-prompt hidden state ``prompt`` [B,H] and the pooled hidden state of
    the prompted object's vision tokens ``obj`` [B,H] (``valid`` [B] marks prompted samples): every prompt must match
    its own object against the other objects in the batch.  ``hard_neg`` [B,K,H] (optional) adds same-scene
    non-object tokens as extra negatives of the prompt -> object direction."""
    v = valid.bool()
    n = int(v.sum().item())
    if n < 2:
        return prompt.sum() * 0.0
    p = F.normalize(prompt[v].float(), dim=-1)
    o = F.normalize(obj[v].float(), dim=-1)
    logits = (p @ o.t()) / float(temp)
    labels = torch.arange(n, device=p.device)
    if hard_neg is not None:
        hn = F.normalize(hard_neg[v].float(), dim=-1)
        p2o = torch.cat([logits, torch.einsum("nh,nkh->nk", p, hn) / float(temp)], dim=1)
        return 0.5 * (F.cross_entropy(p2o, labels) + F.cross_entropy(logits.t(), labels))
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
