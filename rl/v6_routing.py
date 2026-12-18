"""Pre-action selective KL routing and zero-sync masked KL utilities for RL v6.0.

Locked schedule (anchored strictly to frozen RL v5.1; highest-priority match wins;
classified strictly from pre-action legal state, NEVER the sampled action):
  1. CLS_HP   (CanHu / true Piao):            0.030 -> 0.010 (cosine)
  2. CLS_NTG  (non-tenpai BuGang / AnGang):   0.030 -> 0.010 (cosine)
  3. CLS_QS   (strong Qidui, closed):         0.015 -> 0.004 (cosine)
  4. CLS_FREE (all other decisions: ordinary draw, dealer, J2+, Peng/Chi,
               tenpai gang, MingGang):        0.002 -> 0.000 linearly over
               `free_warmup_iters` (default 40), then strictly 0.0!
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F

CLS_V6_HP = 1
CLS_V6_NTG = 2
CLS_V6_QS = 3
CLS_V6_FREE = 4


def classify_v6_selective(
    tile: torch.Tensor,
    glob: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Assigns each frame a pre-action priority class ID in {1, 2, 3, 4}."""
    m = mask > 0.5
    draw = glob[:, 0] > 0.5
    hp = m[:, 34] | (glob[:, 39] > 0.5) | (glob[:, 109] > 0.5)
    sg = m[:, 41:74]
    # tile[:, 73, :33] == 1.0 iff post-self-gang MinShanten == 0 (both AnGang and BuGang).
    ntg = draw & (sg & (tile[:, 73, :33] <= 0.5)).any(dim=-1)
    closed = glob[:, 44] < 0.125
    # glob[71] = min(QiduiShanten, 6)/6; glob[69] = StdShanten/6.
    qstrong = closed & (glob[:, 71] <= 0.501) & (glob[:, 71] <= glob[:, 69] + 1e-4)

    cls = torch.full((glob.shape[0],), CLS_V6_FREE, dtype=torch.long, device=glob.device)
    cls = torch.where(qstrong, CLS_V6_QS, cls)
    cls = torch.where(ntg, CLS_V6_NTG, cls)
    cls = torch.where(hp, CLS_V6_HP, cls)
    return cls


def v6_selective_kl_weights(
    cls: torch.Tensor,
    cos_w: float,
    actor_iter: int,
    free_warmup_iters: int = 40,
) -> Tuple[torch.Tensor, float]:
    """Returns per-frame KL weight tensor (zero CPU->GPU blocking tensor creation) and c_free."""
    cw = float(cos_w)
    c_hp = 0.010 + (0.030 - 0.010) * cw
    c_ntg = 0.010 + (0.030 - 0.010) * cw
    c_qs = 0.004 + (0.015 - 0.004) * cw
    if free_warmup_iters <= 0 or actor_iter > free_warmup_iters:
        c_free = 0.0
    else:
        c_free = 0.002 * max(0.0, 1.0 - float(actor_iter) / float(free_warmup_iters))

    w = torch.full((cls.shape[0],), c_free, dtype=torch.float32, device=cls.device)
    w = torch.where(cls == CLS_V6_QS, c_qs, w)
    w = torch.where(cls == CLS_V6_NTG, c_ntg, w)
    w = torch.where(cls == CLS_V6_HP, c_hp, w)
    return w, c_free


def masked_log_softmax_v6(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Exact FP32 log-softmax strictly over legal actions without CPU->GPU scalar tensor."""
    m = mask > 0.5
    return F.log_softmax(torch.where(m, logits.float(), -1e9), dim=-1)


def masked_kl_v6(
    p_log_probs: torch.Tensor,
    q_log_probs: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Exact FP32 D_KL(p || q) strictly over legal actions."""
    m = mask > 0.5
    p = torch.where(m, p_log_probs.float().exp(), 0.0)
    diff = torch.where(m, p_log_probs.float() - q_log_probs.float(), 0.0)
    return (p * diff).sum(dim=-1).clamp_min(0.0)
