"""Single-source-of-truth dual-teacher routing and FP32 masked KL utilities for RL v5.1.

Shared identically between `rl/v51_dual_init.py` (forward KL initialization) and
`rl/train_ppo.py --kl-profile v5-dual` (reverse KL PPO) so init and RL cannot drift.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F

# Priority-ordered mutually exclusive decision classes (first matching row wins).
CLS_HP = 1      # CanHu / true Piao -> v4
CLS_NTBU = 2    # Non-tenpai BuGang -> v4
CLS_GANG = 3    # BuTP / AnGang / MingGang -> v4
CLS_DLR = 4     # Dealer, remaining decisions -> v4
CLS_J2 = 5      # J>=2, remaining decisions -> v4
CLS_LATE_Q = 6  # Late wall (W<24) or strong Qidui -> v4
CLS_E3 = 7      # Non-dealer eligible ordinary Sh3+ -> efficiency teacher (R13 SWA)
CLS_E2 = 8      # Non-dealer eligible ordinary Sh2 -> 50/50 geometric mixture softmax((z13+z4)/2)
CLS_REST = 9    # Remaining Sh0/Sh1, Peng/Chi -> v4

# Index 0 is unused padding so class IDs 1..9 index directly into schedule tables.
_V5_DUAL_START = (0.0, 0.050, 0.040, 0.025, 0.028, 0.024, 0.020, 0.022, 0.016, 0.016)
_V5_DUAL_END = (0.0, 0.014, 0.010, 0.006, 0.008, 0.007, 0.006, 0.008, 0.005, 0.005)

CLASS_NAMES = {
    CLS_HP: "hp",
    CLS_NTBU: "ntbu",
    CLS_GANG: "gang",
    CLS_DLR: "dlr",
    CLS_J2: "j2",
    CLS_LATE_Q: "late_q",
    CLS_E3: "e3",
    CLS_E2: "e2",
    CLS_REST: "rest",
}


def classify_v5_dual(
    tile: torch.Tensor,
    glob: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Assigns each frame an integer class ID in 1..9 (first-match priority)."""
    m = mask > 0.5
    draw = glob[:, 0] > 0.5
    dealer = glob[:, 3] > 0.5
    j2 = glob[:, 22] >= 0.375

    hp = m[:, 34] | (glob[:, 39] > 0.5) | (glob[:, 109] > 0.5)
    sg = m[:, 41:74]
    ntbu = (sg & (tile[:, 95, :33] > 0.5) & (tile[:, 73, :33] <= 0.5)).any(dim=-1)
    gang = sg.any(dim=-1) | m[:, 40]

    late = glob[:, 19] < 0.375  # liveWall < 24
    closed = glob[:, 44] < 0.125
    qstrong = closed & (glob[:, 71] <= 0.501) & (glob[:, 71] <= glob[:, 69] + 1e-4)

    ordinary = draw & m[:, :34].any(dim=-1) & (~m[:, 34:].any(dim=-1)) & (~hp)
    eligible = ordinary & (~dealer) & (~j2) & (~late) & (~qstrong)

    e3 = eligible & (glob[:, 98] >= 0.38)
    e2 = eligible & (glob[:, 98] >= 0.27) & (glob[:, 98] < 0.38)

    cls = torch.full((glob.shape[0],), CLS_REST, dtype=torch.long, device=glob.device)
    cls = torch.where(e2, torch.full_like(cls, CLS_E2), cls)
    cls = torch.where(e3, torch.full_like(cls, CLS_E3), cls)
    cls = torch.where(late | qstrong, torch.full_like(cls, CLS_LATE_Q), cls)
    cls = torch.where(j2, torch.full_like(cls, CLS_J2), cls)
    cls = torch.where(dealer, torch.full_like(cls, CLS_DLR), cls)
    cls = torch.where(gang, torch.full_like(cls, CLS_GANG), cls)
    cls = torch.where(ntbu, torch.full_like(cls, CLS_NTBU), cls)
    cls = torch.where(hp, torch.full_like(cls, CLS_HP), cls)
    return cls


def v5_dual_kl_weights(cls: torch.Tensor, cos_w: float) -> torch.Tensor:
    """Returns per-frame cosine-annealed KL coefficient c_i(t) for PPO."""
    cw = float(cos_w)
    vals = [e + (s - e) * cw for s, e in zip(_V5_DUAL_START, _V5_DUAL_END)]
    lut = torch.tensor(vals, dtype=torch.float32, device=cls.device)
    return lut[cls]


def v5_dual_free_kl_weights(cls: torch.Tensor, cos_w: float, iteration: int) -> Tuple[torch.Tensor, float]:
    """Codex rev2 RL v5.1 schedule: preserves all 7 v4-protected buckets exactly,
    while decaying E3_Non/E2_Non linearly from 0.002 to strictly 0.0 at iter 100
    without falling through to `rest`.
    """
    cw = float(cos_w)
    c_early = 0.002 * max(0.0, 1.0 - float(iteration) / 100.0)
    vals = [e + (s - e) * cw for s, e in zip(_V5_DUAL_START, _V5_DUAL_END)]
    vals[CLS_E3] = c_early
    vals[CLS_E2] = c_early
    lut = torch.tensor(vals, dtype=torch.float32, device=cls.device)
    return lut[cls], c_early


def masked_log_softmax(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Computes exact FP32 log-softmax strictly over legal actions."""
    m = mask > 0.5
    neg = torch.tensor(-1e9, dtype=torch.float32, device=logits.device)
    return F.log_softmax(torch.where(m, logits.float(), neg), dim=-1)


def masked_kl(
    p_log_probs: torch.Tensor,
    q_log_probs: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Computes exact FP32 D_KL(p || q) strictly over legal actions."""
    m = mask > 0.5
    zeros = torch.zeros_like(p_log_probs, dtype=torch.float32)
    p = torch.where(m, p_log_probs.float().exp(), zeros)
    diff = torch.where(m, p_log_probs.float() - q_log_probs.float(), zeros)
    return (p * diff).sum(dim=-1).clamp_min(0.0)


@torch.no_grad()
def compute_v5_dual_target_log_probs(
    eff_teacher: torch.nn.Module,
    v4_teacher: torch.nn.Module,
    tile: torch.Tensor,
    seq: torch.Tensor,
    glob: torch.Tensor,
    mask: torch.Tensor,
    cls: torch.Tensor | None = None,
    use_bf16: bool = True,
    chunk_size: int = 2048,
    e2_mix: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Computes detached FP32 routed target log-probabilities and class IDs.

    When `e2_mix=True`, CLS_E2 uses softmax(0.5*(z_eff+z_v4)).
    When `e2_mix=False` (v5-dual-free), both CLS_E3 and CLS_E2 target `eff_teacher`
    (frozen v51_dual_init) directly, with zero v4 attraction on E3/E2.
    """
    n = glob.shape[0]
    device = glob.device
    if cls is None:
        cls = classify_v5_dual(tile, glob, mask)
    tgt_lp = torch.empty((n, mask.shape[1]), dtype=torch.float32, device=device)
    neg = torch.tensor(-1e9, dtype=torch.float32, device=device)

    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        ct = tile[start:end]
        cs = seq[start:end]
        cg = glob[start:end]
        cm = mask[start:end]
        cc = cls[start:end]
        mb = cm > 0.5

        need_eff = (cc == CLS_E3) | (cc == CLS_E2)
        need_v4 = (cc != CLS_E3) if e2_mix else (~need_eff)

        z_eff = None
        z_v4 = None
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")):
            if need_v4.any():
                z_v4_sub = v4_teacher.policy_logits(ct[need_v4], cs[need_v4], cg[need_v4], cm[need_v4]).float()
                z_v4 = torch.zeros((end - start, cm.shape[1]), dtype=torch.float32, device=device)
                z_v4[need_v4] = z_v4_sub
            if need_eff.any():
                z_eff_sub = eff_teacher.policy_logits(ct[need_eff], cs[need_eff], cg[need_eff], cm[need_eff]).float()
                z_eff = torch.zeros((end - start, cm.shape[1]), dtype=torch.float32, device=device)
                z_eff[need_eff] = z_eff_sub

        out = tgt_lp[start:end]
        only_v4 = need_v4 & (~need_eff)
        if only_v4.any():
            assert z_v4 is not None
            out[only_v4] = F.log_softmax(torch.where(mb[only_v4], z_v4[only_v4], neg), dim=-1)
        only_eff = need_eff & (~need_v4)
        if only_eff.any():
            assert z_eff is not None
            out[only_eff] = F.log_softmax(torch.where(mb[only_eff], z_eff[only_eff], neg), dim=-1)
        both = need_eff & need_v4
        if both.any():
            assert z_eff is not None and z_v4 is not None
            z_mix = 0.5 * (z_eff[both] + z_v4[both])
            out[both] = F.log_softmax(torch.where(mb[both], z_mix, neg), dim=-1)

    return tgt_lp, cls
