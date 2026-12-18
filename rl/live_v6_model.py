"""Shared UID/era-conditioned LiveV6 Behavioral Cloning opponent architecture (Schema v3).

Key properties (Codex Phase 0 locked):
- Single `HangzhouActor(schema_version=3)` backbone so ALL LiveV6 opponents across a
  PPO rollout step execute in ONE batched GPU / CUDA-Graph forward pass.
- Nonzero random embeddings (`Normal(0, 0.1)`), zero-initialized bias-free projections
  into `ctx_mlp[0]`, `resp_head[2]`, and `tile_head[2]`, with `spec_id=0` pinned to 0.
- Regularizes the *effective projected specialist offsets* (exact Bayesian MAP shrinkage
  so projection growth cannot bypass embedding regularization, shrinking small-N players
  toward the pooled era-4 backbone).
- Every individual specialist (or group/holdout adapter) algebraically folds into a
  standard Schema v3 `HangzhouActor` `.onnx` with zero extra FLOPs and exact parity.
"""

from __future__ import annotations

import copy
from typing import Optional, Tuple

import torch
import torch.nn as nn

from model import (
    GLOBAL_DIM_V3,
    HangzhouActor,
    TILE_CHANNELS_V3,
)

NUM_SHARED_SPECS = 18  # 0=pooled, 1..17=active non-holdout identities (20/21/22 excluded!)
NUM_ERAS = 5           # 0=v1, 1=v2, 2=v3, 3=v4, 4=v5.1

SPEC_ID_TO_KEY = {
    0: "pooled",
    1: "dami",
    2: "ajin",
    3: "aaa",
    4: "nomad",
    5: "cat",
    6: "shiye",
    7: "youmiya",
    8: "qing",
    9: "meng",
    10: "jiegeng",
    11: "evil",
    12: "yinglong",
    13: "startears",
    14: "caicaizi",
    15: "nick",
    16: "dafeiyu",
    17: "lobster",
}
KEY_TO_SPEC_ID = {v: k for k, v in SPEC_ID_TO_KEY.items()}

GROUP_MEMBERS = {
    "control": [4, 8],                 # Nomad, 清
    "fan": [6, 12, 17],                # 时夜, 璎珑, 滨江小龙虾
    "field": [5, 9, 10, 11, 13],       # 山顶洞猫, 萌太奇, 恶魔星严肃的桔梗, evilbunking, startears
}


class ConditionedHangzhouActor(nn.Module):
    """Schema v3 HangzhouActor conditioned on (spec_id, era_id) via foldable bias offsets."""

    def __init__(
        self,
        actor: Optional[HangzhouActor] = None,
        num_specs: int = NUM_SHARED_SPECS,
        num_eras: int = NUM_ERAS,
        spec_dim: int = 32,
        era_dim: int = 8,
    ):
        super().__init__()
        self.actor = actor if actor is not None else HangzhouActor(schema_version=3)
        assert self.actor.schema_version == 3, f"expected schema_version=3, got {self.actor.schema_version}"
        dim = self.actor.dim
        self.num_specs = int(num_specs)
        self.num_eras = int(num_eras)
        self.spec_dim = int(spec_dim)
        self.era_dim = int(era_dim)

        # Nonzero random embeddings; sid=0 pinned strictly to zero (pooled backbone).
        self.spec_emb = nn.Embedding(self.num_specs, self.spec_dim, padding_idx=0)
        nn.init.normal_(self.spec_emb.weight, mean=0.0, std=0.1)
        with torch.no_grad():
            self.spec_emb.weight[0].zero_()

        self.era_emb = nn.Embedding(self.num_eras, self.era_dim)
        nn.init.normal_(self.era_emb.weight, mean=0.0, std=0.1)

        # Zero-initialized bias-free projections -> exact step-0 parity with backbone!
        self.ctx_spec = nn.Linear(self.spec_dim, dim, bias=False)
        self.resp_spec = nn.Linear(self.spec_dim, 7, bias=False)
        self.tile_spec = nn.Linear(self.spec_dim, 2, bias=False)
        self.ctx_era = nn.Linear(self.era_dim, dim, bias=False)
        self.resp_era = nn.Linear(self.era_dim, 7, bias=False)
        self.tile_era = nn.Linear(self.era_dim, 2, bias=False)
        for mod in (self.ctx_spec, self.resp_spec, self.tile_spec, self.ctx_era, self.resp_era, self.tile_era):
            nn.init.zeros_(mod.weight)

    def compute_offsets(
        self,
        spec_id: torch.Tensor,
        era_id: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        se = self.spec_emb(spec_id.long())
        ee = self.era_emb(era_id.long())
        ctx_b = self.ctx_spec(se) + self.ctx_era(ee)
        resp_b = self.resp_spec(se) + self.resp_era(ee)
        tile_b = self.tile_spec(se) + self.tile_era(ee)
        return ctx_b, resp_b, tile_b

    def forward(
        self,
        tile: torch.Tensor,
        seq: torch.Tensor,
        glob: torch.Tensor,
        mask: torch.Tensor,
        spec_id: torch.Tensor,
        era_id: torch.Tensor,
    ):
        t3 = tile[:, :TILE_CHANNELS_V3, :]
        g3 = glob[:, :GLOBAL_DIM_V3]
        cb, rb, tb = self.compute_offsets(spec_id, era_id)
        return self.actor(t3, seq, g3, mask, ctx_bias=cb, resp_bias=rb, tile_bias=tb)

    def policy_logits(
        self,
        tile: torch.Tensor,
        seq: torch.Tensor,
        glob: torch.Tensor,
        mask: torch.Tensor,
        spec_id: torch.Tensor,
        era_id: torch.Tensor,
    ) -> torch.Tensor:
        t3 = tile[:, :TILE_CHANNELS_V3, :]
        g3 = glob[:, :GLOBAL_DIM_V3]
        cb, rb, tb = self.compute_offsets(spec_id, era_id)
        return self.actor.policy_logits(t3, seq, g3, mask, ctx_bias=cb, resp_bias=rb, tile_bias=tb)

    def effective_offset_reg(self, spec_weight: float = 1.0, era_weight: float = 0.25) -> torch.Tensor:
        """L2 penalty on the *effective projected offsets* across all specialists 1..K-1 and eras 0..E-1.
        Summing across all identities (independent of batch counts) produces exact MAP shrinkage:
        identities with fewer frames shrink proportionally harder toward pooled era-4.
        """
        se_all = self.spec_emb.weight[1:]  # [K-1, spec_dim]
        cs = self.ctx_spec(se_all)
        rs = self.resp_spec(se_all)
        ts = self.tile_spec(se_all)
        reg_s = (cs.pow(2).sum(dim=-1) / float(cs.shape[-1]) + rs.pow(2).sum(dim=-1) / 7.0 + ts.pow(2).sum(dim=-1) / 2.0).sum()

        ee_all = self.era_emb.weight
        ce = self.ctx_era(ee_all)
        re_ = self.resp_era(ee_all)
        te = self.tile_era(ee_all)
        reg_e = (ce.pow(2).sum(dim=-1) / float(ce.shape[-1]) + re_.pow(2).sum(dim=-1) / 7.0 + te.pow(2).sum(dim=-1) / 2.0).sum()
        return spec_weight * reg_s + era_weight * reg_e

    @torch.no_grad()
    def get_single_offsets(self, spec_id: int, era_id: int = 4) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dev = self.spec_emb.weight.device
        sid = torch.tensor([int(spec_id)], dtype=torch.long, device=dev)
        eid = torch.tensor([int(era_id)], dtype=torch.long, device=dev)
        cb, rb, tb = self.compute_offsets(sid, eid)
        return cb[0].detach().clone(), rb[0].detach().clone(), tb[0].detach().clone()

    @torch.no_grad()
    def export_folded_actor(
        self,
        spec_id: int = 0,
        era_id: int = 4,
        extra_offsets: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> HangzhouActor:
        """Returns a standalone Schema v3 HangzhouActor with (spec_id, era_id) and optional
        extra (ctx_off, resp_off, tile_off) algebraically folded into its biases.
        """
        out = copy.deepcopy(self.actor).eval().cpu()
        out.fold_adapters_()
        cb, rb, tb = self.get_single_offsets(spec_id, era_id)
        cb, rb, tb = cb.cpu().float(), rb.cpu().float(), tb.cpu().float()
        if extra_offsets is not None:
            cb = cb + extra_offsets[0].detach().cpu().float()
            rb = rb + extra_offsets[1].detach().cpu().float()
            tb = tb + extra_offsets[2].detach().cpu().float()
        out.ctx_mlp[0].bias.add_(cb.to(out.ctx_mlp[0].bias.dtype))
        out.resp_head[2].bias.add_(rb.to(out.resp_head[2].bias.dtype))
        out.tile_head[2].bias.add_(tb.to(out.tile_head[2].bias.dtype))
        return out


class FoldableOffsetAdapter(nn.Module):
    """Minimal foldable specialist offset adapter fitted on a strictly frozen shared backbone
    (used for group mixtures control/fan/field and strictly isolated eval-only holdouts).
    """

    def __init__(self, dim: int = 192):
        super().__init__()
        self.ctx_off = nn.Parameter(torch.zeros(dim, dtype=torch.float32))
        self.resp_off = nn.Parameter(torch.zeros(7, dtype=torch.float32))
        self.tile_off = nn.Parameter(torch.zeros(2, dtype=torch.float32))

    def reg_loss(self) -> torch.Tensor:
        return (
            self.ctx_off.pow(2).mean()
            + self.resp_off.pow(2).mean()
            + self.tile_off.pow(2).mean()
        )

    def as_tuple(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.ctx_off, self.resp_off, self.tile_off


class FastBatchedLiveV6(nn.Module):
    """Pre-folded CUDA-Graph-friendly wrapper executing all LiveV6 specialists (0..K-1)
    at a fixed era (default era=4, v5.1) in ONE single batched forward pass during PPO.
    """

    def __init__(self, cond: ConditionedHangzhouActor, era_id: int = 4):
        super().__init__()
        self.actor = copy.deepcopy(cond.actor).eval()
        self.actor.fold_adapters_()
        k = cond.num_specs
        dim = self.actor.dim
        ctx_tbl = torch.zeros(k, dim, dtype=torch.float32)
        resp_tbl = torch.zeros(k, 7, dtype=torch.float32)
        tile_tbl = torch.zeros(k, 2, dtype=torch.float32)
        with torch.no_grad():
            for sid in range(k):
                cb, rb, tb = cond.get_single_offsets(sid, era_id=era_id)
                ctx_tbl[sid] = cb.cpu().float()
                resp_tbl[sid] = rb.cpu().float()
                tile_tbl[sid] = tb.cpu().float()
        self.register_buffer("ctx_tbl", ctx_tbl)
        self.register_buffer("resp_tbl", resp_tbl)
        self.register_buffer("tile_tbl", tile_tbl)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def policy_logits(
        self,
        tile: torch.Tensor,
        seq: torch.Tensor,
        glob: torch.Tensor,
        mask: torch.Tensor,
        spec_id: torch.Tensor,
    ) -> torch.Tensor:
        t3 = tile[:, :TILE_CHANNELS_V3, :]
        g3 = glob[:, :GLOBAL_DIM_V3]
        cb = self.ctx_tbl.index_select(0, spec_id)
        rb = self.resp_tbl.index_select(0, spec_id)
        tb = self.tile_tbl.index_select(0, spec_id)
        return self.actor.policy_logits(t3, seq, g3, mask, ctx_bias=cb, resp_bias=rb, tile_bias=tb)
