"""Hangzhou Mahjong Neural Architecture:
- HangzhouActor (~4.5M params): Suit-Aware ResNet-1D + Per-Seat Chronological
  River Encoder + 4-Head Tile Self-Attention + FiLM Global Conditioning +
  Tile-Equivariant Policy Head (74 actions) + Training-only Opponent Belief Aux Heads.
- OracleCritic (~2.0M params, training only): Asymmetric privileged critic with
  HL-Gauss SymLog-spaced distributional bins decoded linearly (unbiased EV!).
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

FEATURE_SCHEMA_VERSION = 3

NUM_TILES = 34
TILE_CHANNELS_V1 = 72
TILE_CHANNELS_V2 = 80
TILE_CHANNELS = 96
SEQ_SEATS = 4
SEQ_LEN = 24
SEQ_PAD_TOKEN = 34
GLOBAL_DIM_V1 = 96
GLOBAL_DIM_V2 = 96
GLOBAL_DIM = 152
NUM_ACTIONS = 74

ORACLE_TILE_CHANNELS = 16
ORACLE_GLOBAL_DIM = 24


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(z: torch.Tensor) -> torch.Tensor:
    return torch.sign(z) * torch.expm1(torch.abs(z))


class HLGaussSupport(nn.Module):
    """SymLog-spaced categorical distributional value head with HL-Gauss targets
    and exact linear-space expectation decoding (unbiased for heavy-tailed Mahjong payoffs).
    """

    def __init__(self, num_bins: int = 101, max_abs_val: float = 25.0, sigma_ratio: float = 0.75):
        super().__init__()
        self.num_bins = num_bins
        z_max = math.log1p(max_abs_val)
        z_centers = torch.linspace(-z_max, z_max, num_bins)
        bin_width = float((2.0 * z_max) / (num_bins - 1))
        edges = torch.linspace(-z_max - 0.5 * bin_width, z_max + 0.5 * bin_width, num_bins + 1)
        self.sigma = sigma_ratio * bin_width

        self.register_buffer("z_centers", z_centers)
        self.register_buffer("z_edges", edges)
        self.register_buffer("val_centers", symexp(z_centers))

    def target_probs(self, target_linear: torch.Tensor) -> torch.Tensor:
        z = symlog(target_linear.clamp(-25.0, 25.0)).unsqueeze(-1)  # [B, 1]
        cdf = 0.5 * (1.0 + torch.erf((self.z_edges.unsqueeze(0) - z) / (self.sigma * math.sqrt(2.0))))
        probs = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(0.0)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return probs

    def loss(self, logits: torch.Tensor, target_linear: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            probs = self.target_probs(target_linear.float())
        log_probs = F.log_softmax(logits.float(), dim=-1)
        return -(probs * log_probs).sum(dim=-1).mean()

    def decode(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits.float(), dim=-1)
        return (probs * self.val_centers.unsqueeze(0)).sum(dim=-1)


class SuitAwareConv1d(nn.Module):
    """Applies kernel_size=3 convolution independently inside Wan(0..8), Bing(9..17),
    Tiao(18..26) so suit boundaries never bleed, and pointwise Conv1d on honors+joker(27..33).
    """

    def __init__(self, in_ch: int, out_ch: int, bias: bool = True):
        super().__init__()
        self.suit_conv = nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1, bias=bias)
        self.honor_conv = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, 34]
        b, c, _ = x.shape
        suited = x[:, :, :27].reshape(b, c, 3, 9).permute(0, 2, 1, 3).reshape(b * 3, c, 9)
        s_out = self.suit_conv(suited)
        out_c = s_out.shape[1]
        s_out = s_out.reshape(b, 3, out_c, 9).permute(0, 2, 1, 3).reshape(b, out_c, 27)
        h_out = self.honor_conv(x[:, :, 27:])
        return torch.cat([s_out, h_out], dim=2)


class PerSeatRiverEncoder(nn.Module):
    """Shared chronological discard-river encoder over [B, 4, 24] tile token IDs."""

    def __init__(self, emb_dim: int = 48, hidden_dim: int = 64, out_per_seat: int = 64):
        super().__init__()
        self.tile_emb = nn.Embedding(SEQ_PAD_TOKEN + 1, emb_dim, padding_idx=SEQ_PAD_TOKEN)
        self.pos_emb = nn.Parameter(torch.randn(1, SEQ_LEN, emb_dim) * 0.02)
        self.conv1 = nn.Conv1d(emb_dim, hidden_dim, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(8, hidden_dim)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(8, hidden_dim)
        self.proj = nn.Linear(hidden_dim * 2, out_per_seat)
        self.out_dim = SEQ_SEATS * out_per_seat

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        # seq: [B, 4, 24] int32/int64
        b = seq.shape[0]
        seq_long = seq.long().clamp(0, SEQ_PAD_TOKEN)
        flat = seq_long.reshape(b * SEQ_SEATS, SEQ_LEN)
        valid = (flat != SEQ_PAD_TOKEN).to(self.pos_emb.dtype)  # [B*4, 24]
        valid_3d = valid.unsqueeze(1)  # [B*4, 1, 24]

        h = (self.tile_emb(flat) + self.pos_emb) * valid.unsqueeze(-1)  # [B*4, 24, E]
        h = h.transpose(1, 2)  # [B*4, E, 24]
        h = F.silu(self.norm1(self.conv1(h))) * valid_3d
        h = F.silu(self.norm2(self.conv2(h))) * valid_3d

        # Masked mean + masked max pooling (100% ONNX friendly)
        denom = valid_3d.sum(dim=2).clamp_min(1.0)
        mean_pool = h.sum(dim=2) / denom
        neg_big = (1.0 - valid_3d) * (-1e4)
        max_pool = (h + neg_big).max(dim=2).values
        has_any = (valid_3d.sum(dim=2) > 0.5).to(h.dtype)
        max_pool = max_pool * has_any

        pooled = F.silu(self.proj(torch.cat([mean_pool, max_pool], dim=-1)))
        return pooled.reshape(b, self.out_dim)


class SuitFiLMResBlock(nn.Module):
    """Suit-aware residual block with FiLM global conditioning and Squeeze-Excitation."""

    def __init__(self, dim: int, ctx_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, dim)
        self.conv1 = SuitAwareConv1d(dim, dim, bias=False)
        self.norm2 = nn.GroupNorm(8, dim)
        self.film = nn.Linear(ctx_dim, dim * 2)
        self.conv2 = SuitAwareConv1d(dim, dim, bias=False)
        self.se1 = nn.Linear(dim, dim // 4)
        self.se2 = nn.Linear(dim // 4, dim)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        gamma, beta = self.film(ctx).chunk(2, dim=-1)
        h = self.norm2(h) * (1.0 + gamma.unsqueeze(-1)) + beta.unsqueeze(-1)
        h = self.conv2(F.silu(h))
        se = torch.sigmoid(self.se2(F.silu(self.se1(h.mean(dim=-1)))))
        return x + h * se.unsqueeze(-1)


class TileSelfAttentionBlock(nn.Module):
    """Explicit ONNX-clean Multi-Head Self-Attention + FFN over the 34 tile tokens."""

    def __init__(self, dim: int, num_heads: int = 4):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

        self.norm2 = nn.LayerNorm(dim)
        self.ff1 = nn.Linear(dim, dim * 2)
        self.ff2 = nn.Linear(dim * 2, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, 34] -> work in [B, 34, C]
        t = x.transpose(1, 2)
        b, n, c = t.shape

        h = self.norm1(t)
        qkv = self.qkv(h).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, n, c)
        t = t + self.proj(out)

        t = t + self.ff2(F.silu(self.ff1(self.norm2(t))))
        return t.transpose(1, 2)


class HangzhouActor(nn.Module):
    """End-to-end Hangzhou Mahjong Actor policy network (~4.5M params).
    Exported cleanly to ONNX (strip aux heads in ActorONNXWrapper).
    """

    def __init__(self, dim: int = 192, num_conv_blocks: int = 6, num_attn_blocks: int = 2):
        super().__init__()
        self.dim = dim
        self.river_enc = PerSeatRiverEncoder(emb_dim=48, hidden_dim=64, out_per_seat=64)
        self.ctx_mlp = nn.Sequential(
            nn.Linear(GLOBAL_DIM + self.river_enc.out_dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
        )
        self.stem = SuitAwareConv1d(TILE_CHANNELS, dim)
        self.conv_blocks = nn.ModuleList([SuitFiLMResBlock(dim, dim) for _ in range(num_conv_blocks)])
        self.attn_blocks = nn.ModuleList([TileSelfAttentionBlock(dim, num_heads=4) for _ in range(num_attn_blocks)])
        self.final_norm = nn.GroupNorm(8, dim)

        # Tile-equivariant output head for Discard[0..33] and SelfGang[41..73]
        self.tile_head = nn.Sequential(
            nn.Conv1d(dim, dim // 2, kernel_size=1),
            nn.SiLU(),
            nn.Conv1d(dim // 2, 2, kernel_size=1),
        )
        # Global/response output head for [Hu(34), Pass(35), Peng(36), ChiLow(37), ChiMid(38), ChiHigh(39), MingGang(40)]
        self.resp_head = nn.Sequential(
            nn.Linear(dim * 3, dim),
            nn.SiLU(),
            nn.Linear(dim, 7),
        )

        # Schema v3 zero-output-initialized direct residual shortcuts (exact step-0 parity with v2 GrandSoup):
        # 1) Direct tile-efficiency / self-gang shortcut from appended channels 80..95 -> [Discard, SelfGang]
        self.tile_shortcut = nn.Conv1d(TILE_CHANNELS - TILE_CHANNELS_V2, 2, kernel_size=1)
        nn.init.zeros_(self.tile_shortcut.weight)
        nn.init.zeros_(self.tile_shortcut.bias)
        # 2) Direct action-conditioned response & Hu-vs-continuation shortcut from appended globals 96..151
        #    plus [isDealer(3), liveWall(19), ownJokers(22), canHu(39), huFanLog(40)] -> 61 dims -> 32 -> 7.
        #    Zero-initialize ONLY the final projection so layer-1 gradients flow cleanly at step 1 while output==0 at step 0.
        self.resp_shortcut = nn.Sequential(
            nn.Linear((GLOBAL_DIM - GLOBAL_DIM_V2) + 5, 32),
            nn.SiLU(),
            nn.Linear(32, 7),
        )
        nn.init.zeros_(self.resp_shortcut[2].weight)
        nn.init.zeros_(self.resp_shortcut[2].bias)

        # Schema v5 bias-free separate residual adapters on appended Schema v3 inputs so AdamW
        # can assign higher LRs to new features without reparameterizing legacy stem/ctx slices.
        # Algebraically folded into stem[:, 80:] and ctx_mlp[0][:, 96:152] on ONNX export.
        self.stem_v3 = SuitAwareConv1d(TILE_CHANNELS - TILE_CHANNELS_V2, dim, bias=False)
        nn.init.zeros_(self.stem_v3.suit_conv.weight)
        nn.init.zeros_(self.stem_v3.honor_conv.weight)
        self.ctx_v3 = nn.Linear(GLOBAL_DIM - GLOBAL_DIM_V2, dim, bias=False)
        nn.init.zeros_(self.ctx_v3.weight)
        self._adapters_folded = False

        # Differentiable gated early-turn efficiency residual (0.0 by default for exact legacy parity;
        # analytically initialized to beta_sh2=1.35, beta_sh3=2.50 in v5-analytic-init and trainable in PPO).
        self.eff_beta_sh2 = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.eff_beta_sh3 = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        # Training-only auxiliary opponent-belief heads (never exported to ONNX)
        self.aux_opp_state = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.SiLU(),
            nn.Linear(dim, 3 * (2 + 4)),  # per opp: [tenpai_logit, baotou_logit, joker_0..3_logits]
        )
        self.aux_opp_tiles = nn.Sequential(
            nn.Conv1d(dim, dim // 2, kernel_size=1),
            nn.SiLU(),
            nn.Conv1d(dim // 2, 6, kernel_size=1),  # 3 opps x (>=1, >=2) binary logits
        )

    def encode_backbone(
        self,
        tile: torch.Tensor,
        seq: torch.Tensor,
        glob: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        river_emb = self.river_enc(seq)
        ctx_in = torch.cat([glob, river_emb], dim=-1)
        if self._adapters_folded:
            ctx = self.ctx_mlp(ctx_in)
            x = self.stem(tile)
        else:
            ctx0 = self.ctx_mlp[0](ctx_in) + self.ctx_v3(glob[:, GLOBAL_DIM_V2:])
            ctx = self.ctx_mlp[1:](ctx0)
            x = self.stem(tile) + self.stem_v3(tile[:, TILE_CHANNELS_V2:, :])
        for blk in self.conv_blocks:
            x = blk(x, ctx)
        for ablk in self.attn_blocks:
            x = ablk(x)
        x = F.silu(self.final_norm(x))

        # Focus tile embedding: drawn tile (ch 4) or pending last discard (ch 5)
        focus_w = (tile[:, 4, :] + tile[:, 5, :]).clamp(0.0, 1.0)
        focus_emb = (x * focus_w.unsqueeze(1)).sum(dim=-1)
        return x, ctx, focus_emb

    @torch.no_grad()
    def fold_v3_adapters_(self) -> None:
        """Algebraically folds stem_v3 and ctx_v3 into stem[:, 80:] and ctx_mlp[0][:, 96:152]
        so exported ONNX graphs incur zero extra projection FLOPs while remaining bit-equivalent.
        """
        if self._adapters_folded:
            return
        self.stem.suit_conv.weight[:, TILE_CHANNELS_V2:, :].add_(self.stem_v3.suit_conv.weight)
        self.stem.honor_conv.weight[:, TILE_CHANNELS_V2:, :].add_(self.stem_v3.honor_conv.weight)
        self.ctx_mlp[0].weight[:, GLOBAL_DIM_V2:GLOBAL_DIM].add_(self.ctx_v3.weight)
        self.stem_v3.suit_conv.weight.zero_()
        self.stem_v3.honor_conv.weight.zero_()
        self.ctx_v3.weight.zero_()
        self._adapters_folded = True

    def param_groups_v5(
        self,
        base_lr: float,
        adapter_lr: float,
        shortcut_lr: float,
        weight_decay: float = 1e-4,
    ):
        """Partitions parameters into (legacy, adapter, shortcut) groups with distinct LRs."""
        legacy_p, adapter_p, shortcut_p = [], [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("stem_v3.") or name.startswith("ctx_v3."):
                adapter_p.append(p)
            elif (
                name.startswith("tile_shortcut.")
                or name.startswith("resp_shortcut.")
                or name in ("eff_beta_sh2", "eff_beta_sh3")
            ):
                shortcut_p.append(p)
            else:
                legacy_p.append(p)
        groups = []
        if legacy_p:
            groups.append({"name": "legacy", "params": legacy_p, "lr": base_lr, "base_lr": base_lr, "weight_decay": weight_decay})
        if adapter_p:
            groups.append({"name": "adapter", "params": adapter_p, "lr": adapter_lr, "base_lr": adapter_lr, "weight_decay": weight_decay})
        if shortcut_p:
            groups.append({"name": "shortcut", "params": shortcut_p, "lr": shortcut_lr, "base_lr": shortcut_lr, "weight_decay": 0.0})
        return groups

    def policy_logits(
        self,
        tile: torch.Tensor,
        seq: torch.Tensor,
        glob: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        x, ctx, focus_emb = self.encode_backbone(tile, seq, glob)
        return self._logits_from_features(x, ctx, focus_emb, tile, glob, mask)

    def _logits_from_features(
        self,
        x: torch.Tensor,
        ctx: torch.Tensor,
        focus_emb: torch.Tensor,
        tile: torch.Tensor,
        glob: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        tile_out = self.tile_head(x) + self.tile_shortcut(tile[:, TILE_CHANNELS_V2:, :])  # [B, 2, 34]
        discard_logits = tile_out[:, 0, :]  # [B, 34]
        gang_logits = tile_out[:, 1, :33]  # [B, 33]

        # Differentiable gated early-turn efficiency residual (ONNX-clean; exact 0 when betas == 0).
        dt = discard_logits.dtype
        mask_f = mask.to(dt)
        b2 = self.eff_beta_sh2.clamp(0.0, 3.5).to(dt)
        b3 = self.eff_beta_sh3.clamp(0.0, 3.5).to(dt)
        g98 = glob[:, 98].float().clamp(0.0, 0.95)
        s_val = (4.0 * g98) / (1.0 - g98).clamp_min(1e-4)
        u2 = (s_val - 1.0).clamp(0.0, 1.0)
        w_s2 = (u2 * u2 * (3.0 - 2.0 * u2)).to(dt)
        u3 = (s_val - 2.0).clamp(0.0, 1.0)
        w_s3 = (u3 * u3 * (3.0 - 2.0 * u3)).to(dt)
        uw = ((64.0 * glob[:, 19].float() - 16.0) / 24.0).clamp(0.0, 1.0)
        w_wall = (uw * uw * (3.0 - 2.0 * uw)).to(dt)
        w_joker = torch.where(
            glob[:, 22] >= 0.375,
            torch.tensor(0.5, dtype=dt, device=discard_logits.device),
            torch.tensor(1.0, dtype=dt, device=discard_logits.device),
        )
        is_disc_only = (
            (glob[:, 0] > 0.5)
            & (mask_f[:, 34] < 0.5)
            & (mask_f[:, 41:].sum(dim=-1) < 0.5)
            & (mask_f[:, :34].sum(dim=-1) > 1.5)
        ).to(dt)
        eff_beta = (b2 * w_s2 + (b3 - b2) * w_s3) * w_wall * w_joker * is_disc_only
        eff_term = (tile[:, 81, :] * (1.0 + tile[:, 85, :] - tile[:, 84, :])).to(dt)
        discard_logits = discard_logits + eff_beta.unsqueeze(-1) * eff_term

        pooled = x.mean(dim=-1)
        resp_in = torch.cat(
            [glob[:, GLOBAL_DIM_V2:], glob[:, 3:4], glob[:, 19:20], glob[:, 22:23], glob[:, 39:41]],
            dim=-1,
        )
        resp_logits = self.resp_head(torch.cat([pooled, focus_emb, ctx], dim=-1)) + self.resp_shortcut(resp_in)  # [B, 7]

        raw_logits = torch.cat([discard_logits, resp_logits, gang_logits], dim=-1)  # [B, 74]
        return raw_logits + (1.0 - mask_f) * (-1e9)

    def forward(
        self,
        tile: torch.Tensor,
        seq: torch.Tensor,
        glob: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        x, ctx, focus_emb = self.encode_backbone(tile, seq, glob)
        logits = self._logits_from_features(x, ctx, focus_emb, tile, glob, mask)

        pooled = x.mean(dim=-1)
        opp_state = self.aux_opp_state(torch.cat([pooled, ctx], dim=-1)).reshape(-1, 3, 6)
        opp_tiles = self.aux_opp_tiles(x).reshape(-1, 3, 2, NUM_TILES)
        aux = {
            "opp_tenpai_bt": opp_state[:, :, :2],  # [B, 3, 2]
            "opp_jokers": opp_state[:, :, 2:],     # [B, 3, 4]
            "opp_tiles": opp_tiles,                # [B, 3, 2, 34]
        }
        return logits, aux


class ActorONNXWrapper(nn.Module):
    """Thin export wrapper that strictly strips auxiliary heads and outputs
    masked policy logits [B, 74] in FP32 for Go ONNX Runtime inference.
    """

    def __init__(self, actor: HangzhouActor):
        super().__init__()
        self.actor = actor

    def forward(
        self,
        tile: torch.Tensor,
        seq: torch.Tensor,
        glob: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        return self.actor.policy_logits(tile, seq, glob, mask)


class OracleCritic(nn.Module):
    """Asymmetric Privileged Critic (training only). Receives both public/own
    observations and exact opponent hands + remaining wall counts, outputting
    HL-Gauss SymLog-spaced distributions for both round delta and 8-round match return.
    """

    def __init__(self, dim: int = 160, num_blocks: int = 4, num_bins: int = 101):
        super().__init__()
        self.support = HLGaussSupport(num_bins=num_bins, max_abs_val=25.0)
        self.river_enc = PerSeatRiverEncoder(emb_dim=32, hidden_dim=48, out_per_seat=48)
        self.ctx_mlp = nn.Sequential(
            nn.Linear(GLOBAL_DIM + ORACLE_GLOBAL_DIM + self.river_enc.out_dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
        )
        self.stem = SuitAwareConv1d(TILE_CHANNELS + ORACLE_TILE_CHANNELS, dim)
        self.blocks = nn.ModuleList([SuitFiLMResBlock(dim, dim) for _ in range(num_blocks)])
        self.attn = TileSelfAttentionBlock(dim, num_heads=4)
        self.norm = nn.GroupNorm(8, dim)

        self.round_head = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.SiLU(),
            nn.Linear(dim, num_bins),
        )
        self.match_head = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.SiLU(),
            nn.Linear(dim, num_bins),
        )

    def forward(
        self,
        tile: torch.Tensor,
        seq: torch.Tensor,
        glob: torch.Tensor,
        o_tile: torch.Tensor,
        o_glob: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        riv = self.river_enc(seq)
        ctx = self.ctx_mlp(torch.cat([glob, o_glob, riv], dim=-1))
        x = self.stem(torch.cat([tile, o_tile], dim=1))
        for blk in self.blocks:
            x = blk(x, ctx)
        x = self.attn(x)
        x = F.silu(self.norm(x))
        h = torch.cat([x.mean(dim=-1), ctx], dim=-1)
        return self.round_head(h), self.match_head(h)

    def predict_values(
        self,
        tile: torch.Tensor,
        seq: torch.Tensor,
        glob: torch.Tensor,
        o_tile: torch.Tensor,
        o_glob: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        r_logits, m_logits = self.forward(tile, seq, glob, o_tile, o_glob)
        return self.support.decode(r_logits), self.support.decode(m_logits)


def compute_aux_belief_loss(
    aux: Dict[str, torch.Tensor],
    o_tile: torch.Tensor,
    o_glob: torch.Tensor,
) -> torch.Tensor:
    """Computes opponent-belief auxiliary losses directly from Oracle tensors:
    - o_tile: [B, 16, 34] -> rel opps 1..3 hold >=1 at ch 0,4,8 and >=2 at ch 1,5,9
    - o_glob: [B, 24]     -> per opp (8 floats): [..., 3=baotou, 4=jokers/4, ..., 7=tenpai]
    """
    b = o_glob.shape[0]
    og = o_glob.reshape(b, 3, 8)
    tgt_tenpai_bt = torch.stack([og[:, :, 7], og[:, :, 3]], dim=-1)  # [B, 3, 2]
    loss_tb = F.binary_cross_entropy_with_logits(aux["opp_tenpai_bt"].float(), tgt_tenpai_bt.float())

    tgt_jokers = torch.round(og[:, :, 4] * 4.0).long().clamp(0, 3)  # [B, 3]
    loss_jk = F.cross_entropy(aux["opp_jokers"].float().reshape(-1, 4), tgt_jokers.reshape(-1))

    ot = o_tile[:, :12, :].reshape(b, 3, 4, NUM_TILES)[:, :, :2, :]  # >=1 and >=2
    loss_tiles = F.binary_cross_entropy_with_logits(aux["opp_tiles"].float(), ot.float())
    return loss_tb + 0.5 * loss_jk + 1.5 * loss_tiles


def load_actor_compat(actor: HangzhouActor, state_dict: Dict[str, torch.Tensor]) -> None:
    """Loads a v1 (72ch/96g), v2 (80ch/96g), or v3 (96ch/152g) HangzhouActor state_dict into actor.
    Zero-initializes appended tile channels, appended global inputs (relocating river_emb),
    and missing v3 residual shortcuts so step-0 policy outputs match the loaded checkpoint.
    """
    cur_sd = actor.state_dict()
    sd = {k: v.clone() for k, v in state_dict.items()}

    # 1. Expand stem tile channels (72/80 -> 96)
    for key in ("stem.suit_conv.weight", "stem.honor_conv.weight"):
        if key in sd:
            old_w = sd[key]
            cur_w = cur_sd[key]
            if old_w.shape != cur_w.shape:
                assert old_w.shape[0] == cur_w.shape[0] and old_w.shape[2:] == cur_w.shape[2:] and old_w.shape[1] < cur_w.shape[1], (
                    f"incompatible actor {key}: old={tuple(old_w.shape)} cur={tuple(cur_w.shape)}"
                )
                new_w = torch.zeros_like(cur_w, device=old_w.device, dtype=old_w.dtype)
                new_w[:, : old_w.shape[1], :] = old_w
                sd[key] = new_w

    # 2. Expand ctx_mlp.0.weight globals (96 -> 152) while relocating river_emb (256 dims) to the end!
    ctx_key = "ctx_mlp.0.weight"
    if ctx_key in sd:
        old_w = sd[ctx_key]
        cur_w = cur_sd[ctx_key]
        if old_w.shape != cur_w.shape:
            river_dim = actor.river_enc.out_dim
            old_g = old_w.shape[1] - river_dim
            new_g = cur_w.shape[1] - river_dim
            assert old_w.shape[0] == cur_w.shape[0] and old_g > 0 and old_g < new_g, (
                f"incompatible actor {ctx_key}: old={tuple(old_w.shape)} cur={tuple(cur_w.shape)}"
            )
            new_w = torch.zeros_like(cur_w, device=old_w.device, dtype=old_w.dtype)
            new_w[:, :old_g] = old_w[:, :old_g]
            new_w[:, new_g:] = old_w[:, old_g:]
            sd[ctx_key] = new_w

    # 3. Populate zero-output-initialized Schema v3/v5 shortcuts, adapters & eff_beta params if absent.
    for key in cur_sd:
        if key not in sd and (
            key.startswith("tile_shortcut.")
            or key.startswith("resp_shortcut.")
            or key.startswith("stem_v3.")
            or key.startswith("ctx_v3.")
            or key in ("eff_beta_sh2", "eff_beta_sh3")
        ):
            sd[key] = cur_sd[key].clone()

    actor.load_state_dict(sd, strict=True)


def load_critic_compat(critic: OracleCritic, state_dict: Dict[str, torch.Tensor]) -> None:
    """Loads a v1 (72+16ch/96g), v2 (80+16ch/96g), or v3 (96+16ch/152g) OracleCritic state_dict,
    zero-initializing only newly appended actor tile/global inputs while preserving all
    privileged oracle channels/globals and river embeddings at their exact relocated offsets.
    """
    cur_sd = critic.state_dict()
    sd = {k: v.clone() for k, v in state_dict.items()}

    for key in ("stem.suit_conv.weight", "stem.honor_conv.weight"):
        if key in sd:
            old_w = sd[key]
            cur_w = cur_sd[key]
            if old_w.shape != cur_w.shape:
                old_actor_c = old_w.shape[1] - ORACLE_TILE_CHANNELS
                new_actor_c = cur_w.shape[1] - ORACLE_TILE_CHANNELS
                assert old_w.shape[0] == cur_w.shape[0] and old_actor_c > 0 and old_actor_c < new_actor_c, (
                    f"incompatible critic {key}: old={tuple(old_w.shape)} cur={tuple(cur_w.shape)}"
                )
                new_w = torch.zeros_like(cur_w, device=old_w.device, dtype=old_w.dtype)
                new_w[:, :old_actor_c, :] = old_w[:, :old_actor_c, :]
                new_w[:, new_actor_c:, :] = old_w[:, old_actor_c:, :]
                sd[key] = new_w

    ctx_key = "ctx_mlp.0.weight"
    if ctx_key in sd:
        old_w = sd[ctx_key]
        cur_w = cur_sd[ctx_key]
        if old_w.shape != cur_w.shape:
            tail_dim = ORACLE_GLOBAL_DIM + critic.river_enc.out_dim
            old_g = old_w.shape[1] - tail_dim
            new_g = cur_w.shape[1] - tail_dim
            assert old_w.shape[0] == cur_w.shape[0] and old_g > 0 and old_g < new_g, (
                f"incompatible critic {ctx_key}: old={tuple(old_w.shape)} cur={tuple(cur_w.shape)}"
            )
            new_w = torch.zeros_like(cur_w, device=old_w.device, dtype=old_w.dtype)
            new_w[:, :old_g] = old_w[:, :old_g]
            new_w[:, new_g:] = old_w[:, old_g:]
            sd[ctx_key] = new_w

    critic.load_state_dict(sd, strict=True)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
