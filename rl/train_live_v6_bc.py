"""Train shared UID/era-conditioned LiveV6 BC opponent suite (Schema v3),
fit foldable group adapters (control/fan/field) and strictly isolated eval-only
holdout adapters (hello, tang, gada + 8-fold LORO), export individually folded
ONNX models, verify batched-vs-ONNX parity, and emit full fidelity calibration report.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F

from device_utils import (
    add_device_arg,
    autocast_ctx,
    configure_device,
    default_bin_path,
    get_device_name,
    select_device,
    supports_bf16,
)
from export_onnx import export_actor_onnx
from live_v6_model import (
    ConditionedHangzhouActor,
    FoldableOffsetAdapter,
    GROUP_MEMBERS,
    KEY_TO_SPEC_ID,
    NUM_ERAS,
    NUM_SHARED_SPECS,
    SPEC_ID_TO_KEY,
)
from model import (
    GLOBAL_DIM_V3,
    HangzhouActor,
    NUM_ACTIONS,
    TILE_CHANNELS_V3,
    compute_aux_belief_loss,
    count_parameters,
    load_actor_compat,
)
from shm_bridge import ShardServerClient

EXPORT_INDIVIDUAL_KEYS = [
    "pooled", "dami", "ajin", "aaa", "nomad", "cat", "shiye", "youmiya",
    "qing", "meng", "jiegeng", "evil", "yinglong", "startears",
]


def load_partition_to_ram(
    rldata_bin: str,
    shard_dir: str,
    prefix: str,
    workers: int,
    batch_size: int = 2048,
    schema: int = 3,
    keep_oracle: bool = True,
) -> Dict[str, np.ndarray]:
    """Loads an entire shard partition (already v3-encoded via Go SHM) into compact CPU arrays."""
    client = ShardServerClient([
        rldata_bin, "-mode", "serve-shards",
        "-dir", shard_dir, "-prefix", prefix,
        "-batch", str(batch_size), "-workers", str(workers),
        "-schema", str(schema), "-shuffle-seed", "42",
    ])
    try:
        n = client.total_frames
        out: Dict[str, np.ndarray] = {
            "tile": np.empty((n, TILE_CHANNELS_V3, 34), dtype=np.float16),
            "seq": np.empty((n, 4, 24), dtype=np.uint8),
            "glob": np.empty((n, GLOBAL_DIM_V3), dtype=np.float16),
            "mask": np.empty((n, NUM_ACTIONS), dtype=np.uint8),
            "action": np.empty(n, dtype=np.uint8),
            "weight": np.empty(n, dtype=np.float32),
            "spec_id": np.empty(n, dtype=np.uint8),
            "era_id": np.empty(n, dtype=np.uint8),
        }
        if keep_oracle:
            out["o_tile"] = np.empty((n, 12, 34), dtype=np.uint8)
            out["o_glob"] = np.empty((n, 24), dtype=np.float16)
        pos = 0
        while True:
            item = client.next_batch()
            if item is None:
                break
            v, cnt = item
            sl = slice(pos, pos + cnt)
            out["tile"][sl] = v["tile"][:cnt, :TILE_CHANNELS_V3, :].astype(np.float16)
            out["seq"][sl] = v["seq"][:cnt].astype(np.uint8)
            out["glob"][sl] = v["glob"][:cnt, :GLOBAL_DIM_V3].astype(np.float16)
            out["mask"][sl] = v["mask"][:cnt]
            out["action"][sl] = v["action"][:cnt].astype(np.uint8)
            out["weight"][sl] = v["weight"][:cnt]
            out["spec_id"][sl] = v["spec_id"][:cnt].astype(np.uint8)
            out["era_id"][sl] = v["era_id"][:cnt].astype(np.uint8)
            if keep_oracle:
                out["o_tile"][sl] = (v["o_tile"][:cnt, :12, :] > 0.5).astype(np.uint8)
                out["o_glob"][sl] = v["o_glob"][:cnt, :24].astype(np.float16)
            pos += cnt
        assert pos == n, f"expected {n} frames, got {pos}"
        return out
    finally:
        client.close()


def slice_batch(data: Dict[str, np.ndarray], idx: np.ndarray, device: torch.device) -> Dict[str, torch.Tensor]:
    b = {
        "tile": torch.from_numpy(data["tile"][idx]).to(device=device, dtype=torch.float32, non_blocking=True),
        "seq": torch.from_numpy(data["seq"][idx]).to(device=device, dtype=torch.int32, non_blocking=True),
        "glob": torch.from_numpy(data["glob"][idx]).to(device=device, dtype=torch.float32, non_blocking=True),
        "mask": torch.from_numpy(data["mask"][idx]).to(device=device, dtype=torch.float32, non_blocking=True),
        "action": torch.from_numpy(data["action"][idx]).to(device=device, dtype=torch.long, non_blocking=True),
        "weight": torch.from_numpy(data["weight"][idx]).to(device=device, dtype=torch.float32, non_blocking=True),
        "spec_id": torch.from_numpy(data["spec_id"][idx]).to(device=device, dtype=torch.long, non_blocking=True),
        "era_id": torch.from_numpy(data["era_id"][idx]).to(device=device, dtype=torch.long, non_blocking=True),
    }
    if "o_tile" in data:
        ot = torch.from_numpy(data["o_tile"][idx]).to(device=device, dtype=torch.float32, non_blocking=True)
        b["o_tile"] = ot
        b["o_glob"] = torch.from_numpy(data["o_glob"][idx]).to(device=device, dtype=torch.float32, non_blocking=True)
    return b


def concat_datasets(parts: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    keys = list(parts[0].keys())
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in keys}


def init_cal_acc() -> Dict[str, float]:
    return {
        "n": 0, "nll": 0.0, "ok": 0,
        "dn": 0, "dok": 0, "rn": 0, "rok": 0,
        "hu_n": 0, "hu_p": 0.0, "hu_e": 0, "hu_pa": 0,
        "peng_n": 0, "peng_p": 0.0, "peng_e": 0, "peng_pa": 0,
        "chi_n": 0, "chi_p": 0.0, "chi_e": 0, "chi_pa": 0,
        "ming_n": 0, "ming_p": 0.0, "ming_e": 0, "ming_pa": 0,
        "an_n": 0, "an_p": 0.0, "an_e": 0, "an_pa": 0,
        "butp_n": 0, "butp_p": 0.0, "butp_e": 0, "butp_pa": 0,
        "bunt_n": 0, "bunt_p": 0.0, "bunt_e": 0, "bunt_pa": 0,
    }


def update_cal(acc: Dict[str, float], logits_f: torch.Tensor, tile: torch.Tensor, glob: torch.Tensor, mask: torch.Tensor, action: torch.Tensor) -> None:
    if logits_f.shape[0] == 0:
        return
    lp = F.log_softmax(logits_f, dim=-1)
    pr = lp.exp()
    ce = F.nll_loss(lp, action, reduction="sum").item()
    preds = logits_f.argmax(dim=-1)
    ok = (preds == action)
    is_d = glob[:, 0] > 0.5
    is_r = ~is_d
    m = mask > 0.5

    acc["n"] += int(action.numel())
    acc["nll"] += float(ce)
    acc["ok"] += int(ok.sum().item())
    acc["dn"] += int(is_d.sum().item())
    acc["dok"] += int((ok & is_d).sum().item())
    acc["rn"] += int(is_r.sum().item())
    acc["rok"] += int((ok & is_r).sum().item())

    def add_rate(key: str, opp: torch.Tensor, prob_act: torch.Tensor, emp_act: torch.Tensor, arg_act: torch.Tensor):
        c = int(opp.sum().item())
        if c == 0:
            return
        acc[key + "_n"] += c
        acc[key + "_p"] += float(prob_act[opp].sum().item())
        acc[key + "_e"] += int((opp & emp_act).sum().item())
        acc[key + "_pa"] += int((opp & arg_act).sum().item())

    add_rate("hu", m[:, 34], pr[:, 34], action == 34, preds == 34)
    add_rate("peng", m[:, 36], pr[:, 36], action == 36, preds == 36)
    has_chi = m[:, 37:40].any(dim=-1)
    add_rate("chi", has_chi, pr[:, 37:40].sum(dim=-1), (action >= 37) & (action <= 39), (preds >= 37) & (preds <= 39))
    add_rate("ming", m[:, 40], pr[:, 40], action == 40, preds == 40)

    sg = m[:, 41:74]
    is_an = sg & (tile[:, 95, :33] < 0.5)
    is_butp = sg & (tile[:, 95, :33] > 0.5) & (tile[:, 73, :33] > 0.5)
    is_bunt = sg & (tile[:, 95, :33] > 0.5) & (tile[:, 73, :33] <= 0.5)
    act_oh = F.one_hot(action, NUM_ACTIONS)[:, 41:74] > 0
    prd_oh = F.one_hot(preds, NUM_ACTIONS)[:, 41:74] > 0
    add_rate("an", is_an.any(dim=-1), (pr[:, 41:74] * is_an.float()).sum(dim=-1), (act_oh & is_an).any(dim=-1), (prd_oh & is_an).any(dim=-1))
    add_rate("butp", is_butp.any(dim=-1), (pr[:, 41:74] * is_butp.float()).sum(dim=-1), (act_oh & is_butp).any(dim=-1), (prd_oh & is_butp).any(dim=-1))
    add_rate("bunt", is_bunt.any(dim=-1), (pr[:, 41:74] * is_bunt.float()).sum(dim=-1), (act_oh & is_bunt).any(dim=-1), (prd_oh & is_bunt).any(dim=-1))


def finalize_cal(acc: Dict[str, float]) -> Dict[str, float]:
    n = max(1, int(acc["n"]))
    out = {
        "n": int(acc["n"]),
        "nll": round(acc["nll"] / n, 5),
        "top1": round(acc["ok"] / n, 5),
        "draw_top1": round(acc["dok"] / max(1, int(acc["dn"])), 5),
        "resp_top1": round(acc["rok"] / max(1, int(acc["rn"])), 5),
    }
    for k in ("hu", "peng", "chi", "ming", "an", "butp", "bunt"):
        cn = int(acc[k + "_n"])
        if cn > 0:
            out[k] = {
                "n": cn,
                "emp": round(acc[k + "_e"] / cn, 4),
                "prob": round(acc[k + "_p"] / cn, 4),
                "argmax": round(acc[k + "_pa"] / cn, 4),
            }
    return out


@torch.no_grad()
def eval_model_on_data(
    cond: ConditionedHangzhouActor,
    data: Dict[str, np.ndarray],
    device: torch.device,
    batch_size: int = 2048,
    force_spec_id: Optional[int] = None,
    force_era_id: Optional[int] = None,
    extra_offsets: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    per_spec: bool = False,
    filter_idx: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
    cond.eval()
    idxs = filter_idx if filter_idx is not None else np.arange(data["action"].shape[0])
    tot = init_cal_acc()
    by_spec: Dict[int, Dict[str, float]] = defaultdict(init_cal_acc)
    eo = None
    if extra_offsets is not None:
        eo = (extra_offsets[0].to(device), extra_offsets[1].to(device), extra_offsets[2].to(device))
    for s in range(0, idxs.size, batch_size):
        bi = idxs[s : s + batch_size]
        b = slice_batch(data, bi, device)
        sid = torch.full_like(b["spec_id"], int(force_spec_id)) if force_spec_id is not None else b["spec_id"]
        eid = torch.full_like(b["era_id"], int(force_era_id)) if force_era_id is not None else b["era_id"]
        cb, rb, tb = cond.compute_offsets(sid, eid)
        if eo is not None:
            cb = cb + eo[0].unsqueeze(0)
            rb = rb + eo[1].unsqueeze(0)
            tb = tb + eo[2].unsqueeze(0)
        with autocast_ctx(device, enabled=supports_bf16(device)):
            logits = cond.actor.policy_logits(b["tile"], b["seq"], b["glob"], b["mask"], ctx_bias=cb, resp_bias=rb, tile_bias=tb)
        lf = logits.float()
        update_cal(tot, lf, b["tile"], b["glob"], b["mask"], b["action"])
        if per_spec:
            orig_sid = b["spec_id"].cpu().numpy()
            for u in np.unique(orig_sid):
                sub = torch.from_numpy(np.nonzero(orig_sid == u)[0]).to(device)
                update_cal(by_spec[int(u)], lf[sub], b["tile"][sub], b["glob"][sub], b["mask"][sub], b["action"][sub])
    ps_out = {SPEC_ID_TO_KEY.get(k, str(k)): finalize_cal(v) for k, v in sorted(by_spec.items())}
    return finalize_cal(tot), ps_out


def fit_foldable_adapter(
    cond: ConditionedHangzhouActor,
    train_data: Dict[str, np.ndarray],
    device: torch.device,
    filter_idx: Optional[np.ndarray] = None,
    epochs: int = 8,
    batch_size: int = 1024,
    lr: float = 0.04,
    reg_lambda: float = 0.05,
    base_era_id: Optional[int] = None,
    use_weights: bool = True,
    seed: int = 123,
) -> FoldableOffsetAdapter:
    """Fits a tiny foldable (ctx_off, resp_off, tile_off) adapter on a strictly frozen backbone."""
    cond.eval()
    for p in cond.parameters():
        p.requires_grad_(False)
    adapter = FoldableOffsetAdapter(dim=cond.actor.dim).to(device)
    opt = torch.optim.Adam(adapter.parameters(), lr=lr)
    idxs = (filter_idx.copy() if filter_idx is not None else np.arange(train_data["action"].shape[0]))
    n = max(1, idxs.size)
    rng = np.random.default_rng(seed)
    steps_per_ep = max(1, (n + batch_size - 1) // batch_size)
    tot_steps = steps_per_ep * epochs
    step = 0
    for ep in range(epochs):
        rng.shuffle(idxs)
        for s in range(0, n, batch_size):
            bi = idxs[s : s + batch_size]
            b = slice_batch(train_data, bi, device)
            sid0 = torch.zeros_like(b["spec_id"])
            eid = torch.full_like(b["era_id"], int(base_era_id)) if base_era_id is not None else b["era_id"]
            with torch.no_grad():
                cb0, rb0, tb0 = cond.compute_offsets(sid0, eid)
            cb = cb0 + adapter.ctx_off.unsqueeze(0)
            rb = rb0 + adapter.resp_off.unsqueeze(0)
            tb = tb0 + adapter.tile_off.unsqueeze(0)
            frac = step / max(1, tot_steps)
            for pg in opt.param_groups:
                pg["lr"] = lr * (0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * frac)))
            opt.zero_grad(set_to_none=True)
            with autocast_ctx(device, enabled=supports_bf16(device)):
                logits = cond.actor.policy_logits(b["tile"], b["seq"], b["glob"], b["mask"], ctx_bias=cb, resp_bias=rb, tile_bias=tb)
            ce_per = F.cross_entropy(logits.float(), b["action"], reduction="none")
            if use_weights:
                w = b["weight"] / b["weight"].mean().clamp_min(1e-6)
                loss_ce = (ce_per * w).mean()
            else:
                loss_ce = ce_per.mean()
            # Scale MAP penalty by 1 / n_batches (or direct lambda) so smaller datasets shrink harder!
            loss = loss_ce + (reg_lambda / max(1.0, float(n) / 10000.0)) * adapter.reg_loss()
            loss.backward()
            opt.step()
            step += 1
    adapter.eval()
    return adapter


def verify_folded_onnx_parity(
    cond_cpu: ConditionedHangzhouActor,
    spec_id: int,
    era_id: int,
    onnx_path: Path,
    extra_offsets: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    n_samples: int = 16,
) -> float:
    rng = np.random.default_rng(20261217 + spec_id * 31 + era_id)
    t_np = rng.uniform(0.0, 1.0, size=(n_samples, TILE_CHANNELS_V3, 34)).astype(np.float32)
    s_np = rng.integers(0, 35, size=(n_samples, 4, 24), dtype=np.int32)
    g_np = rng.uniform(-1.0, 1.0, size=(n_samples, GLOBAL_DIM_V3)).astype(np.float32)
    m_np = np.zeros((n_samples, NUM_ACTIONS), dtype=np.float32)
    for i in range(n_samples):
        m_np[i, rng.choice(NUM_ACTIONS, size=int(rng.integers(2, 12)), replace=False)] = 1.0
    with torch.no_grad():
        sid = torch.full((n_samples,), spec_id, dtype=torch.long)
        eid = torch.full((n_samples,), era_id, dtype=torch.long)
        cb, rb, tb = cond_cpu.compute_offsets(sid, eid)
        if extra_offsets is not None:
            cb = cb + extra_offsets[0].detach().cpu().float().unsqueeze(0)
            rb = rb + extra_offsets[1].detach().cpu().float().unsqueeze(0)
            tb = tb + extra_offsets[2].detach().cpu().float().unsqueeze(0)
        pt = cond_cpu.actor.policy_logits(
            torch.from_numpy(t_np), torch.from_numpy(s_np), torch.from_numpy(g_np), torch.from_numpy(m_np),
            ctx_bias=cb, resp_bias=rb, tile_bias=tb,
        ).numpy()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    oz = sess.run(["logits"], {"tile": t_np, "seq": s_np, "glob": g_np, "mask": m_np})[0]
    lb = m_np > 0.5
    diff = float(np.max(np.abs(pt[lb] - oz[lb])))
    if diff > 1e-4 or not np.array_equal(pt.argmax(-1), oz.argmax(-1)):
        raise RuntimeError(f"Folded ONNX parity FAILED for {onnx_path.name}: max_diff={diff:.3e}")
    return diff


def main():
    ap = argparse.ArgumentParser(description="Train LiveV6 shared UID/era-conditioned BC suite")
    ap.add_argument("--data-dir", default="./data/live_v6")
    ap.add_argument("--init-ckpt", default="./checkpoints/champion/rl_champion_v51.pt")
    ap.add_argument("--rldata-bin", default=default_bin_path("rldata"))
    add_device_arg(ap)
    ap.add_argument("--out-dir", default="./checkpoints/live_v6")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--cond-lr", type=float, default=1.5e-3)
    ap.add_argument("--ref-kl", type=float, default=0.10)
    ap.add_argument("--aux-weight", type=float, default=0.10)
    ap.add_argument("--spec-reg", type=float, default=0.06, help="Total MAP shrinkage coeff over projected specialist offsets (scaled by batch_size/N)")
    ap.add_argument("--era-reg", type=float, default=0.015)
    ap.add_argument("--seed", type=int, default=202612)
    ap.add_argument("--skip-loro", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = select_device(args.device)
    configure_device(device)
    use_bf16 = supports_bf16(device)
    print(f"[live_v6] device={device} ({get_device_name(device)}) bf16={use_bf16}", flush=True)

    out_dir = Path(args.out_dir)
    onnx_dir = out_dir / "onnx"
    eval_dir = out_dir / "eval_only"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    rldata_bin = str(Path(args.rldata_bin).resolve())
    data_dir = str(Path(args.data_dir).resolve())

    t0 = time.perf_counter()
    print(f"[live_v6] loading Schema v3 shards into RAM from {data_dir}...", flush=True)
    tr = load_partition_to_ram(rldata_bin, data_dir, "train_", args.workers, schema=3, keep_oracle=True)
    va = load_partition_to_ram(rldata_bin, data_dir, "val_", args.workers, schema=3, keep_oracle=False)
    fu = load_partition_to_ram(rldata_bin, data_dir, "future_", args.workers, schema=3, keep_oracle=False)
    ui = load_partition_to_ram(rldata_bin, data_dir, "uid_holdout_", args.workers, schema=3, keep_oracle=False)
    print(
        f"[live_v6] loaded in {time.perf_counter()-t0:.1f}s: "
        f"train={tr['action'].size:,} val={va['action'].size:,} future={fu['action'].size:,} uid_co={ui['action'].size:,}",
        flush=True,
    )

    # Fail-closed guard: ZERO holdout target IDs (20, 21, 22) in shared partitions!
    for nm, ds in (("train", tr), ("val", va), ("future", fu), ("uid_holdout", ui)):
        mx = int(ds["spec_id"].max()) if ds["spec_id"].size > 0 else 0
        if mx >= NUM_SHARED_SPECS:
            raise RuntimeError(f"LEAKAGE DETECTED: {nm} contains spec_id={mx} >= {NUM_SHARED_SPECS}!")

    ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    sd = ckpt.get("actor_ema") or ckpt["actor"]
    base_actor = HangzhouActor(dim=192, num_conv_blocks=6, num_attn_blocks=2, schema_version=3)
    load_actor_compat(base_actor, sd)
    with torch.no_grad():
        base_actor.eff_beta_sh2.zero_()
        base_actor.eff_beta_sh3.zero_()
    base_actor.eff_beta_sh2.requires_grad_(False)
    base_actor.eff_beta_sh3.requires_grad_(False)

    cond = ConditionedHangzhouActor(base_actor).to(device)
    ref_actor = HangzhouActor(dim=192, num_conv_blocks=6, num_attn_blocks=2, schema_version=3).to(device)
    load_actor_compat(ref_actor, sd)
    with torch.no_grad():
        ref_actor.eff_beta_sh2.zero_()
        ref_actor.eff_beta_sh3.zero_()
    ref_actor.eval()
    for p in ref_actor.parameters():
        p.requires_grad_(False)

    # Partition optimizer groups: backbone vs conditioning embeddings/projections (no weight decay on cond; we use effective_offset_reg).
    cond_params, body_params = [], []
    for name, p in cond.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("actor."):
            body_params.append(p)
        else:
            cond_params.append(p)
    opt = torch.optim.AdamW([
        {"params": body_params, "lr": args.lr, "base_lr": args.lr, "weight_decay": 1e-4},
        {"params": cond_params, "lr": args.cond_lr, "base_lr": args.cond_lr, "weight_decay": 0.0},
    ])

    v0, _ = eval_model_on_data(cond, va, device)
    print(f"[live_v6] ep 00 (init) | val_nll={v0['nll']:.4f} top1={100*v0['top1']:.2f}% (d={100*v0['draw_top1']:.1f}% r={100*v0['resp_top1']:.1f}%) params={count_parameters(cond):,}", flush=True)

    n_tr = tr["action"].size
    bs = args.batch_size
    steps_per_ep = (n_tr + bs - 1) // bs
    tot_steps = steps_per_ep * args.epochs
    rng = np.random.default_rng(args.seed)
    perm = np.arange(n_tr)
    best_nll = 1e9
    best_state = None
    best_ep = 0
    gstep = 0

    for ep in range(1, args.epochs + 1):
        te = time.perf_counter()
        cond.train()
        rng.shuffle(perm)
        sum_ce = sum_kl = sum_reg = 0.0
        for s in range(0, n_tr, bs):
            bi = perm[s : s + bs]
            b = slice_batch(tr, bi, device)
            frac = gstep / max(1, tot_steps)
            cm = 0.08 + 0.92 * 0.5 * (1.0 + np.cos(np.pi * frac))
            for pg in opt.param_groups:
                pg["lr"] = pg["base_lr"] * cm

            # Opportunity-based gang boost (train only; unweighted on val/future).
            m = b["mask"] > 0.5
            has_ming = m[:, 40]
            has_an = (m[:, 41:74] & (b["tile"][:, 95, :33] < 0.5)).any(dim=-1)
            has_butp = (m[:, 41:74] & (b["tile"][:, 95, :33] > 0.5) & (b["tile"][:, 73, :33] > 0.5)).any(dim=-1)
            opp_b = torch.ones_like(b["weight"])
            opp_b = torch.where(has_butp, 1.5, opp_b)
            opp_b = torch.where(has_an | has_ming, 2.0, opp_b)
            w = b["weight"] * opp_b
            wn = w / w.mean().clamp_min(1e-6)

            opt.zero_grad(set_to_none=True)
            with autocast_ctx(device, enabled=use_bf16):
                logits, aux = cond(b["tile"], b["seq"], b["glob"], b["mask"], b["spec_id"], b["era_id"])
                with torch.no_grad():
                    ref_l = ref_actor.policy_logits(b["tile"], b["seq"], b["glob"], b["mask"])
            lf = logits.float()
            lp = F.log_softmax(lf, dim=-1)
            pr = lp.exp()
            rlp = F.log_softmax(ref_l.float(), dim=-1)
            loss_ce = (F.nll_loss(lp, b["action"], reduction="none") * wn).mean()
            loss_kl = (pr * (lp - rlp)).sum(dim=-1).clamp_min(0.0).mean()
            loss_aux = compute_aux_belief_loss(aux, b["o_tile"], b["o_glob"])
            # Exact MAP shrinkage over effective projected offsets (scaled to epoch mass).
            loss_reg = cond.effective_offset_reg(args.spec_reg, args.era_reg) * (float(bi.size) / float(n_tr)) * 100.0
            loss = loss_ce + args.ref_kl * loss_kl + args.aux_weight * loss_aux + loss_reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(cond.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                cond.spec_emb.weight[0].zero_()
            sum_ce += float(loss_ce.item()) * bi.size
            sum_kl += float(loss_kl.item()) * bi.size
            sum_reg += float(loss_reg.item()) * bi.size
            gstep += 1

        vm, _ = eval_model_on_data(cond, va, device)
        vm_pool, _ = eval_model_on_data(cond, va, device, force_spec_id=0)
        mark = ""
        if vm["nll"] < best_nll:
            best_nll = vm["nll"]
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in cond.state_dict().items()}
            mark = " *BEST*"
        print(
            f"[live_v6] ep {ep:02d}/{args.epochs} ({time.perf_counter()-te:.1f}s) | "
            f"tr_ce={sum_ce/n_tr:.4f} kl={sum_kl/n_tr:.3f} reg={sum_reg/n_tr:.4f} | "
            f"val_nll={vm['nll']:.4f} (pooled={vm_pool['nll']:.4f}) top1={100*vm['top1']:.2f}% "
            f"(d={100*vm['draw_top1']:.1f}% r={100*vm['resp_top1']:.1f}%){mark}",
            flush=True,
        )

    assert best_state is not None
    cond.load_state_dict(best_state)
    cond.eval()

    # Save strictly clean shared checkpoint (NO holdout target parameters!).
    torch.save({
        "epoch": best_ep,
        "best_val_nll": best_nll,
        "num_specs": NUM_SHARED_SPECS,
        "num_eras": NUM_ERAS,
        "spec_id_to_key": SPEC_ID_TO_KEY,
        "args": vars(args),
        "state_dict": best_state,
    }, out_dir / "live_v6_shared.pt")

    # Fit composite group adapters (control, fan, field) on frozen shared backbone.
    print("[live_v6] fitting group foldable adapters (control/fan/field)...", flush=True)
    group_adapters: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    group_report = {}
    for gname, sids in GROUP_MEMBERS.items():
        tr_idx = np.nonzero(np.isin(tr["spec_id"], sids))[0]
        va_idx = np.nonzero(np.isin(va["spec_id"], sids))[0]
        fu_idx = np.nonzero(np.isin(fu["spec_id"], sids))[0]
        adp = fit_foldable_adapter(cond, tr, device, filter_idx=tr_idx, epochs=6, lr=0.04, reg_lambda=0.08)
        group_adapters[gname] = adp.as_tuple()
        g_va, _ = eval_model_on_data(cond, va, device, force_spec_id=0, extra_offsets=adp.as_tuple(), filter_idx=va_idx)
        g_fu, _ = eval_model_on_data(cond, fu, device, force_spec_id=0, extra_offsets=adp.as_tuple(), filter_idx=fu_idx) if fu_idx.size > 0 else ({}, {})
        group_report[gname] = {"members": sids, "train_n": int(tr_idx.size), "dev": g_va, "future": g_fu}
        print(f"  group={gname:8s} train={tr_idx.size:,} dev_nll={g_va['nll']:.4f} fut_nll={g_fu.get('nll', 0):.4f}", flush=True)

    # Full fidelity report on dev, future, uid_holdout (co-players), plus recent-era (era=4) slice!
    va_all, va_ps = eval_model_on_data(cond, va, device, per_spec=True)
    va_pool, _ = eval_model_on_data(cond, va, device, force_spec_id=0)
    fu_all, fu_ps = eval_model_on_data(cond, fu, device, force_era_id=4, per_spec=True)
    fu_pool, _ = eval_model_on_data(cond, fu, device, force_spec_id=0, force_era_id=4)
    ui_all, _ = eval_model_on_data(cond, ui, device, force_era_id=4)
    ui_pool, _ = eval_model_on_data(cond, ui, device, force_spec_id=0, force_era_id=4)
    # Check YoumiyaHina dev NLL at era=4 vs empirical era (era_id from shard).
    y_idx = np.nonzero(va["spec_id"] == 7)[0]
    y_e4, _ = eval_model_on_data(cond, va, device, force_spec_id=7, force_era_id=4, filter_idx=y_idx) if y_idx.size > 0 else ({}, {})
    y_emp, _ = eval_model_on_data(cond, va, device, force_spec_id=7, filter_idx=y_idx) if y_idx.size > 0 else ({}, {})
    print(f"[live_v6] dev={va_all['nll']:.4f} (pool={va_pool['nll']:.4f}) | future={fu_all['nll']:.4f} (pool={fu_pool['nll']:.4f}) | uid_co={ui_all['nll']:.4f} (pool={ui_pool['nll']:.4f})", flush=True)
    print(f"[live_v6] youmiya dev (n={y_idx.size}): era4_nll={y_e4.get('nll',0):.4f} vs emp_era_nll={y_emp.get('nll',0):.4f}", flush=True)

    # Export all shared specialist + group folded ONNX models and verify batched-vs-ONNX parity!
    cond_cpu = ConditionedHangzhouActor(HangzhouActor(dim=192, num_conv_blocks=6, num_attn_blocks=2, schema_version=3))
    cond_cpu.load_state_dict(best_state)
    cond_cpu.eval()
    max_fold_diff = 0.0
    for key in EXPORT_INDIVIDUAL_KEYS:
        sid = KEY_TO_SPEC_ID[key]
        fa = cond_cpu.export_folded_actor(spec_id=sid, era_id=4)
        op = onnx_dir / f"{key}.onnx"
        export_actor_onnx(fa, op, model_id=f"live_v6_{key}_e4", parity_samples=8)
        d = verify_folded_onnx_parity(cond_cpu, sid, 4, op)
        max_fold_diff = max(max_fold_diff, d)
    for gname, eo in group_adapters.items():
        fa = cond_cpu.export_folded_actor(spec_id=0, era_id=4, extra_offsets=eo)
        op = onnx_dir / f"{gname}.onnx"
        export_actor_onnx(fa, op, model_id=f"live_v6_{gname}_e4", parity_samples=8)
        d = verify_folded_onnx_parity(cond_cpu, 0, 4, op, extra_offsets=eo)
        max_fold_diff = max(max_fold_diff, d)
    print(f"[live_v6] exported {len(EXPORT_INDIVIDUAL_KEYS)+len(group_adapters)} folded ONNX models to {onnx_dir} (max batched-vs-ONNX diff={max_fold_diff:.2e})", flush=True)

    # Strictly isolated eval-only target-label holdout adapters (hello, tang, gada).
    hold_dir = str(Path(data_dir) / "holdout")
    hold_report = {}
    hold_states = {}
    for hk in ("hello", "tang"):
        h_tr = load_partition_to_ram(rldata_bin, hold_dir, f"{hk}_train_", args.workers, schema=3, keep_oracle=False)
        h_va = load_partition_to_ram(rldata_bin, hold_dir, f"{hk}_val_", args.workers, schema=3, keep_oracle=False)
        h_fu = load_partition_to_ram(rldata_bin, hold_dir, f"{hk}_future_", args.workers, schema=3, keep_oracle=False)
        p_va, _ = eval_model_on_data(cond, h_va, device, force_spec_id=0)
        p_fu, _ = eval_model_on_data(cond, h_fu, device, force_spec_id=0, force_era_id=4)
        adp = fit_foldable_adapter(cond, h_tr, device, epochs=8, lr=0.04, reg_lambda=0.08, use_weights=True)
        a_va, _ = eval_model_on_data(cond, h_va, device, force_spec_id=0, extra_offsets=adp.as_tuple())
        a_fu, _ = eval_model_on_data(cond, h_fu, device, force_spec_id=0, force_era_id=4, extra_offsets=adp.as_tuple())
        fa = cond_cpu.export_folded_actor(spec_id=0, era_id=4, extra_offsets=adp.as_tuple())
        op = eval_dir / f"{hk}.onnx"
        export_actor_onnx(fa, op, model_id=f"live_v6_holdout_{hk}_e4", parity_samples=8)
        d = verify_folded_onnx_parity(cond_cpu, 0, 4, op, extra_offsets=adp.as_tuple())
        max_fold_diff = max(max_fold_diff, d)
        hold_states[hk] = {k: v.detach().cpu().clone() for k, v in adp.state_dict().items()}
        hold_report[hk] = {
            "train_n": int(h_tr["action"].size),
            "dev_pooled": p_va, "dev_adapted": a_va,
            "future_pooled": p_fu, "future_adapted": a_fu,
        }
        print(f"  holdout={hk:6s} tr={h_tr['action'].size:,} dev: {p_va['nll']:.4f}->{a_va['nll']:.4f} | fut: {p_fu['nll']:.4f}->{a_fu['nll']:.4f}", flush=True)

    # gada: 8 uid_holdout rooms (in-sample stress-test clone with heavy shrinkage + 8-fold LORO).
    g_all = load_partition_to_ram(rldata_bin, hold_dir, "gada_uid_", args.workers, schema=3, keep_oracle=False)
    g_pool, _ = eval_model_on_data(cond, g_all, device, force_spec_id=0, force_era_id=4)
    g_adp = fit_foldable_adapter(cond, g_all, device, epochs=10, lr=0.03, reg_lambda=0.45, base_era_id=4, use_weights=False)
    g_ins, _ = eval_model_on_data(cond, g_all, device, force_spec_id=0, force_era_id=4, extra_offsets=g_adp.as_tuple())
    fa_g = cond_cpu.export_folded_actor(spec_id=0, era_id=4, extra_offsets=g_adp.as_tuple())
    op_g = eval_dir / "gada.onnx"
    export_actor_onnx(fa_g, op_g, model_id="live_v6_holdout_gada_insample_e4", parity_samples=8)
    d_g = verify_folded_onnx_parity(cond_cpu, 0, 4, op_g, extra_offsets=g_adp.as_tuple())
    max_fold_diff = max(max_fold_diff, d_g)
    hold_states["gada"] = {k: v.detach().cpu().clone() for k, v in g_adp.state_dict().items()}

    loro_nll = None
    if not args.skip_loro:
        g_rooms = []
        for ri in range(8):
            rp = f"gada_r{ri:02d}_"
            if list(Path(hold_dir).glob(f"{rp}*.shard")):
                g_rooms.append(load_partition_to_ram(rldata_bin, hold_dir, rp, max(2, args.workers // 2), schema=3, keep_oracle=False))
        if len(g_rooms) == 8:
            sum_nll = 0.0
            sum_n = 0
            for ri in range(8):
                tr_sub = concat_datasets([g_rooms[j] for j in range(8) if j != ri])
                va_sub = g_rooms[ri]
                fa_sub = fit_foldable_adapter(cond, tr_sub, device, epochs=10, lr=0.03, reg_lambda=0.45, base_era_id=4, use_weights=False, seed=100 + ri)
                ms, _ = eval_model_on_data(cond, va_sub, device, force_spec_id=0, force_era_id=4, extra_offsets=fa_sub.as_tuple())
                sum_nll += ms["nll"] * ms["n"]
                sum_n += ms["n"]
            loro_nll = round(sum_nll / max(1, sum_n), 5)

    hold_report["gada"] = {
        "note": "IN-SAMPLE 8-room stress-test opponent (heavily shrunk reg=0.45); NOT out-of-sample adapted.",
        "n": int(g_all["action"].size),
        "pooled_unadapted": g_pool,
        "insample_adapted": g_ins,
        "loro_8fold_nll": loro_nll,
    }
    print(f"  holdout=gada   n={g_all['action'].size:,} pooled={g_pool['nll']:.4f} loro8={loro_nll} insample={g_ins['nll']:.4f}", flush=True)

    torch.save({
        "note": "STRICTLY EVAL-ONLY holdout adapters (excluded from PPO/PFSP/distillation/selection).",
        "adapters": hold_states,
        "group_adapters": {k: [t.detach().cpu().clone() for t in v] for k, v in group_adapters.items()},
    }, eval_dir / "live_v6_holdouts.pt")

    report = {
        "best_epoch": best_ep,
        "best_val_nll": best_nll,
        "max_batched_vs_onnx_diff": max_fold_diff,
        "dev": {"all": va_all, "pooled": va_pool, "per_spec": va_ps},
        "future": {"all": fu_all, "pooled": fu_pool, "per_spec": fu_ps},
        "uid_holdout_coplayers": {"all": ui_all, "pooled": ui_pool},
        "youmiya_era_check": {"era4": y_e4, "empirical_era": y_emp},
        "groups": group_report,
        "holdouts_eval_only": hold_report,
    }
    with open(out_dir / "fidelity_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"[live_v6] DONE in {time.perf_counter()-t0:.1f}s! Report: {out_dir / 'fidelity_report.json'}", flush=True)


if __name__ == "__main__":
    main()
