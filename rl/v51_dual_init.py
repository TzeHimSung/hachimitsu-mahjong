"""RL v5.1 dual-teacher forward-KL initialization and validation health gate tool.

Trains a student initialized from `r13_swa_wide` using pure soft-logit forward KL
D_KL(q_i || pi_theta) over a 25:75 shuffled mix of strictly quarantined `live_v5`
frames (144,339) and uniformly sampled `v8_distill_15k` frames (433,017), with
zero recorded action labels and zero Schema/ONNX changes.

Also supports `--eval-only <ckpt>` for fast mid-run (iter 100/250/400) and final
candidate health checks against the exact 9-row routing & 8 validation gates.
"""
from __future__ import annotations

import argparse
import copy
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import FEATURE_SCHEMA_VERSION, HangzhouActor, count_parameters, load_actor_compat
from shm_bridge import ShardServerClient
from v5_routing import (
    CLASS_NAMES,
    CLS_DLR,
    CLS_E2,
    CLS_E3,
    CLS_GANG,
    CLS_HP,
    CLS_NTBU,
    classify_v5_dual,
    compute_v5_dual_target_log_probs,
    masked_kl,
    masked_log_softmax,
)


def _load_actor_weights(path: str, prefer_ema: bool = True) -> Tuple[Dict[str, torch.Tensor], dict]:
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"missing required checkpoint: {path}")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["actor_ema"] if (prefer_ema and "actor_ema" in ck and ck["actor_ema"] is not None) else ck["actor"]
    cfg = dict(ck.get("model_cfg", {}))
    return sd, cfg


def _make_actor(cfg: dict, device: torch.device) -> HangzhouActor:
    return HangzhouActor(
        dim=int(cfg.get("dim", 192)),
        num_conv_blocks=int(cfg.get("conv_blocks", 6)),
        num_attn_blocks=int(cfg.get("attn_blocks", 2)),
        schema_version=int(cfg.get("schema_version", FEATURE_SCHEMA_VERSION)),
    ).to(device)


def _load_val_cache(
    rldata_bin: str,
    val_dir: str,
    r13: HangzhouActor,
    v4: HangzhouActor,
    device: torch.device,
    use_bf16: bool,
) -> Dict[str, torch.Tensor]:
    """Loads held-out validation shard once into CPU tensors and caches teacher stats."""
    tag = f"v51_val_{os.getpid()}"
    client = ShardServerClient([
        str(Path(rldata_bin).resolve()),
        "-mode", "serve-shards",
        "-dir", str(Path(val_dir).resolve()),
        "-prefix", "val_",
        "-batch", "512",
        "-workers", "4",
        "-shm-name", tag,
        "-shuffle-seed", "51999",
    ])
    ts, ss, gs, ms = [], [], [], []
    try:
        client.reset()
        while True:
            item = client.next_batch()
            if item is None:
                break
            views, cnt = item
            ts.append(np.array(views["tile"][:cnt], copy=True))
            ss.append(np.array(views["seq"][:cnt], copy=True))
            gs.append(np.array(views["glob"][:cnt], copy=True))
            ms.append(np.array(views["mask"][:cnt], copy=True))
    finally:
        client.close()

    tile = torch.from_numpy(np.concatenate(ts, axis=0))
    seq = torch.from_numpy(np.concatenate(ss, axis=0))
    glob = torch.from_numpy(np.concatenate(gs, axis=0))
    mask = torch.from_numpy(np.concatenate(ms, axis=0))
    n = glob.shape[0]

    cls = torch.empty((n,), dtype=torch.long)
    tgt_lp = torch.empty((n, mask.shape[1]), dtype=torch.float32)
    v4_lp = torch.empty((n, mask.shape[1]), dtype=torch.float32)
    r13_pred = torch.empty((n,), dtype=torch.long)
    r13_pred_z = torch.empty((n,), dtype=torch.long)
    v4_pred = torch.empty((n,), dtype=torch.long)

    with torch.no_grad():
        for start in range(0, n, 1024):
            end = min(n, start + 1024)
            ct = tile[start:end].to(device, non_blocking=True)
            cs = seq[start:end].to(device, non_blocking=True)
            cg = glob[start:end].to(device, non_blocking=True)
            cm = mask[start:end].to(device, non_blocking=True)
            cc = classify_v5_dual(ct, cg, cm)
            tlp, _ = compute_v5_dual_target_log_probs(r13, v4, ct, cs, cg, cm, cls=cc, use_bf16=use_bf16, chunk_size=1024)

            ct0 = ct.clone(); ct0[:, 80:, :] = 0.0
            cg0 = cg.clone(); cg0[:, 96:] = 0.0
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")):
                z4 = v4.policy_logits(ct, cs, cg, cm)
                z13 = r13.policy_logits(ct, cs, cg, cm)
                z13z = r13.policy_logits(ct0, cs, cg0, cm)
            lp4 = masked_log_softmax(z4, cm)
            cls[start:end] = cc.cpu()
            tgt_lp[start:end] = tlp.cpu()
            v4_lp[start:end] = lp4.cpu()
            v4_pred[start:end] = lp4.argmax(dim=-1).cpu()
            r13_pred[start:end] = masked_log_softmax(z13, cm).argmax(dim=-1).cpu()
            r13_pred_z[start:end] = masked_log_softmax(z13z, cm).argmax(dim=-1).cpu()

    return {
        "tile": tile,
        "seq": seq,
        "glob": glob,
        "mask": mask,
        "cls": cls,
        "tgt_lp": tgt_lp,
        "v4_lp": v4_lp,
        "v4_pred": v4_pred,
        "r13_pred": r13_pred,
        "r13_pred_z": r13_pred_z,
    }


def _sample_weights(cls: torch.Tensor) -> torch.Tensor:
    w = torch.ones_like(cls, dtype=torch.float32)
    w = torch.where(cls == CLS_E3, torch.full_like(w, 2.0), w)
    w = torch.where((cls == CLS_HP) | (cls == CLS_NTBU) | (cls == CLS_GANG), torch.full_like(w, 4.0), w)
    return w


@torch.no_grad()
def evaluate_val_gates(
    student: HangzhouActor,
    cache: Dict[str, torch.Tensor],
    device: torch.device,
    use_bf16: bool,
    label: str,
) -> Dict[str, float]:
    """Evaluates all Codex Section 5A validation health gates and prints a crisp report."""
    was_train = student.training
    student.eval()

    tile = cache["tile"]
    seq = cache["seq"]
    glob = cache["glob"]
    mask = cache["mask"]
    cls = cache["cls"]
    tgt_lp = cache["tgt_lp"]
    v4_lp = cache["v4_lp"]
    v4_pred = cache["v4_pred"]
    r13_pred = cache["r13_pred"]
    r13_pred_z = cache["r13_pred_z"]
    n = glob.shape[0]

    s_lp = torch.empty((n, mask.shape[1]), dtype=torch.float32)
    s_pred = torch.empty((n,), dtype=torch.long)
    s_pred_z = torch.empty((n,), dtype=torch.long)
    for start in range(0, n, 1024):
        end = min(n, start + 1024)
        ct = tile[start:end].to(device, non_blocking=True)
        cs = seq[start:end].to(device, non_blocking=True)
        cg = glob[start:end].to(device, non_blocking=True)
        cm = mask[start:end].to(device, non_blocking=True)
        ct0 = ct.clone(); ct0[:, 80:, :] = 0.0
        cg0 = cg.clone(); cg0[:, 96:] = 0.0
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")):
            zs = student.policy_logits(ct, cs, cg, cm)
            zsz = student.policy_logits(ct0, cs, cg0, cm)
        lps = masked_log_softmax(zs, cm)
        s_lp[start:end] = lps.cpu()
        s_pred[start:end] = lps.argmax(dim=-1).cpu()
        s_pred_z[start:end] = masked_log_softmax(zsz, cm).argmax(dim=-1).cpu()

    if was_train:
        student.train()

    nf = mask.sum(dim=-1) > 1.5
    kl_fwd = masked_kl(tgt_lp, s_lp, mask)   # D_KL(q || pi)
    kl_rev_v4 = masked_kl(s_lp, v4_lp, mask) # D_KL(pi || v4)
    kl_fwd_v4 = masked_kl(v4_lp, s_lp, mask) # D_KL(v4 || pi)

    w = _sample_weights(cls) * nf.float()
    val_loss = float((kl_fwd * w).sum().item() / max(w.sum().item(), 1e-6))

    def _mean(t: torch.Tensor, mk: torch.Tensor) -> float:
        return float(t[mk].mean().item()) if mk.any() else 0.0

    def _opt_uk(pred: torch.Tensor) -> torch.Tensor:
        pd = pred.clamp(0, 33)
        return (
            (pred < 34)
            & (tile[:, 81, :].gather(1, pd.unsqueeze(1)).squeeze(1) > 0.5)
            & (tile[:, 85, :].gather(1, pd.unsqueeze(1)).squeeze(1) > 0.5)
        )

    is_d = glob[:, 0] > 0.5
    is_peng = glob[:, 1] > 0.5
    is_dlr = glob[:, 3] > 0.5
    is_j2 = glob[:, 22] >= 0.375
    canhu = is_d & (mask[:, 34] > 0.5)
    disc_only = is_d & (~canhu) & (mask[:, 41:].sum(dim=-1) < 0.5) & (mask[:, :34].sum(dim=-1) > 1.5)
    g98 = glob[:, 98]

    e3_mk = (cls == CLS_E3) & nf
    e2_mk = (cls == CLS_E2) & nf
    sh3_non_all = disc_only & (g98 >= 0.39) & (~is_dlr)
    sh3_dlr = disc_only & (g98 >= 0.39) & is_dlr
    sh2_dlr = disc_only & (g98 >= 0.27) & (g98 < 0.39) & is_dlr
    sh1_dlr = disc_only & (g98 >= 0.10) & (g98 < 0.27) & is_dlr
    j2_dlr = disc_only & is_j2 & is_dlr
    ch_dlr = canhu & is_dlr
    ch_non = canhu & (~is_dlr)

    s_opt = _opt_uk(s_pred)
    r13_opt = _opt_uk(r13_pred)
    e3_opt_s = 100.0 * _mean(s_opt.float(), e3_mk)
    e3_opt_r13 = 100.0 * _mean(r13_opt.float(), e3_mk)
    e3_flip_s = 100.0 * _mean((s_pred != s_pred_z).float(), e3_mk)
    e3_flip_r13 = 100.0 * _mean((r13_pred != r13_pred_z).float(), e3_mk)
    sh3_non_opt_s = 100.0 * _mean(s_opt.float(), sh3_non_all)
    sh3_non_opt_r13 = 100.0 * _mean(r13_opt.float(), sh3_non_all)
    sh3_dlr_opt_s = 100.0 * _mean(s_opt.float(), sh3_dlr)

    kl_sh3_dlr = _mean(kl_rev_v4, sh3_dlr)
    kl_sh2_dlr = _mean(kl_rev_v4, sh2_dlr)
    kl_sh1_dlr = _mean(kl_rev_v4, sh1_dlr)
    kl_j2_dlr = _mean(kl_rev_v4, j2_dlr)
    kl_ch_dlr = _mean(kl_rev_v4, ch_dlr)

    def _canhu_counts(mk: torch.Tensor) -> Tuple[int, int, int, int, int]:
        n_tot = int(mk.sum().item())
        p4 = v4_pred[mk]
        ps = s_pred[mk]
        hu_to_disc = int(((p4 == 34) & (ps != 34)).sum().item())
        disc_to_hu = int(((p4 != 34) & (ps == 34)).sum().item())
        disc_to_disc = int(((p4 != 34) & (ps != 34) & (p4 != ps)).sum().item())
        return n_tot, hu_to_disc + disc_to_hu, hu_to_disc, disc_to_hu, disc_to_disc

    ch_d_n, ch_d_hdiff, ch_d_hd, ch_d_dh, ch_d_dd = _canhu_counts(ch_dlr)
    ch_n_n, ch_n_hdiff, ch_n_hd, ch_n_dh, ch_n_dd = _canhu_counts(ch_non)

    has_ming = is_peng & (mask[:, 40] > 0.5)
    has_bunt = is_d & ((mask[:, 41:74] > 0.5) & (tile[:, 95, :33] > 0.5) & (tile[:, 73, :33] <= 0.5)).any(dim=-1)
    has_butp = is_d & ((mask[:, 41:74] > 0.5) & (tile[:, 95, :33] > 0.5) & (tile[:, 73, :33] > 0.5)).any(dim=-1)

    def _count_bu(pred: torch.Tensor, mk: torch.Tensor) -> int:
        is_bu = (pred >= 41) & (tile[:, 95, :33].gather(1, (pred - 41).clamp(0, 32).unsqueeze(1)).squeeze(1) > 0.5)
        return int((mk & is_bu).sum().item())

    bunt_s, bunt_4 = _count_bu(s_pred, has_bunt), _count_bu(v4_pred, has_bunt)
    butp_s, butp_4 = _count_bu(s_pred, has_butp), _count_bu(v4_pred, has_butp)
    bunt_n = int(has_bunt.sum().item())
    butp_n = int(has_butp.sum().item())
    ming_n = int(has_ming.sum().item())
    ming_s = int((has_ming & (s_pred == 40)).sum().item())
    ming_pct = 100.0 * ming_s / max(1, ming_n)

    gates = {
        "e3_opt": e3_opt_s >= (e3_opt_r13 - 2.0),
        "e3_flip": e3_flip_s >= (0.75 * e3_flip_r13),
        "kl_sh3_dlr": kl_sh3_dlr <= 0.15,
        "kl_sh2_dlr": kl_sh2_dlr <= 0.12,
        "kl_sh1_dlr": kl_sh1_dlr <= 0.10,
        "kl_j2_dlr": kl_j2_dlr <= 0.12,
        "kl_ch_dlr": kl_ch_dlr <= 0.060,
        "ch_dlr_hu": ch_d_hdiff <= 3,
        "ch_non_hu": ch_n_hdiff <= 6,
        "butp_cnt": abs(butp_s - butp_4) <= 4,
        "bunt_cnt": abs(bunt_s - bunt_4) <= 4,
        "ming_rate": 17.0 <= ming_pct <= 26.0,
    }
    all_pass = all(gates.values())
    failed = [k for k, ok in gates.items() if not ok]

    shares = " ".join(f"{CLASS_NAMES[c]}={100.0 * float(((cls == c) & nf).sum()) / max(1, int(nf.sum())):.1f}%" for c in range(1, 10))
    print(f"\n=== [{label}] val_wKL(q||pi)={val_loss:.5f} | nf={int(nf.sum())}/{n} | GATES={'PASS' if all_pass else 'FAIL ' + str(failed)} ===", flush=True)
    print(f"  shares(nf): {shares}", flush=True)
    print(
        f"  E3_Non(N={int(e3_mk.sum())}): OptUk={e3_opt_s:.2f}% (R13={e3_opt_r13:.2f}%, thr>={e3_opt_r13-2.0:.2f}%) | "
        f"v3Flip={e3_flip_s:.2f}% (R13={e3_flip_r13:.2f}%, thr>={0.75*e3_flip_r13:.2f}%) | "
        f"E3_KL_fwd={_mean(kl_fwd, e3_mk):.4f} E2_KL_fwd={_mean(kl_fwd, e2_mk):.4f} (N={int(e2_mk.sum())})",
        flush=True,
    )
    print(
        f"  AllSh3: Non={sh3_non_opt_s:.2f}% (R13={sh3_non_opt_r13:.2f}%) Dlr={sh3_dlr_opt_s:.2f}%",
        flush=True,
    )
    print(
        f"  Dlr KL(pi||v4): Sh3={kl_sh3_dlr:.4f} (<=0.15) Sh2={kl_sh2_dlr:.4f} (<=0.12) Sh1={kl_sh1_dlr:.4f} (<=0.10) "
        f"J2={kl_j2_dlr:.4f} (<=0.12) CanHu={kl_ch_dlr:.4f} (<=0.060) | "
        f"KL(v4||pi) Sh3={_mean(kl_fwd_v4, sh3_dlr):.4f} CanHu={_mean(kl_fwd_v4, ch_dlr):.4f}",
        flush=True,
    )
    print(
        f"  CanHu diffs vs v4: Dlr={ch_d_hdiff}/{ch_d_n} (<=3; HU->D={ch_d_hd} D->HU={ch_d_dh} D->D={ch_d_dd}) | "
        f"Non={ch_n_hdiff}/{ch_n_n} (<=6; HU->D={ch_n_hd} D->HU={ch_n_dh} D->D={ch_n_dd})",
        flush=True,
    )
    print(
        f"  Gangs: BuTP={butp_s}/{butp_n} (v4={butp_4}, diff={butp_s-butp_4:+d}, |d|<=4) | "
        f"BuNT={bunt_s}/{bunt_n} (v4={bunt_4}, diff={bunt_s-bunt_4:+d}, |d|<=4) | "
        f"Ming={ming_s}/{ming_n}={ming_pct:.2f}% (17-26%)",
        flush=True,
    )
    # Per-seat (rel = (dealer-seat)&3) & joker monitoring for free E3/E2 evolution (informational only).
    prot_failed = [k for k in failed if k not in ("e3_opt", "e3_flip")]
    rel_dlr = glob[:, 4:8].argmax(dim=-1)
    sh3_all = disc_only & (g98 >= 0.38)
    rem_cnt = tile[:, 6:10, :].sum(dim=1).round().long()
    seat_parts = []
    for r, tag in enumerate(("Dlr", "R=Dlr", "Acr", "L=Dlr")):
        mk = sh3_all & (rel_dlr == r)
        opt_r = 100.0 * _mean(s_opt.float(), mk)
        fl_r = 100.0 * _mean((s_pred != s_pred_z).float(), mk)
        hon_mk = mk & (s_pred >= 27) & (s_pred < 33)
        live_hon = 100.0 * _mean((rem_cnt.gather(1, s_pred.clamp(0, 33).unsqueeze(1)).squeeze(1) >= 3).float(), hon_mk)
        seat_parts.append(f"{tag}:{opt_r:.1f}%(fl={fl_r:.0f}%,lh={live_hon:.0f}%)")
    j0_mk = sh3_all & (rel_dlr != 0) & ((glob[:, 22] * 4.0).round().long() == 0)
    j1_mk = sh3_all & (rel_dlr != 0) & ((glob[:, 22] * 4.0).round().long() == 1)
    print(
        f"  SeatMonitor(Sh3+): {' | '.join(seat_parts)} | Non J0={100.0*_mean(s_opt.float(), j0_mk):.1f}% J1={100.0*_mean(s_opt.float(), j1_mk):.1f}% | "
        f"PROTECTED={'PASS' if not prot_failed else 'FAIL ' + str(prot_failed)}",
        flush=True,
    )
    return {
        "val_loss": val_loss,
        "all_pass": float(all_pass),
        "failed": failed,  # type: ignore[dict-item]
        "e3_opt_s": e3_opt_s,
        "e3_opt_r13": e3_opt_r13,
        "e3_flip_s": e3_flip_s,
        "e3_flip_r13": e3_flip_r13,
        "kl_sh3_dlr": kl_sh3_dlr,
        "kl_sh2_dlr": kl_sh2_dlr,
        "kl_sh1_dlr": kl_sh1_dlr,
        "kl_j2_dlr": kl_j2_dlr,
        "kl_ch_dlr": kl_ch_dlr,
        "ch_d_hdiff": float(ch_d_hdiff),
        "ch_n_hdiff": float(ch_n_hdiff),
        "butp_s": float(butp_s),
        "butp_4": float(butp_4),
        "bunt_s": float(bunt_s),
        "bunt_4": float(bunt_4),
        "ming_pct": ming_pct,
    }


def _save_init_ckpt(
    out_path: str,
    actor_sd: Dict[str, torch.Tensor],
    critic_sd: Dict[str, torch.Tensor] | None,
    cfg: dict,
    meta: dict,
) -> None:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    sd_cpu = {k: v.detach().cpu().clone() for k, v in actor_sd.items()}
    payload = {
        "model_cfg": cfg,
        "actor": sd_cpu,
        "actor_ema": {k: v.clone() for k, v in sd_cpu.items()},
        "v51_init_meta": meta,
    }
    if critic_sd is not None:
        payload["critic"] = {k: v.detach().cpu().clone() for k, v in critic_sd.items()}
    torch.save(payload, p)


def main() -> int:
    ap = argparse.ArgumentParser(description="RL v5.1 dual-teacher KL initialization & health gate")
    ap.add_argument("--student", type=str, required=True, help="Initial student & efficiency teacher (r13_swa_wide.pt)")
    ap.add_argument("--v4", type=str, required=True, help="Incumbent RL v4 teacher checkpoint")
    ap.add_argument("--eff-teacher", type=str, default="", help="Optional separate efficiency teacher (defaults to --student)")
    ap.add_argument("--critic-ckpt", type=str, default="", help="Optional checkpoint whose critic is transplanted (e.g. Run 13 ppo_last.pt)")
    ap.add_argument("--live-dir", type=str, default="data/live_v5")
    ap.add_argument("--v8-dir", type=str, default="data/v8_distill_15k")
    ap.add_argument("--rldata-bin", type=str, default="./bin/rldata.exe")
    ap.add_argument("--v8-frames", type=int, default=433017)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--live-batch", type=int, default=256)
    ap.add_argument("--base-lr", type=float, default=4e-5)
    ap.add_argument("--base-lr-end", type=float, default=5e-6)
    ap.add_argument("--adapter-lr", type=float, default=2e-5)
    ap.add_argument("--shortcut-lr", type=float, default=3e-5)
    ap.add_argument("--seed", type=int, default=20265400)
    ap.add_argument("--out", type=str, default="checkpoints/v51_dual_init.pt")
    ap.add_argument("--eval-only", nargs="*", default=None, help="One or more checkpoints to audit without training")
    ap.add_argument("--use-ema", action="store_true", help="Prefer actor_ema when loading --eval-only checkpoints")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    if use_bf16:
        torch.set_float32_matmul_precision("high")

    eff_path = args.eff_teacher if args.eff_teacher else args.student
    r13_sd, cfg = _load_actor_weights(eff_path, prefer_ema=True)
    v4_sd, _ = _load_actor_weights(args.v4, prefer_ema=True)
    cfg.setdefault("dim", 192)
    cfg.setdefault("conv_blocks", 6)
    cfg.setdefault("attn_blocks", 2)
    cfg.setdefault("critic_dim", 160)
    cfg["schema_version"] = FEATURE_SCHEMA_VERSION

    r13 = _make_actor(cfg, device).eval()
    v4 = _make_actor(cfg, device).eval()
    load_actor_compat(r13, r13_sd)
    load_actor_compat(v4, v4_sd)
    for net in (r13, v4):
        for p in net.parameters():
            p.requires_grad_(False)

    print(f"[v51-init] device={device} bf16={use_bf16} eff_teacher={eff_path} v4={args.v4}", flush=True)
    t_val = time.perf_counter()
    cache = _load_val_cache(args.rldata_bin, args.live_dir, r13, v4, device, use_bf16)
    print(f"[v51-init] cached {cache['glob'].shape[0]:,} val frames in {time.perf_counter() - t_val:.1f}s", flush=True)

    if args.eval_only is not None and len(args.eval_only) > 0:
        all_ok = True
        for ck_path in args.eval_only:
            sd, _ = _load_actor_weights(ck_path, prefer_ema=args.use_ema)
            net = _make_actor(cfg, device).eval()
            load_actor_compat(net, sd)
            res = evaluate_val_gates(net, cache, device, use_bf16, label=Path(ck_path).name)
            all_ok = all_ok and bool(res["all_pass"])
        return 0 if all_ok else 2

    critic_sd = None
    if args.critic_ckpt:
        if not os.path.isfile(args.critic_ckpt):
            raise FileNotFoundError(f"missing critic checkpoint: {args.critic_ckpt}")
        cck = torch.load(args.critic_ckpt, map_location="cpu", weights_only=False)
        if "critic" not in cck:
            raise KeyError(f"checkpoint {args.critic_ckpt} has no 'critic' state_dict")
        critic_sd = cck["critic"]
        if "model_cfg" in cck and "critic_dim" in cck["model_cfg"]:
            cfg["critic_dim"] = int(cck["model_cfg"]["critic_dim"])
        print(f"[v51-init] will transplant critic from {args.critic_ckpt} (dim={cfg['critic_dim']})", flush=True)

    stu_sd, _ = _load_actor_weights(args.student, prefer_ema=True)
    student = _make_actor(cfg, device)
    load_actor_compat(student, stu_sd)
    with torch.no_grad():
        student.eff_beta_sh2.zero_()
        student.eff_beta_sh3.zero_()
    student.eff_beta_sh2.requires_grad_(False)
    student.eff_beta_sh3.requires_grad_(False)

    pgroups = student.param_groups_v5(args.base_lr, args.adapter_lr, args.shortcut_lr, weight_decay=0.0)
    opt = torch.optim.AdamW(pgroups, eps=1e-5)
    print(
        f"[v51-init] student={args.student} params={count_parameters(student):,} "
        f"lr=(base={args.base_lr:.1e}->{args.base_lr_end:.1e}, adp={args.adapter_lr:.1e}, sh={args.shortcut_lr:.1e}) "
        f"epochs={args.epochs} batch={args.batch_size} (live={args.live_batch}, v8={args.batch_size - args.live_batch})",
        flush=True,
    )

    evaluate_val_gates(student, cache, device, use_bf16, label="step_0000_init")

    live_bs = args.live_batch
    v8_bs = args.batch_size - live_bs
    if v8_bs <= 0:
        raise ValueError("--live-batch must be smaller than --batch-size")

    # Estimate exact steps per epoch (exhausts all live frames; caps V8 at args.v8_frames).
    live_client = ShardServerClient([
        str(Path(args.rldata_bin).resolve()),
        "-mode", "serve-shards",
        "-dir", str(Path(args.live_dir).resolve()),
        "-prefix", "train_",
        "-batch", str(live_bs),
        "-workers", "4",
        "-shm-name", f"v51_live_{os.getpid()}",
        "-shuffle-seed", str(args.seed),
    ])
    v8_client = ShardServerClient([
        str(Path(args.rldata_bin).resolve()),
        "-mode", "serve-shards",
        "-dir", str(Path(args.v8_dir).resolve()),
        "-prefix", "train_",
        "-batch", str(v8_bs),
        "-workers", "8",
        "-shm-name", f"v51_v8_{os.getpid()}",
        "-shuffle-seed", str(args.seed + 1),
    ])

    best_pass_loss = float("inf")
    best_pass_sd = None
    best_pass_meta = None
    best_any_loss = float("inf")
    best_any_sd = None
    best_any_meta = None
    t0 = time.perf_counter()

    try:
        n_live_total = int(live_client.reset())
        n_v8_avail = int(v8_client.reset())
        v8_cap = min(args.v8_frames, n_v8_avail)
        steps_per_ep = max(math.ceil(n_live_total / live_bs), math.ceil(v8_cap / v8_bs))
        total_steps = steps_per_ep * args.epochs
        print(
            f"[v51-init] live_frames={n_live_total:,} v8_avail={n_v8_avail:,} v8_cap={v8_cap:,} "
            f"steps/ep={steps_per_ep} total_steps={total_steps}",
            flush=True,
        )

        lr_end_ratio = args.base_lr_end / max(args.base_lr, 1e-12)
        g_step = 0
        for ep in range(1, args.epochs + 1):
            if ep > 1:
                live_client.reset()
                v8_client.reset()
            live_done = False
            v8_seen = 0
            v8_done = False
            ep_loss_sum = 0.0
            ep_steps = 0
            ep_frames = 0
            ep_nf = 0
            half_step = steps_per_ep // 2
            did_half = False

            while not (live_done and v8_done):
                parts_t, parts_s, parts_g, parts_m = [], [], [], []
                if not live_done:
                    it_l = live_client.next_batch()
                    if it_l is None:
                        live_done = True
                    else:
                        vl, cl = it_l
                        parts_t.append(np.array(vl["tile"][:cl], copy=True))
                        parts_s.append(np.array(vl["seq"][:cl], copy=True))
                        parts_g.append(np.array(vl["glob"][:cl], copy=True))
                        parts_m.append(np.array(vl["mask"][:cl], copy=True))
                if not v8_done:
                    rem_v8 = v8_cap - v8_seen
                    if rem_v8 <= 0:
                        v8_done = True
                    else:
                        it_v = v8_client.next_batch()
                        if it_v is None:
                            v8_done = True
                        else:
                            vv, cv = it_v
                            take = min(cv, rem_v8)
                            parts_t.append(np.array(vv["tile"][:take], copy=True))
                            parts_s.append(np.array(vv["seq"][:take], copy=True))
                            parts_g.append(np.array(vv["glob"][:take], copy=True))
                            parts_m.append(np.array(vv["mask"][:take], copy=True))
                            v8_seen += take
                            if v8_seen >= v8_cap:
                                v8_done = True
                if not parts_t:
                    break

                bt = torch.from_numpy(np.concatenate(parts_t, axis=0)).to(device, non_blocking=True)
                bs_ = torch.from_numpy(np.concatenate(parts_s, axis=0)).to(device, non_blocking=True)
                bg = torch.from_numpy(np.concatenate(parts_g, axis=0)).to(device, non_blocking=True)
                bm = torch.from_numpy(np.concatenate(parts_m, axis=0)).to(device, non_blocking=True)

                g_step += 1
                frac = min(1.0, float(g_step - 1) / max(1.0, float(total_steps - 1)))
                cos_w = 0.5 * (1.0 + math.cos(math.pi * frac))
                lr_mult = lr_end_ratio + (1.0 - lr_end_ratio) * cos_w
                for pg in opt.param_groups:
                    pg["lr"] = pg["base_lr"] * lr_mult

                with torch.no_grad():
                    bcls = classify_v5_dual(bt, bg, bm)
                    tgt_lp, _ = compute_v5_dual_target_log_probs(r13, v4, bt, bs_, bg, bm, cls=bcls, use_bf16=use_bf16, chunk_size=bt.shape[0])

                student.train()
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    zs = student.policy_logits(bt, bs_, bg, bm)
                pi_lp = masked_log_softmax(zs, bm)
                kl_f = masked_kl(tgt_lp, pi_lp, bm)  # Forward KL D_KL(q || pi)
                nf = (bm.sum(dim=-1) > 1.5).float()
                w = _sample_weights(bcls) * nf
                w_sum = w.sum()
                if w_sum.item() < 1e-6:
                    continue
                loss = (kl_f * w).sum() / w_sum
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                opt.step()

                ep_loss_sum += float(loss.item())
                ep_steps += 1
                ep_frames += int(bt.shape[0])
                ep_nf += int(nf.sum().item())

                if ep_steps % 100 == 0 or ep_steps == 1:
                    dt = time.perf_counter() - t0
                    print(
                        f"  [ep {ep}/{args.epochs} step {ep_steps:04d}/{steps_per_ep}] "
                        f"loss={loss.item():.5f} avg={ep_loss_sum/ep_steps:.5f} "
                        f"lr={opt.param_groups[0]['lr']:.2e} frames={ep_frames:,} (nf={ep_nf:,}) dt={dt:.1f}s",
                        flush=True,
                    )

                if (not did_half) and ep_steps >= half_step:
                    did_half = True
                    res = evaluate_val_gates(student, cache, device, use_bf16, label=f"ep{ep}_half_step{ep_steps}")
                    meta = {"tag": f"ep{ep}_half", "step": g_step, "metrics": res, "args": vars(args)}
                    if res["val_loss"] < best_any_loss:
                        best_any_loss = res["val_loss"]
                        best_any_sd = copy.deepcopy({k: v.detach().cpu() for k, v in student.state_dict().items()})
                        best_any_meta = meta
                    if res["all_pass"] and res["val_loss"] < best_pass_loss:
                        best_pass_loss = res["val_loss"]
                        best_pass_sd = copy.deepcopy({k: v.detach().cpu() for k, v in student.state_dict().items()})
                        best_pass_meta = meta

            res = evaluate_val_gates(student, cache, device, use_bf16, label=f"ep{ep}_end_step{ep_steps}")
            meta = {"tag": f"ep{ep}_end", "step": g_step, "metrics": res, "args": vars(args)}
            if res["val_loss"] < best_any_loss:
                best_any_loss = res["val_loss"]
                best_any_sd = copy.deepcopy({k: v.detach().cpu() for k, v in student.state_dict().items()})
                best_any_meta = meta
            if res["all_pass"] and res["val_loss"] < best_pass_loss:
                best_pass_loss = res["val_loss"]
                best_pass_sd = copy.deepcopy({k: v.detach().cpu() for k, v in student.state_dict().items()})
                best_pass_meta = meta
    finally:
        live_client.close()
        v8_client.close()

    elapsed = time.perf_counter() - t0
    if best_pass_sd is not None and best_pass_meta is not None:
        _save_init_ckpt(args.out, best_pass_sd, critic_sd, cfg, best_pass_meta)
        print(
            f"\n[v51-init] SUCCESS in {elapsed:.1f}s -> saved passing {best_pass_meta['tag']} "
            f"(val_wKL={best_pass_loss:.5f}) to {args.out}",
            flush=True,
        )
        return 0

    assert best_any_sd is not None and best_any_meta is not None
    fail_out = str(Path(args.out).with_suffix(".unpassed.pt"))
    _save_init_ckpt(fail_out, best_any_sd, critic_sd, cfg, best_any_meta)
    print(
        f"\n[v51-init] GATE FAIL in {elapsed:.1f}s -> no checkpoint passed all gates! "
        f"Saved lowest-KL {best_any_meta['tag']} (val_wKL={best_any_loss:.5f}, "
        f"failed={best_any_meta['metrics']['failed']}) to {fail_out}",
        flush=True,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
