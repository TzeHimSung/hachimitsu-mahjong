"""High-throughput GPU 10-table duplicate-room evaluator & 2x2 factorial policy
transplantation runner (Codex Milestone C7 Stage 1 Experiment B + Stage 2 GPU ladder).

Supports:
  - Single-policy evaluation (e.g. v5.1, v4, candidate P)
  - Pre-inference routed 2x2 factorial transplantation:
      E = ordinary Sh2/Sh3+ discards (is_draw & !has_hu & !has_self_gang & g98 >= 0.27)
      L = all other decisions (CanHu, BuGang, AnGang, Sh0, Sh1, Calls)
      Routes STRICTLY BEFORE inference so each state runs only ONE actor pass!
  - Exact room-block paired statistics (dScore, dRPW, dR4th, interaction I) with
    both individual 95% t-bounds and simultaneous Bonferroni / Studentized max-t bounds!
"""
from __future__ import annotations

import argparse
import gc
import json
import mmap
import os
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from device_utils import (
    add_device_arg,
    configure_device,
    default_bin_path,
    empty_device_cache,
    get_device_name,
    select_device,
    supports_bf16,
    supports_cuda_graph,
)
from live_v6_model import ConditionedHangzhouActor, FastBatchedLiveV6
from model import (
    GLOBAL_DIM,
    GLOBAL_DIM_V3,
    HangzhouActor,
    NUM_ACTIONS,
    NUM_TILES,
    SEQ_LEN,
    SEQ_SEATS,
    TILE_CHANNELS,
    TILE_CHANNELS_V3,
    load_actor_compat,
)
from shm_bridge import open_shm_mmap
from v6_rollout import CUDAGraphPolicyRunner


def load_actor_any(ckpt_path: str, schema_ver: int, device: torch.device, use_ema: bool = False) -> HangzhouActor:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["actor_ema"] if (use_ema and "actor_ema" in ck) else ck["actor"]
    mcfg = ck.get("model_cfg", {})
    net = HangzhouActor(
        dim=int(mcfg.get("dim", 192)),
        num_conv_blocks=int(mcfg.get("conv_blocks", 6)),
        num_attn_blocks=int(mcfg.get("attn_blocks", 2)),
        schema_version=schema_ver,
    ).to(device).eval()
    load_actor_compat(net, sd)
    net.fold_adapters_()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def run_arm(
    bin_path: str,
    early_net: HangzhouActor,
    late_net: Optional[HangzhouActor],
    lv6: FastBatchedLiveV6,
    room_blocks: int,
    seed: int,
    schema_ver: int,
    lineup: str,
    out_bin: Path,
    envs: int,
    workers: int,
    use_bf16: bool,
    tag: str,
    device: torch.device,
) -> Dict[str, float]:
    use_cg = supports_cuda_graph(device)
    pool = torch.cuda.graph_pool_handle() if use_cg else None
    bks = (16, 32, 64, 128, 256, 384, 512, 768, 1024, 1280, 1536, 1792, 2048)

    r_early = CUDAGraphPolicyRunner("early", early_net, early_net.tile_channels, early_net.global_dim, device, pool=pool, buckets=bks, use_bf16=use_bf16, enabled=use_cg)
    r_late = None if (late_net is None or late_net is early_net) else CUDAGraphPolicyRunner("late", late_net, late_net.tile_channels, late_net.global_dim, device, pool=pool, buckets=bks, use_bf16=use_bf16, enabled=use_cg)
    r_lv6 = CUDAGraphPolicyRunner("lv6", lv6, TILE_CHANNELS_V3, GLOBAL_DIM_V3, device, pool=pool, buckets=bks, use_bf16=use_bf16, has_spec=True, enabled=use_cg)

    cmd = [
        str(Path(bin_path).resolve()),
        "-envs", str(envs),
        "-workers", str(workers),
        "-room-blocks", str(room_blocks),
        "-seed", str(seed),
        "-schema", str(schema_ver),
        "-lineup", lineup,
        "-out", str(out_bin),
    ]
    print(f"[gpueval:{tag}] launching {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=sys.stderr, text=True, bufsize=1)
    assert proc.stdout is not None
    info = json.loads(proc.stdout.readline())
    N = int(info["envs"])
    tc = int(info["tc"])
    gd = int(info["gd"])
    o = info["offsets"]
    mm, shm_fd = open_shm_mmap(str(info["shm"]), int(info["bytes"]), write=True)
    sock = socket.create_connection(("127.0.0.1", int(info["port"])), timeout=600.0)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    rfile = sock.makefile("r", encoding="utf-8", newline="\n")

    actions_np = np.frombuffer(mm, dtype=np.int32, count=N, offset=o["actions"])
    tile_np = np.frombuffer(mm, dtype=np.float32, count=N * tc * NUM_TILES, offset=o["tile"]).reshape(N, tc, NUM_TILES)
    seq_np = np.frombuffer(mm, dtype=np.int32, count=N * SEQ_SEATS * SEQ_LEN, offset=o["seq"]).reshape(N, SEQ_SEATS, SEQ_LEN)
    glob_np = np.frombuffer(mm, dtype=np.float32, count=N * gd, offset=o["glob"]).reshape(N, gd)
    mask_np = np.frombuffer(mm, dtype=np.uint8, count=N * NUM_ACTIONS, offset=o["mask"]).reshape(N, NUM_ACTIONS)
    slot_np = np.frombuffer(mm, dtype=np.int32, count=N, offset=o["policy_slot"])
    active_np = np.frombuffer(mm, dtype=np.uint8, count=N, offset=o["active"])

    g_tile = torch.empty((N, tc, NUM_TILES), dtype=torch.float32, device=device)
    g_seq = torch.empty((N, SEQ_SEATS, SEQ_LEN), dtype=torch.int32, device=device)
    g_glob = torch.empty((N, gd), dtype=torch.float32, device=device)
    g_mask = torch.empty((N, NUM_ACTIONS), dtype=torch.uint8, device=device)
    g_act = torch.zeros((N,), dtype=torch.int32, device=device)

    n_e_steps = 0
    n_l_steps = 0
    n_cand_steps = 0
    t0 = time.perf_counter()
    t_log = t0
    try:
        with torch.no_grad():
            sock.sendall(b"START\n")
            resp = rfile.readline().strip()
            assert resp.startswith("OK"), resp
            while True:
                am = active_np > 0
                if not am.any():
                    break
                sl = slot_np
                idx0 = np.nonzero(am & (sl == 0))[0]
                idxl = np.nonzero(am & (sl > 0))[0]
                g_tile.copy_(torch.from_numpy(tile_np), non_blocking=True)
                g_seq.copy_(torch.from_numpy(seq_np), non_blocking=True)
                g_glob.copy_(torch.from_numpy(glob_np), non_blocking=True)
                g_mask.copy_(torch.from_numpy(mask_np), non_blocking=True)

                if idx0.size > 0:
                    ig0 = torch.from_numpy(idx0).to(device, torch.long, non_blocking=True)
                    k0 = int(ig0.numel())
                    n_cand_steps += k0
                    if r_late is None:
                        z0 = r_early.run(g_tile, g_seq, g_glob, g_mask, ig0)
                        g_act.index_copy_(0, ig0, z0.argmax(dim=-1).int())
                    else:
                        # Strictly route BEFORE inference so each state runs only ONE actor forward pass!
                        m0 = g_mask.index_select(0, ig0)
                        g0 = g_glob.index_select(0, ig0)
                        is_e = (
                            (g0[:, 0] > 0.5)
                            & (m0[:, 34] == 0)
                            & (m0[:, 41:74].sum(dim=-1) == 0)
                            & (g0[:, 98] >= 0.27)
                        )
                        ie = ig0[is_e]
                        il = ig0[~is_e]
                        n_e_steps += int(ie.numel())
                        n_l_steps += int(il.numel())
                        if ie.numel() > 0:
                            ze = r_early.run(g_tile, g_seq, g_glob, g_mask, ie)
                            g_act.index_copy_(0, ie, ze.argmax(dim=-1).int())
                        if il.numel() > 0:
                            zl = r_late.run(g_tile, g_seq, g_glob, g_mask, il)
                            g_act.index_copy_(0, il, zl.argmax(dim=-1).int())

                if idxl.size > 0:
                    igl = torch.from_numpy(idxl).to(device, torch.long, non_blocking=True)
                    sgl = torch.from_numpy(sl[idxl]).to(device, torch.long, non_blocking=True)
                    zl = r_lv6.run(g_tile, g_seq, g_glob, g_mask, igl, spec_gpu=sgl)
                    g_act.index_copy_(0, igl, zl.argmax(dim=-1).int())

                actions_np[:] = g_act.cpu().numpy()
                sock.sendall(b"STEP\n")
                resp = rfile.readline().strip()
                if resp.startswith("DONE"):
                    break
                parts = resp.split()
                if parts[0] != "OK":
                    raise RuntimeError(resp)
                dm, tm = int(parts[2]), int(parts[3])
                now = time.perf_counter()
                if now - t_log >= 30.0:
                    el = now - t0
                    rate = dm / max(el, 1e-6)
                    print(f"[gpueval:{tag}] {dm:,}/{tm:,} matches ({100*dm/tm:5.1f}%) | {rate*8:,.0f} rds/s | el={el/60:.1f}m eta={(tm-dm)/max(rate,1e-6)/60:.1f}m", flush=True)
                    t_log = now
            sock.sendall(b"QUIT\n")
            _ = rfile.readline()
    finally:
        for _nm in ("actions_np", "tile_np", "seq_np", "glob_np", "mask_np", "slot_np", "active_np"):
            try:
                del locals()[_nm]
            except Exception:
                pass
        gc.collect()
        rfile.close()
        sock.close()
        try:
            mm.close()
        except BufferError:
            pass
        if shm_fd is not None:
            try:
                os.close(shm_fd)
            except Exception:
                pass
        proc.wait(timeout=60)
        del r_early, r_late, r_lv6, g_tile, g_seq, g_glob, g_mask, g_act
        empty_device_cache(device)

    el = time.perf_counter() - t0
    return {
        "elapsed_s": el,
        "cand_steps": n_cand_steps,
        "e_steps": n_e_steps,
        "l_steps": n_l_steps,
    }


def load_room_block_metrics(bin_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reads HMGEVL01 binary file -> per-room-block (shape [G]) arrays:
      (cand_avg_sc, cand_rpw_pct, cand_r1st_pct, cand_r4th_pct).
    Each room-block averages across its 4 duplicate 10-table rooms so blocks are strictly independent!
    """
    with open(bin_path, "rb") as f:
        hdr = f.read(32)
        assert hdr[:8] == b"HMGEVL01", hdr[:8]
        G, sch, seed, tot_rds = struct.unpack("<IIQQ", hdr[8:])
        arr = np.fromfile(f, dtype=np.int32).reshape(G, 4, 10, 4)
    # 10-table room sums: [G, 4, 4] (room_block, lane, player)
    rsum = arr.sum(axis=2, dtype=np.float64)
    # Per-match candidate score averaged over 40 matches in block: [G]
    cand_sc = arr[:, :, :, 0].mean(axis=(1, 2), dtype=np.float64)
    # Exact 10-table room pairwise win rate (against 3 opponents, ties = 0.5): [G, 4]
    c0 = rsum[:, :, 0:1]
    opps = rsum[:, :, 1:4]
    rpw_room = ((c0 > opps).astype(np.float64) + 0.5 * (c0 == opps).astype(np.float64)).mean(axis=2) * 100.0
    # Exact room 1st and 4th (ties split fractionally matching mathbench gpubench!)
    better = (opps > c0).sum(axis=2)
    tied = (opps == c0).sum(axis=2)
    # If better==0, cand shares 1st with tied opponents -> 1/(1+tied)
    r1st_room = np.where(better == 0, 100.0 / (1.0 + tied), 0.0)
    # If better+tied==3, cand is in the bottom tie group -> (3 - better == tied); probability of 4th = 1/(1+tied)
    worse = (opps < c0).sum(axis=2)
    r4th_room = np.where(worse == 0, 100.0 / (1.0 + tied), 0.0)
    return cand_sc, rpw_room.mean(axis=1), r1st_room.mean(axis=1), r4th_room.mean(axis=1)


def summarize_paired(name: str, a: Tuple[np.ndarray, ...], b: Tuple[np.ndarray, ...], z_one: float = 1.6448536, z_sim: float = 2.128) -> Dict[str, float]:
    # z_sim = 2.128 is one-sided Bonferroni 95% for m=3 comparisons (alpha=0.05/3=0.0167)
    G = len(a[0])
    out = {}
    parts = [f"  {name:16s} (G={G:,}):"]
    for idx, (k, u) in enumerate([("dScore", "pts/m"), ("dRPW", "pp"), ("dR1st", "pp"), ("dR4th", "pp")]):
        d = a[idx] - b[idx]
        mn = float(d.mean())
        se = float(d.std(ddof=1) / np.sqrt(G))
        t = mn / max(se, 1e-12)
        out[k] = mn; out[f"{k}_se"] = se; out[f"{k}_t"] = t
        if k == "dR4th":
            parts.append(f"{k}={mn:+.3f}±{se:.3f}{u}(UCB95={mn+z_one*se:+.3f},sim={mn+z_sim*se:+.3f})")
        elif k in ("dScore", "dRPW"):
            parts.append(f"{k}={mn:+.3f}±{se:.3f}{u}(t={t:+.2f},LCB95={mn-z_one*se:+.3f},simLCB={mn-z_sim*se:+.3f})")
    print(" ".join(parts), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=default_bin_path("gpueval"))
    add_device_arg(ap)
    ap.add_argument("--live-v6-ckpt", default="./checkpoints/live_v6/live_v6_shared.pt")
    ap.add_argument("--mode", choices=["factorial", "compare", "ab"], required=True)
    ap.add_argument("--base-ckpt", required=True, help="Reference v5.1 checkpoint (J00 / J0)")
    ap.add_argument("--base-ema", action="store_true")
    ap.add_argument("--cand-ckpt", required=True, help="Challenger checkpoint (P / JA)")
    ap.add_argument("--cand-ema", action="store_true")
    ap.add_argument("--cand-b-ckpt", default="", help="Second challenger checkpoint (JB) for --mode ab")
    ap.add_argument("--cand-b-ema", action="store_true")
    ap.add_argument("--v4-ckpt", default="", help="Optional secondary v4 baseline for compare mode")
    ap.add_argument("--room-blocks", type=int, default=4800, help="4800 -> 192,000 matches/arm")
    ap.add_argument("--seed", type=int, default=20278001)
    ap.add_argument("--schema", type=int, default=3)
    ap.add_argument("--lineup", default="uniform")
    ap.add_argument("--envs", type=int, default=2048)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--fp32", action="store_true", help="Disable BF16 autocast during evaluation for exact FP32 ONNX match")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    device = select_device(args.device)
    configure_device(device)
    use_bf16 = (not args.fp32) and supports_bf16(device)
    print(f"[gpueval] device={device} ({get_device_name(device)}) bf16={use_bf16} cuda_graph={supports_cuda_graph(device)}", flush=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lck = torch.load(args.live_v6_ckpt, map_location="cpu", weights_only=False)
    cond = ConditionedHangzhouActor(HangzhouActor(192, 6, 2, schema_version=3), int(lck["num_specs"]), int(lck["num_eras"]))
    cond.load_state_dict(lck["state_dict"], strict=True)
    lv6 = FastBatchedLiveV6(cond, era_id=4).to(device).eval()
    for p in lv6.parameters():
        p.requires_grad_(False)
    del cond, lck

    net_base = load_actor_any(args.base_ckpt, args.schema, device, use_ema=args.base_ema)
    net_cand = load_actor_any(args.cand_ckpt, args.schema, device, use_ema=args.cand_ema)

    if args.mode == "factorial":
        arms = [
            ("J00", net_base, None),
            ("J10", net_cand, net_base),
            ("J01", net_base, net_cand),
            ("J11", net_cand, None),
        ]
    elif args.mode == "ab":
        assert args.cand_b_ckpt, "--cand-b-ckpt is required for --mode ab"
        net_cand_b = load_actor_any(args.cand_b_ckpt, args.schema, device, use_ema=args.cand_b_ema)
        arms = [
            ("J0", net_base, None),
            ("JA", net_cand, None),
            ("JB", net_cand_b, None),
        ]
    else:
        arms = [
            ("base", net_base, None),
            ("cand", net_cand, None),
        ]
        if args.v4_ckpt:
            net_v4 = load_actor_any(args.v4_ckpt, 3, device, use_ema=True)
            arms.append(("v4", net_v4, None))

    metrics: Dict[str, Tuple[np.ndarray, ...]] = {}
    arm_stats: Dict[str, Dict[str, float]] = {}
    for tag, ne, nl in arms:
        ob = out_dir / f"{tag}_s{args.seed}_G{args.room_blocks}.bin"
        st_p = out_dir / f"{tag}_s{args.seed}_G{args.room_blocks}.stats.json"
        if not ob.is_file():
            st = run_arm(args.bin, ne, nl, lv6, args.room_blocks, args.seed, args.schema, args.lineup, ob, args.envs, args.workers, use_bf16, tag, device)
            st_p.write_text(json.dumps(st, indent=2), encoding="utf-8")
            arm_stats[tag] = st
        else:
            print(f"[gpueval:{tag}] reusing cached {ob}", flush=True)
            if st_p.is_file():
                arm_stats[tag] = json.loads(st_p.read_text(encoding="utf-8"))
        m = load_room_block_metrics(ob)
        metrics[tag] = m
        print(f"  [ABS {tag:4s}] AvgSc={m[0].mean():+.3f} RPW={m[1].mean():.2f}% R1st={m[2].mean():.2f}% R4th={m[3].mean():.2f}%", flush=True)

    print("\n=== PAIRED ROOM-BLOCK SUMMARY (EXACT CRN + MATCHED LINEUPS) ===", flush=True)
    summary: Dict[str, object] = {"arm_stats": arm_stats}
    if args.mode == "factorial":
        # Exact studentized max-t simultaneous 95% one-sided threshold across 3 challengers via Rademacher/wild bootstrap (5000 draws)
        d_mat = np.stack([metrics[k][0] - metrics["J00"][0] for k in ("J10", "J01", "J11")], axis=1)  # [G, 3]
        d_c = d_mat - d_mat.mean(axis=0, keepdims=True)
        se_v = d_mat.std(axis=0, ddof=1) / np.sqrt(len(d_mat))
        rng = np.random.default_rng(20261218)
        sgn = rng.choice([-1.0, 1.0], size=(5000, len(d_mat), 1))
        t_boot = ((sgn * d_c[None, :, :]).mean(axis=1) / np.maximum(se_v[None, :], 1e-12)).max(axis=1)
        z_maxt = float(np.quantile(t_boot, 0.95))
        print(f"  [Simultaneous 95% one-sided critical value across 3 arms: max-t={z_maxt:.3f}, Bonferroni=2.128]", flush=True)
        for k, desc in [("J10", "E=(J10-J00)"), ("J01", "L=(J01-J00)"), ("J11", "FULL=(J11-J00)")]:
            summary[k] = summarize_paired(desc, metrics[k], metrics["J00"], z_sim=z_maxt)
        # Interaction I = J11 - J10 - J01 + J00
        G = len(metrics["J00"][0])
        inter_sc = metrics["J11"][0] - metrics["J10"][0] - metrics["J01"][0] + metrics["J00"][0]
        inter_rpw = metrics["J11"][1] - metrics["J10"][1] - metrics["J01"][1] + metrics["J00"][1]
        i_sc_m, i_sc_se = float(inter_sc.mean()), float(inter_sc.std(ddof=1) / np.sqrt(G))
        i_rp_m, i_rp_se = float(inter_rpw.mean()), float(inter_rpw.std(ddof=1) / np.sqrt(G))
        print(f"  INTERACTION I    : dScore={i_sc_m:+.3f}±{i_sc_se:.3f}pts/m(t={i_sc_m/max(i_sc_se,1e-12):+.2f}) dRPW={i_rp_m:+.3f}±{i_rp_se:.3f}pp(t={i_rp_m/max(i_rp_se,1e-12):+.2f})", flush=True)
        summary["interaction"] = {"dScore": i_sc_m, "dScore_se": i_sc_se, "dRPW": i_rp_m, "dRPW_se": i_rp_se}
    elif args.mode == "ab":
        # Exact Codex C8 3-contrast Bonferroni (z=2.128): A-0, B-0, B-A + individual UCB95 (z=1.64485)
        summary["A_vs_0"] = summarize_paired("A - 0 (RB)", metrics["JA"], metrics["J0"], z_sim=2.128)
        summary["B_vs_0"] = summarize_paired("B - 0 (Linked)", metrics["JB"], metrics["J0"], z_sim=2.128)
        summary["B_vs_A"] = summarize_paired("B - A", metrics["JB"], metrics["JA"], z_sim=2.128)
        for tag_k, res in [("ArmA_RB", summary["A_vs_0"]), ("ArmB_Linked", summary["B_vs_0"])]:
            ucb95 = res["dScore"] + 1.6448536 * res["dScore_se"]
            sim_lcb = res["dScore"] - 2.128 * res["dScore_se"]
            ok = (
                res["dScore"] >= 0.300
                and sim_lcb > 0.0
                and ucb95 > 0.500
                and res["dRPW"] >= -0.25
                and res["dR4th"] <= 0.50
            )
            print(
                f"  [C8 16M->64M GATE {tag_k:11s}]: dSc={res['dScore']:+.3f}(>=+0.30) simLCB={sim_lcb:+.3f}(>0) "
                f"UCB95={ucb95:+.3f}(>+0.50) dRPW={res['dRPW']:+.3f}(>=-0.25) dR4={res['dR4th']:+.3f}(<=+0.50) => {'PASS' if ok else 'FAIL'}",
                flush=True,
            )
    else:
        summary["cand_vs_base"] = summarize_paired("cand - base", metrics["cand"], metrics["base"])
        if "v4" in metrics:
            summary["cand_vs_v4"] = summarize_paired("cand - v4", metrics["cand"], metrics["v4"])
            summary["base_vs_v4"] = summarize_paired("base - v4", metrics["base"], metrics["v4"])

    (out_dir / f"summary_s{args.seed}_G{args.room_blocks}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
