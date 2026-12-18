"""Stage-1 Offline Knowledge Distillation & Oracle Critic Pretraining.

Consumes zero-copy encoded batches from `bin/rldata.exe -mode serve-shards`
and trains HangzhouActor + OracleCritic jointly on RTX 5080 (BF16):
  - Hard V8 Cross-Entropy (phase-weighted: 1x draw, 2x response, 3x hu/gang/baotou)
  - Soft V8 EV-Advantage KL Distillation (temperature-scaled over legal actions)
  - HL-Gauss SymLog Distributional Oracle Critic (round delta + 8-round return)
  - 3 Opponent-Belief Auxiliary Heads (tenpai/baotou, jokers, tile demand)
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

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
from model import (
    FEATURE_SCHEMA_VERSION,
    GLOBAL_DIM,
    HangzhouActor,
    NUM_ACTIONS,
    NUM_TILES,
    OracleCritic,
    SEQ_LEN,
    SEQ_PAD_TOKEN,
    SEQ_SEATS,
    TILE_CHANNELS,
    compute_aux_belief_loss,
    count_parameters,
    load_actor_compat,
    load_critic_compat,
)
from shm_bridge import ShardServerClient


def to_device_batch(views: Dict[str, np.ndarray], cnt: int, device: torch.device) -> Dict[str, torch.Tensor]:
    # Copy from volatile SHM slot into pinned/contiguous tensors before async H2D transfer.
    out: Dict[str, torch.Tensor] = {}
    for k, arr in views.items():
        t = torch.from_numpy(np.array(arr[:cnt], copy=True))
        out[k] = t.to(device, non_blocking=True)
    return out


def compute_distill_losses(
    actor: HangzhouActor,
    critic: OracleCritic,
    batch: Dict[str, torch.Tensor],
    kl_temp: float,
    kl_weight: float,
    val_weight: float,
    aux_weight: float,
    use_bf16: bool,
):
    tile = batch["tile"]
    seq = batch["seq"]
    glob = batch["glob"]
    mask = batch["mask"]
    o_tile = batch["o_tile"]
    o_glob = batch["o_glob"]
    ev_diff = batch["ev_diff"]
    action = batch["action"].long()
    weight = batch["weight"]
    round_delta = batch["round_delta"]
    match_ret = batch["match_ret"]

    with autocast_ctx(tile.device, enabled=use_bf16):
        logits, aux = actor(tile, seq, glob, mask)
        r_logits, m_logits = critic(tile, seq, glob, o_tile, o_glob)

    logits_f = logits.float()
    log_probs = F.log_softmax(logits_f, dim=-1)

    # 1. Phase-weighted Hard CE
    ce_per = F.nll_loss(log_probs, action, reduction="none")
    w_norm = weight / weight.mean().clamp_min(1e-6)
    loss_ce = (ce_per * w_norm).mean()

    # 2. Soft V8 EV-Advantage KL over legal actions
    mask_f = mask.float()
    teacher_logits = (ev_diff.float() / kl_temp).masked_fill(mask_f < 0.5, -1e9)
    teacher_probs = F.softmax(teacher_logits, dim=-1)
    # KL(p_teacher || p_student) = sum p_t * (log p_t - log p_s)
    teacher_log_probs = F.log_softmax(teacher_logits, dim=-1)
    kl_per = (teacher_probs * (teacher_log_probs - log_probs)).sum(dim=-1).clamp_min(0.0)
    loss_kl = (kl_per * w_norm).mean()

    # 3. Distributional Oracle Critic HL-Gauss losses
    loss_v_round = critic.support.loss(r_logits, round_delta)
    loss_v_match = critic.support.loss(m_logits, match_ret)
    loss_val = loss_v_round + loss_v_match

    # 4. Opponent belief auxiliary loss
    loss_aux = compute_aux_belief_loss(aux, o_tile, o_glob)

    total = loss_ce + kl_weight * loss_kl + val_weight * loss_val + aux_weight * loss_aux

    with torch.no_grad():
        preds = logits_f.argmax(dim=-1)
        correct = (preds == action).float()
        top3 = logits_f.topk(k=3, dim=-1).indices
        correct3 = (top3 == action.unsqueeze(-1)).any(dim=-1).float()
        is_draw = glob[:, 0] > 0.5
        is_resp = ~is_draw
        is_high = weight >= 2.5

        v_r_pred = critic.support.decode(r_logits)
        v_m_pred = critic.support.decode(m_logits)

    stats = {
        "loss": float(total.item()),
        "ce": float(loss_ce.item()),
        "kl": float(loss_kl.item()),
        "val": float(loss_val.item()),
        "aux": float(loss_aux.item()),
        "top1": float(correct.mean().item()),
        "top3": float(correct3.mean().item()),
        "draw_correct": float(correct[is_draw].sum().item()),
        "draw_count": int(is_draw.sum().item()),
        "resp_correct": float(correct[is_resp].sum().item()),
        "resp_count": int(is_resp.sum().item()),
        "high_correct": float(correct[is_high].sum().item()),
        "high_count": int(is_high.sum().item()),
        "v_r_pred": v_r_pred.cpu().numpy(),
        "v_r_tgt": round_delta.cpu().numpy(),
        "v_m_pred": v_m_pred.cpu().numpy(),
        "v_m_tgt": match_ret.cpu().numpy(),
    }
    return total, stats


@torch.no_grad()
def evaluate(
    actor: HangzhouActor,
    critic: OracleCritic,
    client: ShardServerClient,
    device: torch.device,
    kl_temp: float,
    kl_weight: float,
    val_weight: float,
    aux_weight: float,
    use_bf16: bool,
) -> Dict[str, float]:
    actor.eval()
    critic.eval()
    client.reset()

    n_tot = 0
    sums = {"loss": 0.0, "ce": 0.0, "kl": 0.0, "val": 0.0, "aux": 0.0, "top1": 0.0, "top3": 0.0}
    draw_ok, draw_n = 0.0, 0
    resp_ok, resp_n = 0.0, 0
    high_ok, high_n = 0.0, 0
    vr_preds, vr_tgts = [], []
    vm_preds, vm_tgts = [], []

    while True:
        item = client.next_batch()
        if item is None:
            break
        views, cnt = item
        batch = to_device_batch(views, cnt, device)
        _, st = compute_distill_losses(actor, critic, batch, kl_temp, kl_weight, val_weight, aux_weight, use_bf16)
        n_tot += cnt
        for k in sums:
            sums[k] += st[k] * cnt
        draw_ok += st["draw_correct"]
        draw_n += st["draw_count"]
        resp_ok += st["resp_correct"]
        resp_n += st["resp_count"]
        high_ok += st["high_correct"]
        high_n += st["high_count"]
        vr_preds.append(st["v_r_pred"])
        vr_tgts.append(st["v_r_tgt"])
        vm_preds.append(st["v_m_pred"])
        vm_tgts.append(st["v_m_tgt"])

    def explained_var(preds_list, tgts_list) -> float:
        if not preds_list:
            return 0.0
        p = np.concatenate(preds_list)
        y = np.concatenate(tgts_list)
        vy = float(np.var(y))
        if vy < 1e-8:
            return 0.0
        return 1.0 - float(np.var(y - p)) / vy

    denom = max(n_tot, 1)
    return {
        "loss": sums["loss"] / denom,
        "ce": sums["ce"] / denom,
        "kl": sums["kl"] / denom,
        "val": sums["val"] / denom,
        "aux": sums["aux"] / denom,
        "top1": sums["top1"] / denom,
        "top3": sums["top3"] / denom,
        "draw_top1": draw_ok / max(draw_n, 1),
        "resp_top1": resp_ok / max(resp_n, 1),
        "high_top1": high_ok / max(high_n, 1),
        "ev_round": explained_var(vr_preds, vr_tgts),
        "ev_match": explained_var(vm_preds, vm_tgts),
        "frames": float(n_tot),
    }


def run_v5_analytic_init(args) -> None:
    """Builds the RL v5 analytical Stage-1.5 initialization directly from RL v4:
    exact RL v4 weights + trainable gated early-turn efficiency residual (beta_sh2, beta_sh3),
    preserving CanHu/Piao/Gang/Response/Sh0/Sh1 bit-identically by construction.
    """
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    cfg = dict(ckpt.get("model_cfg", {}))
    dim = int(cfg.get("dim", 192))
    conv_blocks = int(cfg.get("conv_blocks", 6))
    attn_blocks = int(cfg.get("attn_blocks", 2))
    schema_ver = int(cfg.get("schema_version", FEATURE_SCHEMA_VERSION))
    model_cfg = {
        "schema_version": schema_ver,
        "dim": dim,
        "conv_blocks": conv_blocks,
        "attn_blocks": attn_blocks,
    }
    base_sd = ckpt["actor_ema"] if (args.init_use_ema and "actor_ema" in ckpt) else (ckpt.get("actor_ema") or ckpt["actor"])

    actor_v4 = HangzhouActor(dim=dim, num_conv_blocks=conv_blocks, num_attn_blocks=attn_blocks, schema_version=schema_ver).eval()
    load_actor_compat(actor_v4, base_sd)

    actor_v5 = HangzhouActor(dim=dim, num_conv_blocks=conv_blocks, num_attn_blocks=attn_blocks, schema_version=schema_ver).eval()
    load_actor_compat(actor_v5, base_sd)
    with torch.no_grad():
        actor_v5.eff_beta_sh2.fill_(float(args.beta_sh2))
        actor_v5.eff_beta_sh3.fill_(float(args.beta_sh3))

    # Protected-behavior invariance gate: verify EXACT 0.0 diff on CanHu, SelfGang, Response, Sh0, Sh1!
    rng = np.random.default_rng(51000)
    b = 64
    t_np = rng.uniform(0.0, 1.0, size=(b, TILE_CHANNELS, NUM_TILES)).astype(np.float32)
    s_np = rng.integers(0, SEQ_PAD_TOKEN + 1, size=(b, SEQ_SEATS, SEQ_LEN), dtype=np.int32)
    g_np = rng.uniform(0.0, 0.5, size=(b, GLOBAL_DIM)).astype(np.float32)
    m_np = np.zeros((b, NUM_ACTIONS), dtype=np.float32)
    # 0..15: CanHu legal; 16..31: SelfGang legal; 32..47: Response phase; 48..63: Sh0/Sh1 draw
    for i in range(b):
        m_np[i, :14] = 1.0
        g_np[i, 0] = 1.0
        g_np[i, 19] = 0.9
        g_np[i, 22] = 0.0
        g_np[i, 98] = 3.0 / 7.0  # Sh3
        if i < 16:
            m_np[i, 34] = 1.0  # CanHu
        elif i < 32:
            m_np[i, 45] = 1.0  # SelfGang
        elif i < 48:
            g_np[i, 0] = 0.0   # Response
            m_np[i, :14] = 0.0
            m_np[i, 35:37] = 1.0
        else:
            g_np[i, 98] = 0.0 if i < 56 else 0.2  # Sh0 / Sh1
    with torch.no_grad():
        l4 = actor_v4.policy_logits(torch.from_numpy(t_np), torch.from_numpy(s_np), torch.from_numpy(g_np), torch.from_numpy(m_np))
        l5 = actor_v5.policy_logits(torch.from_numpy(t_np), torch.from_numpy(s_np), torch.from_numpy(g_np), torch.from_numpy(m_np))
    prot_diff = float((l4 - l5).abs().max().item())
    if prot_diff > 1e-6:
        raise RuntimeError(f"v5-analytic-init FAILED protected-behavior gate: max_diff={prot_diff}")

    payload = {
        "model_cfg": model_cfg,
        "actor": actor_v5.state_dict(),
        "actor_ema": actor_v5.state_dict(),
        "init_meta": {
            "source_actor": args.init_ckpt,
            "beta_sh2": float(args.beta_sh2),
            "beta_sh3": float(args.beta_sh3),
            "protected_max_diff": prot_diff,
        },
    }
    if args.critic_ckpt:
        cck = torch.load(args.critic_ckpt, map_location="cpu", weights_only=False)
        if "critic" in cck:
            critic = OracleCritic(dim=int(cck.get("model_cfg", {}).get("critic_dim", args.critic_dim)))
            load_critic_compat(critic, cck["critic"])
            payload["critic"] = critic.state_dict()
            payload["init_meta"]["source_critic"] = args.critic_ckpt

    pt_path = out_dir / "actor.pt"
    onnx_path = out_dir / "actor.onnx"
    parity_path = out_dir / "actor_parity.bin"
    torch.save(payload, pt_path)
    max_diff = export_actor_onnx(
        actor_v5, onnx_path, model_id="hachimitsu_rl_v5_init", parity_out=parity_path, parity_samples=32
    )
    print(
        f"[v5-analytic-init] saved {pt_path} & {onnx_path} "
        f"(beta_sh2={args.beta_sh2:.2f}, beta_sh3={args.beta_sh3:.2f}, "
        f"protected_diff={prot_diff:.2e}, onnx_parity={max_diff:.2e}, critic={'yes' if 'critic' in payload else 'no'})",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Stage-1 V8 soft-EV distillation / RL v5 analytical init")
    parser.add_argument("--mode", type=str, default="stage1", choices=["stage1", "v5-analytic-init"])
    parser.add_argument("--init-ckpt", type=str, default="")
    parser.add_argument("--init-use-ema", action="store_true")
    parser.add_argument("--critic-ckpt", type=str, default="")
    parser.add_argument("--beta-sh2", type=float, default=1.35)
    parser.add_argument("--beta-sh3", type=float, default=2.50)
    parser.add_argument("--data-dir", type=str, default="./data/v8_distill")
    parser.add_argument("--rldata-bin", type=str, default=default_bin_path("rldata"))
    add_device_arg(parser)
    parser.add_argument("--out-dir", type=str, default="./checkpoints/stage1")
    parser.add_argument("--log-dir", type=str, default="./runs/stage1")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--critic-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--kl-temp", type=float, default=1.5)
    parser.add_argument("--kl-weight", type=float, default=0.8)
    parser.add_argument("--val-weight", type=float, default=0.5)
    parser.add_argument("--aux-weight", type=float, default=0.3)
    parser.add_argument("--dim", type=int, default=192)
    parser.add_argument("--conv-blocks", type=int, default=6)
    parser.add_argument("--attn-blocks", type=int, default=2)
    parser.add_argument("--critic-dim", type=int, default=160)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--resume", type=str, default="")
    args = parser.parse_args()

    if args.mode == "v5-analytic-init":
        if not args.init_ckpt:
            raise ValueError("--mode v5-analytic-init requires --init-ckpt")
        run_v5_analytic_init(args)
        return

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = select_device(args.device)
    configure_device(device)
    use_bf16 = supports_bf16(device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=args.log_dir)

    actor = HangzhouActor(dim=args.dim, num_conv_blocks=args.conv_blocks, num_attn_blocks=args.attn_blocks, schema_version=FEATURE_SCHEMA_VERSION).to(device)
    critic = OracleCritic(dim=args.critic_dim).to(device)

    print(
        f"[stage1] device={device} ({get_device_name(device)}) bf16={use_bf16} "
        f"actor_params={count_parameters(actor):,} critic_params={count_parameters(critic):,}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": actor.parameters(), "lr": args.lr},
            {"params": critic.parameters(), "lr": args.critic_lr},
        ],
        weight_decay=args.weight_decay,
    )

    rldata_bin = str(Path(args.rldata_bin).resolve())
    data_dir = str(Path(args.data_dir).resolve())

    train_client = ShardServerClient([
        rldata_bin, "-mode", "serve-shards",
        "-dir", data_dir, "-prefix", "train_",
        "-batch", str(args.batch_size), "-workers", str(args.workers),
        "-shuffle-seed", str(args.seed),
    ])
    val_client = ShardServerClient([
        rldata_bin, "-mode", "serve-shards",
        "-dir", data_dir, "-prefix", "val_",
        "-batch", str(args.batch_size), "-workers", str(max(2, args.workers // 2)),
        "-shuffle-seed", str(args.seed + 1),
    ])

    steps_per_epoch = max(1, (train_client.total_frames + args.batch_size - 1) // args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(total_steps, 1), eta_min=args.lr * 0.05)

    start_epoch = 1
    best_val_top1 = -1.0
    global_step = 0
    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        load_actor_compat(actor, ckpt["actor"])
        load_critic_compat(critic, ckpt["critic"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_top1 = float(ckpt.get("best_val_top1", -1.0))
        global_step = int(ckpt.get("global_step", 0))
        print(f"[stage1] resumed from {args.resume} at epoch {start_epoch}", flush=True)

    model_cfg = {
        "schema_version": FEATURE_SCHEMA_VERSION,
        "dim": args.dim,
        "conv_blocks": args.conv_blocks,
        "attn_blocks": args.attn_blocks,
        "critic_dim": args.critic_dim,
    }

    try:
        for epoch in range(start_epoch, args.epochs + 1):
            actor.train()
            critic.train()
            train_client.reset()
            t0 = time.perf_counter()
            ep_frames = 0
            ep_loss = 0.0
            ep_top1 = 0.0

            while True:
                item = train_client.next_batch()
                if item is None:
                    break
                views, cnt = item
                batch = to_device_batch(views, cnt, device)

                optimizer.zero_grad(set_to_none=True)
                loss, st = compute_distill_losses(
                    actor, critic, batch,
                    args.kl_temp, args.kl_weight, args.val_weight, args.aux_weight, use_bf16,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

                global_step += 1
                ep_frames += cnt
                ep_loss += st["loss"] * cnt
                ep_top1 += st["top1"] * cnt

                if global_step % 50 == 0:
                    writer.add_scalar("train/loss", st["loss"], global_step)
                    writer.add_scalar("train/ce", st["ce"], global_step)
                    writer.add_scalar("train/kl", st["kl"], global_step)
                    writer.add_scalar("train/val_loss", st["val"], global_step)
                    writer.add_scalar("train/aux_loss", st["aux"], global_step)
                    writer.add_scalar("train/top1", st["top1"], global_step)
                    writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], global_step)

            dt = max(time.perf_counter() - t0, 1e-6)
            val_m = evaluate(
                actor, critic, val_client, device,
                args.kl_temp, args.kl_weight, args.val_weight, args.aux_weight, use_bf16,
            )

            print(
                f"[epoch {epoch:02d}/{args.epochs}] "
                f"train_loss={ep_loss/max(ep_frames,1):.4f} train_top1={100*ep_top1/max(ep_frames,1):.2f}% "
                f"({ep_frames/dt:,.0f} fps) | "
                f"val_top1={100*val_m['top1']:.2f}% (draw={100*val_m['draw_top1']:.2f}% "
                f"resp={100*val_m['resp_top1']:.2f}% high={100*val_m['high_top1']:.2f}% top3={100*val_m['top3']:.2f}%) "
                f"ev_rd={val_m['ev_round']:.3f} ev_mt={val_m['ev_match']:.3f}",
                flush=True,
            )

            for k, v in val_m.items():
                writer.add_scalar(f"val/{k}", v, epoch)

            ckpt_payload = {
                "epoch": epoch,
                "global_step": global_step,
                "best_val_top1": max(best_val_top1, val_m["top1"]),
                "model_cfg": model_cfg,
                "actor": actor.state_dict(),
                "critic": critic.state_dict(),
                "optimizer": optimizer.state_dict(),
                "val_metrics": val_m,
            }
            torch.save(ckpt_payload, out_dir / "stage1_last.pt")
            if val_m["top1"] > best_val_top1:
                best_val_top1 = val_m["top1"]
                torch.save(ckpt_payload, out_dir / "stage1_best.pt")
    finally:
        train_client.close()
        val_client.close()
        writer.close()


if __name__ == "__main__":
    main()
