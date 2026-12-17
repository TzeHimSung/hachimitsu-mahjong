"""Stage-2 Local Self-Play + PFSP League Reinforcement Learning (Asymmetric Oracle PPO).

Connects to `bin/rlenv.exe` over zero-copy Windows shared memory and trains
HangzhouActor + OracleCritic on RTX 5080 (BF16) with:
  - Per-(env, seat) multi-round trajectory alignment (intra-round gamma=1.0,
    inter-round gamma=0.95 for exact `谁胡谁坐庄` dealer continuation value)
  - Unbiased linear-decoded HL-Gauss SymLog Distributional Oracle Critic + EV monitoring
  - Exact analytical full-distribution KL anchor to frozen Stage-1 reference policy
  - GPU-resident rollout buffer during PPO epochs (zero redundant PCIe transfers)
  - Critic warmup lock & --resume with live hyperparameter override support
  - PFSP historical snapshot pool + frozen V8 student + real exact Go V8 + archetypes
  - Continuous opponent-belief auxiliary supervision
  - Periodic ONNX export + held-out `mathbench` 2v2 evaluation gate vs frozen V8
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical
from torch.utils.tensorboard import SummaryWriter

from export_onnx import export_actor_onnx
from model import (
    FEATURE_SCHEMA_VERSION,
    GLOBAL_DIM,
    HangzhouActor,
    NUM_ACTIONS,
    NUM_TILES,
    ORACLE_GLOBAL_DIM,
    ORACLE_TILE_CHANNELS,
    OracleCritic,
    SEQ_LEN,
    SEQ_SEATS,
    TILE_CHANNELS,
    compute_aux_belief_loss,
    count_parameters,
    load_actor_compat,
    load_critic_compat,
)
from shm_bridge import VecEnvClient
from v5_routing import (
    CLS_DLR,
    CLS_E2,
    CLS_E3,
    CLS_HP,
    compute_v5_dual_target_log_probs,
    masked_kl,
    masked_log_softmax,
    v5_dual_free_kl_weights,
    v5_dual_kl_weights,
)


@dataclass
class StepEntry:
    buf_idx: int
    round_no: int
    v_match: float
    v_round: float
    reward: float = 0.0
    round_end: bool = False
    match_end: bool = False


class SnapshotPool:
    """PFSP historical actor pool stored on CPU RAM and loaded into two GPU slots."""

    def __init__(self, max_size: int = 16):
        self.max_size = max_size
        self.states: List[Dict[str, torch.Tensor]] = []
        self.win_rates: List[float] = []

    def add(self, actor: HangzhouActor) -> None:
        sd = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
        if len(self.states) >= self.max_size:
            self.states.pop(0)
            self.win_rates.pop(0)
        self.states.append(sd)
        self.win_rates.append(0.5)

    def sample_index(self, rng: np.random.Generator) -> int:
        if len(self.states) <= 1:
            return 0
        w = np.array([(1.0 - wr) ** 2 + 0.08 for wr in self.win_rates], dtype=np.float64)
        w /= w.sum()
        return int(rng.choice(len(self.states), p=w))

    def update_winrate(self, idx: int, learner_won_frac: float, ema: float = 0.15) -> None:
        if 0 <= idx < len(self.win_rates):
            self.win_rates[idx] = (1.0 - ema) * self.win_rates[idx] + ema * learner_won_frac


def parse_mathbench_2v2(output: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    m_diff = re.search(r"Paired Diff \(A - B\):\s*([+-]?\d+(?:\.\d+)?)\s*±\s*(\d+(?:\.\d+)?)", output)
    if m_diff:
        out["paired_diff"] = float(m_diff.group(1))
        out["paired_se"] = float(m_diff.group(2))
    m_t = re.search(r"\|\s*t\s*=\s*([+-]?\d+(?:\.\d+)?)\s*\(p\s*=\s*([0-9.eE+-]+)\)", output)
    if m_t:
        out["t_stat"] = float(m_t.group(1))
        out["p_value"] = float(m_t.group(2))
    m_pw = re.search(r"H2H PairW\(A vs B\)\s*=\s*(\d+(?:\.\d+)?)%", output)
    if m_pw:
        out["pair_w"] = float(m_pw.group(1))
    m_elo = re.search(r"ELO500\s*=\s*([+-]?\d+(?:\.\d+)?)", output)
    if m_elo:
        out["elo500"] = float(m_elo.group(1))
    m_rd = re.search(r"RoomDiff=([+-]?\d+(?:\.\d+)?)", output)
    if m_rd:
        out["room_diff"] = float(m_rd.group(1))
    m_rpw = re.search(r"RoomPairW=(\d+(?:\.\d+)?)%", output)
    if m_rpw:
        out["room_pair_w"] = float(m_rpw.group(1))
    return out


def run_heldout_eval(
    actor: HangzhouActor,
    out_onnx: Path,
    mathbench_bin: Path,
    eval_rounds: int,
    eval_seed: int,
    model_id: str,
    eval_log_path: Path,
    baseline_onnx: str = "",
    skip_export: bool = False,
) -> Dict[str, float]:
    if not skip_export:
        export_actor_onnx(actor, out_onnx, model_id=model_id, parity_samples=8)
    cmd = [
        str(mathbench_bin),
        "-mode", "2v2",
        "-candidate-onnx", str(out_onnx),
        "-rounds", str(eval_rounds),
        "-seed", str(eval_seed),
    ]
    if baseline_onnx:
        cmd.extend(["-baseline-onnx", baseline_onnx])
    else:
        cmd.extend(["-baseline", "v8"])
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        print(f"[eval] mathbench failed (rc={res.returncode}): {res.stderr}", flush=True)
        return {}
    with open(eval_log_path, "a", encoding="utf-8") as f:
        tag = f"vs {Path(baseline_onnx).name}" if baseline_onnx else "vs v8"
        f.write(f"\n=== {model_id} {tag} (seed={eval_seed} rounds={eval_rounds}) ===\n")
        f.write(res.stdout)
    return parse_mathbench_2v2(res.stdout)


def explained_variance(preds: np.ndarray, targets: np.ndarray) -> float:
    vy = float(np.var(targets))
    if vy < 1e-8:
        return 0.0
    return 1.0 - float(np.var(targets - preds)) / vy


def compute_gae_for_trajs(
    trajs: List[Tuple[List[StepEntry], float, float]],
    n_total: int,
    gamma_round: float,
    gae_lambda: float,
    use_rb_round: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    adv = np.zeros(n_total, dtype=np.float32)
    ret_match = np.zeros(n_total, dtype=np.float32)
    ret_round = np.zeros(n_total, dtype=np.float32)
    val_match = np.zeros(n_total, dtype=np.float32)
    val_round = np.zeros(n_total, dtype=np.float32)

    for entries, boot_match, boot_round in trajs:
        if not entries:
            continue
        next_v_m = boot_match
        next_v_r = boot_round
        next_gae = 0.0
        next_r_ret = boot_round
        next_m_ret = boot_match

        for i in range(len(entries) - 1, -1, -1):
            e = entries[i]
            if e.match_end:
                g_m = 0.0
                g_r = 0.0
                next_v_m = 0.0
                next_v_r = 0.0
                next_gae = 0.0
                next_r_ret = 0.0
                next_m_ret = 0.0
            elif e.round_end:
                g_m = gamma_round
                g_r = 0.0
                next_v_r = 0.0
                if use_rb_round:
                    next_gae = 0.0
                next_r_ret = 0.0
            else:
                g_m = 1.0
                g_r = 1.0

            val_match[e.buf_idx] = e.v_match
            val_round[e.buf_idx] = e.v_round

            cur_r_ret = e.reward + g_r * next_r_ret
            ret_round[e.buf_idx] = cur_r_ret
            next_r_ret = cur_r_ret

            cur_m_ret = e.reward + g_m * next_m_ret
            ret_match[e.buf_idx] = cur_m_ret
            next_m_ret = cur_m_ret

            if use_rb_round:
                # High-SNR Rao-Blackwellized single-round GAE (reward already includes exact
                # zero-sum next-dealer continuation potential for rounds < 8!).
                delta = e.reward + g_r * next_v_r - e.v_round
                next_gae = delta + g_r * gae_lambda * next_gae
                adv[e.buf_idx] = next_gae
            else:
                delta = e.reward + g_m * next_v_m - e.v_match
                next_gae = delta + g_m * gae_lambda * next_gae
                adv[e.buf_idx] = next_gae

            next_v_m = e.v_match
            next_v_r = e.v_round

    return adv, ret_match, ret_round, val_match, val_round


def main():
    parser = argparse.ArgumentParser(description="Stage-2 Asymmetric Oracle PPO + PFSP League RL")
    parser.add_argument("--init-ckpt", type=str, default="", help="Initial .pt checkpoint for warm start")
    parser.add_argument("--init-use-ema", action="store_true", help="When loading --init-ckpt, initialize actor & actor_ema from its actor_ema weights if present")
    parser.add_argument("--ref-ckpt", type=str, default="", help="KL-anchor checkpoint (defaults to --init-ckpt; uses actor_ema when --init-use-ema or present)")
    parser.add_argument("--v8-student-ckpt", type=str, default="", help="Checkpoint for GPU opponent slot 1 (v1: V8 student | v2: frozen RL v1 champion)")
    parser.add_argument("--v8-student-use-ema", action="store_true", help="Load actor_ema from --v8-student-ckpt if present")
    parser.add_argument("--live-top-ckpt", type=str, default="", help="LiveTopBC / LiveApexFanBC checkpoint for GPU SlotLiveTop=5")
    parser.add_argument("--live-ctrl-ckpt", type=str, default="", help="Optional LiveApexCtrlBC checkpoint for GPU SlotLiveCtrl=6 (with --live-top-ckpt activates -league v3 60% 1v3)")
    parser.add_argument("--live-v5-dir", type=str, default="", help="Directory of 5 LiveV5 BC specialist subdirs (ajin,fan,control,youmiya,field) for cycling League V5 slots 5..7")
    parser.add_argument("--adapter-lr", type=float, default=0.0, help="Separate higher LR for Schema v3 stem_v3/ctx_v3 adapters (0 = use --actor-lr)")
    parser.add_argument("--shortcut-lr", type=float, default=0.0, help="Separate higher LR for tile_shortcut/resp_shortcut/eff_beta (0 = use --actor-lr)")
    parser.add_argument("--kl-profile", type=str, default="scalar", choices=["scalar", "v5-selective", "v5-soup", "v5-dual", "v5-dual-free"], help="KL anchor weighting: scalar | v5-selective | v5-soup | v5-dual | v5-dual-free (7 v4-protected buckets + E3/E2 0.002->0 by iter 100 to ref=v51_dual_init)")
    parser.add_argument("--freeze-eff-beta", action="store_true", help="Keep eff_beta_sh2/sh3 frozen at 0 (pure learned Schema v3 weights)")
    parser.add_argument("--gang-live-kl-start", type=float, default=0.0, help="Decaying KL(pi||pi_ctrl_or_live) on exact self-gang frames (mask[:,41:]) decaying to 0 at --gang-live-kl-end-iter")
    parser.add_argument("--fan-live-kl-start", type=float, default=0.0, help="Decaying KL(pi||pi_live_fan) on J>=2 draw frames decaying to 0 at --gang-live-kl-end-iter")
    parser.add_argument("--gang-live-kl-end-iter", type=int, default=120, help="Iteration at which decaying exploration KL bridges reach exactly 0.0")
    parser.add_argument("--tail-risk-alpha", type=float, default=0.0, help="Smooth quadratic catastrophe penalty alpha*max(0,-r-0.5)^2 on extreme single-round losses (>12pts) for 4th-place avoidance")
    parser.add_argument("--eval-rlv1-onnx", type=str, default="", help="Optional RL v1 ONNX path for secondary H2H held-out evaluation every --eval-every iters")
    parser.add_argument("--eval-rlv1-seed", type=int, default=20269911, help="Held-out validation seed for H2H vs --eval-rlv1-onnx")
    parser.add_argument("--resume", type=str, default="", help="Resume Stage-2 PPO from an existing ppo_*.pt checkpoint")
    parser.add_argument("--reset-critic", action="store_true", help="Re-initialize OracleCritic fresh instead of loading static Stage-1 critic")
    parser.add_argument("--use-rb-round", action="store_true", default=True, help="Use Rao-Blackwellized single-round reward + lagged exact dealer continuation potential")
    parser.add_argument("--no-rb-round", dest="use_rb_round", action="store_false", help="Disable Rao-Blackwellized round potential and use raw multi-round GAE")
    parser.add_argument("--gamma-cont", type=float, default=1.0, help="Discount factor for exact lagged dealer continuation potential D_k = d + gamma_cont*rho*D_{k-1} (1.0 = exact 8-round score)")
    parser.add_argument("--complete-match", action="store_true", help="Drain complete 8-round matches per rollout (zero horizon truncation, exact per-round event accounting)")
    parser.add_argument("--league", type=str, default="", help="Explicit league preset: v1 | v2 | v3 | v4 | v5 (empty = auto from live ckpts)")
    parser.add_argument("--cat-reweight", action="store_true", help="Reweight actor PG loss by env-table target category share so 1v3 categories match table proportions")
    parser.add_argument("--target-kl", type=float, default=0.012, help="Stop additional PPO epochs when approx old-to-new KL exceeds threshold (0 disables)")
    parser.add_argument("--max-clip-frac", type=float, default=0.22, help="Stop additional PPO epochs when clip fraction exceeds threshold (0 disables)")
    parser.add_argument("--opp-argmax", action="store_true", help="Use deterministic argmax for GPU opponent slots (v8_student, hist_a/b) so opponents play at full speed/strength")
    parser.add_argument("--opp-temp", type=float, default=1.0, help="Sampling temperature for GPU opponent slots when --opp-argmax is false")
    parser.add_argument("--match-val-weight", type=float, default=0.0, help="Weight on noisy multi-round match_head loss (0.0 keeps OracleCritic trunk 100%% focused on high-SNR round EV)")
    parser.add_argument("--ema-decay", type=float, default=0.992, help="EMA decay for smoothed evaluation Actor weights (0 disables)")
    parser.add_argument("--actor-lr-end", type=float, default=1.0e-5, help="Final Actor LR for cosine annealing")
    parser.add_argument("--rlenv-bin", type=str, default="./bin/rlenv.exe")
    parser.add_argument("--mathbench-bin", type=str, default="./bin/mathbench.exe")
    parser.add_argument("--out-dir", type=str, default="./checkpoints/ppo")
    parser.add_argument("--log-dir", type=str, default="./runs/ppo")
    parser.add_argument("--envs", type=int, default=512)
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--rollout-steps", type=int, default=128)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--ppo-epochs", type=int, default=3)
    parser.add_argument("--minibatch", type=int, default=2048)
    parser.add_argument("--actor-lr", type=float, default=1.2e-4)
    parser.add_argument("--critic-lr", type=float, default=5e-4)
    parser.add_argument("--clip-eps", type=float, default=0.15)
    parser.add_argument("--gamma-round", type=float, default=0.95)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--ent-draw", type=float, default=0.008)
    parser.add_argument("--ent-draw-end", type=float, default=-1.0, help="Final draw entropy coef for cosine schedule (<0 keeps constant --ent-draw)")
    parser.add_argument("--ent-resp", type=float, default=0.012)
    parser.add_argument("--ent-resp-end", type=float, default=-1.0, help="Final resp entropy coef for cosine schedule (<0 keeps constant --ent-resp)")
    parser.add_argument("--kl-start", type=float, default=0.03)
    parser.add_argument("--kl-end", type=float, default=0.002)
    parser.add_argument("--aux-weight", type=float, default=0.1)
    parser.add_argument("--critic-warmup", type=int, default=30, help="Iterations to lock Actor while calibrating Critic")
    parser.add_argument("--snapshot-every", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--eval-rounds", type=int, default=3200)
    parser.add_argument("--eval-seed", type=int, default=20269901)
    parser.add_argument("--env-seed", type=int, default=5000001)
    parser.add_argument("--pure-selfplay", action="store_true")
    parser.add_argument("--ycbk", action="store_true")
    parser.add_argument("--dim", type=int, default=192)
    parser.add_argument("--conv-blocks", type=int, default=6)
    parser.add_argument("--attn-blocks", type=int, default=2)
    parser.add_argument("--critic-dim", type=int, default=160)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        device = torch.device("cuda")
        use_bf16 = True
    else:
        device = torch.device("cpu")
        use_bf16 = False

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_log_path = out_dir / "eval_history.log"
    writer = SummaryWriter(log_dir=args.log_dir)

    model_cfg = {
        "schema_version": FEATURE_SCHEMA_VERSION,
        "dim": args.dim,
        "conv_blocks": args.conv_blocks,
        "attn_blocks": args.attn_blocks,
        "critic_dim": args.critic_dim,
    }

    init_ckpt = None
    if args.init_ckpt and os.path.isfile(args.init_ckpt):
        init_ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        if "model_cfg" in init_ckpt:
            model_cfg.update(init_ckpt["model_cfg"])

    resume_ckpt = None
    if args.resume and os.path.isfile(args.resume):
        resume_ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        if "model_cfg" in resume_ckpt:
            model_cfg.update(resume_ckpt["model_cfg"])
    # Always stamp current code schema_version (e.g. 2) after loading older v1 checkpoints.
    model_cfg["schema_version"] = FEATURE_SCHEMA_VERSION

    if args.kl_profile in ("v5-dual", "v5-dual-free"):
        if not args.resume and not (args.init_ckpt and os.path.isfile(args.init_ckpt)):
            raise FileNotFoundError(f"{args.kl_profile} requires existing --init-ckpt, got: {args.init_ckpt!r}")
        if not (args.ref_ckpt and os.path.isfile(args.ref_ckpt)):
            raise FileNotFoundError(f"{args.kl_profile} requires existing --ref-ckpt (E3/E2 anchor), got: {args.ref_ckpt!r}")
        if not (args.v8_student_ckpt and os.path.isfile(args.v8_student_ckpt)):
            raise FileNotFoundError(f"{args.kl_profile} requires existing --v8-student-ckpt (incumbent v4 teacher), got: {args.v8_student_ckpt!r}")
        if os.path.abspath(args.ref_ckpt) == os.path.abspath(args.v8_student_ckpt):
            raise ValueError(f"{args.kl_profile} requires distinct --ref-ckpt and --v8-student-ckpt, both are {args.ref_ckpt!r}")

    ref_src = args.ref_ckpt if (args.ref_ckpt and os.path.isfile(args.ref_ckpt)) else args.init_ckpt
    ref_ckpt = torch.load(ref_src, map_location="cpu", weights_only=False) if (ref_src and os.path.isfile(ref_src)) else None
    v8s_src = args.v8_student_ckpt if (args.v8_student_ckpt and os.path.isfile(args.v8_student_ckpt)) else ref_src
    v8s_ckpt = torch.load(v8s_src, map_location="cpu", weights_only=False) if (v8s_src and os.path.isfile(v8s_src)) else None
    use_v5_live = bool(args.live_v5_dir and os.path.isdir(args.live_v5_dir))
    use_v2_league = bool(args.live_top_ckpt and os.path.isfile(args.live_top_ckpt))
    use_v3_league = bool(use_v2_league and args.live_ctrl_ckpt and os.path.isfile(args.live_ctrl_ckpt))
    live_top_ckpt = torch.load(args.live_top_ckpt, map_location="cpu", weights_only=False) if use_v2_league else None
    live_ctrl_ckpt = torch.load(args.live_ctrl_ckpt, map_location="cpu", weights_only=False) if use_v3_league else None

    def make_actor() -> HangzhouActor:
        return HangzhouActor(
            dim=int(model_cfg["dim"]),
            num_conv_blocks=int(model_cfg["conv_blocks"]),
            num_attn_blocks=int(model_cfg["attn_blocks"]),
        ).to(device)

    actor = make_actor()
    actor_ema = make_actor()
    critic = OracleCritic(dim=int(model_cfg["critic_dim"])).to(device)
    ref_actor = make_actor()
    v8_student = make_actor()
    hist_a = make_actor()
    hist_b = make_actor()
    live_top_opp = make_actor() if use_v2_league else None
    live_ctrl_opp = make_actor() if use_v3_league else None
    live_v5_specs: Dict[str, HangzhouActor] = {}
    if use_v5_live:
        for spec_name in ("ajin", "fan", "control", "youmiya", "field"):
            sp = Path(args.live_v5_dir) / spec_name / "live_top_opp.pt"
            if not sp.is_file():
                raise FileNotFoundError(f"missing LiveV5 specialist checkpoint: {sp}")
            sck = torch.load(sp, map_location="cpu", weights_only=False)
            net_s = make_actor()
            load_actor_compat(net_s, sck["actor"])
            net_s.eval()
            for p in net_s.parameters():
                p.requires_grad_(False)
            live_v5_specs[spec_name] = net_s
        print(f"[ppo] loaded 5 LiveV5 BC specialists from {args.live_v5_dir}: {list(live_v5_specs.keys())}", flush=True)

    start_iter = 1
    total_learner_steps = 0
    best_eval_diff = -1e9

    if resume_ckpt is not None:
        load_actor_compat(actor, resume_ckpt["actor"])
        if "actor_ema" in resume_ckpt:
            load_actor_compat(actor_ema, resume_ckpt["actor_ema"])
        else:
            actor_ema.load_state_dict(actor.state_dict())
        if not args.reset_critic and "critic" in resume_ckpt:
            load_critic_compat(critic, resume_ckpt["critic"])
        start_iter = int(resume_ckpt.get("iter", 0)) + 1
        total_learner_steps = int(resume_ckpt.get("total_learner_steps", 0))
        if "best_eval" in resume_ckpt and isinstance(resume_ckpt["best_eval"], dict):
            best_eval_diff = float(resume_ckpt["best_eval"].get("paired_diff", -1e9))
        elif "best_eval_diff" in resume_ckpt:
            best_eval_diff = float(resume_ckpt["best_eval_diff"])
        print(f"[ppo] resumed from {args.resume} at iter {start_iter} (steps={total_learner_steps:,} best_diff={best_eval_diff:+.3f} reset_critic={args.reset_critic})", flush=True)
    elif init_ckpt is not None:
        init_sd = init_ckpt["actor_ema"] if (args.init_use_ema and "actor_ema" in init_ckpt) else init_ckpt["actor"]
        load_actor_compat(actor, init_sd)
        load_actor_compat(actor_ema, init_sd)
        if "critic" in init_ckpt and not args.reset_critic:
            load_critic_compat(critic, init_ckpt["critic"])
        print(f"[ppo] warm-started from {args.init_ckpt} (schema=v{FEATURE_SCHEMA_VERSION} use_ema={args.init_use_ema} reset_critic={args.reset_critic})", flush=True)
    else:
        actor_ema.load_state_dict(actor.state_dict())

    # Set reference KL anchor & slot-1 / live-top opponents separately
    if ref_ckpt is not None:
        ref_sd = ref_ckpt["actor_ema"] if (args.init_use_ema and "actor_ema" in ref_ckpt) else ref_ckpt["actor"]
    else:
        ref_sd = actor.state_dict()
    if v8s_ckpt is not None:
        v8s_sd = v8s_ckpt["actor_ema"] if (args.v8_student_use_ema and "actor_ema" in v8s_ckpt) else v8s_ckpt["actor"]
    else:
        v8s_sd = ref_sd
    load_actor_compat(ref_actor, ref_sd)
    load_actor_compat(v8_student, v8s_sd)
    hist_a.load_state_dict(actor_ema.state_dict())
    hist_b.load_state_dict(v8_student.state_dict())
    frozen_nets = [actor_ema, ref_actor, v8_student, hist_a, hist_b]
    if live_top_opp is not None and live_top_ckpt is not None:
        load_actor_compat(live_top_opp, live_top_ckpt["actor"])
        frozen_nets.append(live_top_opp)
        print(f"[ppo] loaded LiveTop/Fan opponent (SlotLiveTop=5) from {args.live_top_ckpt} (gang_kl={args.gang_live_kl_start}, fan_kl={args.fan_live_kl_start} -> 0 @ iter {args.gang_live_kl_end_iter}, tail_alpha={args.tail_risk_alpha})", flush=True)
    if live_ctrl_opp is not None and live_ctrl_ckpt is not None:
        load_actor_compat(live_ctrl_opp, live_ctrl_ckpt["actor"])
        frozen_nets.append(live_ctrl_opp)
        print(f"[ppo] loaded LiveCtrl opponent (SlotLiveCtrl=6) from {args.live_ctrl_ckpt} -> activating V3 60%-1v3 heterogeneous league!", flush=True)
    for frozen in frozen_nets:
        frozen.eval()
        for p in frozen.parameters():
            p.requires_grad_(False)

    pool = SnapshotPool(max_size=16)
    if v8s_ckpt is not None:
        pool.add(v8_student)
    if ref_ckpt is not None and ref_src != v8s_src:
        pool.add(ref_actor)
    pool.add(actor)
    cur_hist_a_idx = len(pool.states) - 1
    cur_hist_b_idx = 0

    if args.freeze_eff_beta:
        with torch.no_grad():
            actor.eff_beta_sh2.zero_()
            actor.eff_beta_sh3.zero_()
            actor_ema.eff_beta_sh2.zero_()
            actor_ema.eff_beta_sh3.zero_()
        actor.eff_beta_sh2.requires_grad_(False)
        actor.eff_beta_sh3.requires_grad_(False)

    adapter_lr = args.adapter_lr if args.adapter_lr > 0 else args.actor_lr
    shortcut_lr = args.shortcut_lr if args.shortcut_lr > 0 else args.actor_lr
    if args.adapter_lr > 0 or args.shortcut_lr > 0:
        actor_pgroups = actor.param_groups_v5(args.actor_lr, adapter_lr, shortcut_lr, weight_decay=1e-4)
    else:
        actor_pgroups = [{"name": "all", "params": list(actor.parameters()), "lr": args.actor_lr, "base_lr": args.actor_lr, "weight_decay": 1e-4}]
    actor_opt = torch.optim.AdamW(actor_pgroups, eps=1e-5)
    critic_opt = torch.optim.AdamW(critic.parameters(), lr=args.critic_lr, eps=1e-5, weight_decay=1e-4)
    if resume_ckpt is not None and "actor_opt" in resume_ckpt and "critic_opt" in resume_ckpt:
        if len(resume_ckpt["actor_opt"].get("param_groups", [])) == len(actor_opt.param_groups):
            actor_opt.load_state_dict(resume_ckpt["actor_opt"])
        critic_opt.load_state_dict(resume_ckpt["critic_opt"])
        # Always honor explicit CLI LR overrides on resume while preserving per-group ratios!
        for pg in actor_opt.param_groups:
            nm = pg.get("name", "all")
            if nm == "adapter":
                pg["base_lr"] = adapter_lr
                pg["lr"] = adapter_lr
            elif nm == "shortcut":
                pg["base_lr"] = shortcut_lr
                pg["lr"] = shortcut_lr
            else:
                pg["base_lr"] = args.actor_lr
                pg["lr"] = args.actor_lr
        for pg in critic_opt.param_groups:
            pg["lr"] = args.critic_lr

    print(
        f"[ppo] device={device} bf16={use_bf16} envs={args.envs} steps={args.rollout_steps} "
        f"actor={count_parameters(actor):,} critic={count_parameters(critic):,} "
        f"lr=(base={args.actor_lr:.1e},adp={adapter_lr:.1e},sh={shortcut_lr:.1e},cr={args.critic_lr:.1e}) "
        f"kl_profile={args.kl_profile} kl=({args.kl_start}->{args.kl_end}) "
        f"ent=({args.ent_draw}->{args.ent_draw_end},{args.ent_resp}->{args.ent_resp_end}) "
        f"eff_beta=({actor.eff_beta_sh2.item():.2f},{actor.eff_beta_sh3.item():.2f})",
        flush=True,
    )

    if args.kl_profile in ("v5-dual", "v5-dual-free"):
        print(
            f"[ppo] {args.kl_profile} teachers verified: eff_ref={ref_src} (ema={'actor_ema' in ref_ckpt and args.init_use_ema}) "
            f"| v4_incumbent={v8s_src} (ema={'actor_ema' in v8s_ckpt and args.v8_student_use_ema}) "
            f"| cat_reweight={args.cat_reweight}",
            flush=True,
        )

    env_cmd = [
        str(Path(args.rlenv_bin).resolve()),
        "-envs", str(args.envs),
        "-workers", str(args.workers),
        "-seed", str(args.env_seed),
    ]
    league_mode = args.league.strip().lower()
    if not league_mode:
        if use_v5_live:
            league_mode = "v5"
        elif use_v3_league and args.complete_match:
            league_mode = "v4"
        elif use_v3_league:
            league_mode = "v3"
        elif use_v2_league:
            league_mode = "v2"
        else:
            league_mode = "v1"
    if args.pure_selfplay:
        env_cmd.append("-pure-selfplay")
    else:
        env_cmd.extend(["-league", league_mode])
    if args.complete_match:
        env_cmd.append("-complete-match")
    if args.ycbk:
        env_cmd.append("-ycbk")

    env_client = VecEnvClient(env_cmd)
    views = env_client.reset()

    n_envs = args.envs
    max_cap = n_envs * max(args.rollout_steps, 180 if args.complete_match else args.rollout_steps)
    buf_tile = np.empty((max_cap, TILE_CHANNELS, NUM_TILES), dtype=np.float32)
    buf_seq = np.empty((max_cap, SEQ_SEATS, SEQ_LEN), dtype=np.int32)
    buf_glob = np.empty((max_cap, GLOBAL_DIM), dtype=np.float32)
    buf_mask = np.empty((max_cap, NUM_ACTIONS), dtype=np.uint8)
    buf_otile = np.empty((max_cap, ORACLE_TILE_CHANNELS, NUM_TILES), dtype=np.float32)
    buf_oglob = np.empty((max_cap, ORACLE_GLOBAL_DIM), dtype=np.float32)
    buf_act = np.empty(max_cap, dtype=np.int64)
    buf_logp = np.empty(max_cap, dtype=np.float32)
    buf_cat = np.empty(max_cap, dtype=np.int32)

    def ensure_buf_cap(need: int) -> None:
        nonlocal max_cap, buf_tile, buf_seq, buf_glob, buf_mask, buf_otile, buf_oglob, buf_act, buf_logp, buf_cat
        if need <= max_cap:
            return
        new_cap = max(need + n_envs * 64, int(max_cap * 1.5))
        buf_tile = np.resize(buf_tile, (new_cap, TILE_CHANNELS, NUM_TILES))
        buf_seq = np.resize(buf_seq, (new_cap, SEQ_SEATS, SEQ_LEN))
        buf_glob = np.resize(buf_glob, (new_cap, GLOBAL_DIM))
        buf_mask = np.resize(buf_mask, (new_cap, NUM_ACTIONS))
        buf_otile = np.resize(buf_otile, (new_cap, ORACLE_TILE_CHANNELS, NUM_TILES))
        buf_oglob = np.resize(buf_oglob, (new_cap, ORACLE_GLOBAL_DIM))
        buf_act = np.resize(buf_act, (new_cap,))
        buf_logp = np.resize(buf_logp, (new_cap,))
        buf_cat = np.resize(buf_cat, (new_cap,))
        max_cap = new_cap

    if league_mode == "v5":
        cat_names = {
            0: "selfplay", 1: "histA", 2: "histB", 3: "real_v8", 4: "nat3_sy8",
            5: "v4_2v2", 6: "live3_1v3", 7: "live1_nat2", 8: "live2_v4", 9: "live2_ema",
        }
    elif league_mode == "v4":
        cat_names = {0: "selfplay", 1: "histA", 2: "histB", 3: "real_v8", 4: "archetypes", 6: "live_1v3_v3", 7: "live_1v3_ema", 8: "live_1v3_mix"}
    elif league_mode == "v3":
        cat_names = {0: "selfplay", 1: "hist", 3: "real_v8", 4: "archetypes", 6: "live_1v3_top", 7: "live_1v3_mix"}
    elif league_mode == "v2":
        cat_names = {0: "selfplay", 1: "hist", 2: "rl_v1", 3: "real_v8", 4: "archetypes", 5: "live_top"}
    else:
        cat_names = {0: "selfplay", 1: "hist", 2: "v8_student", 3: "real_v8", 4: "archetypes"}

    # Compute exact env-table share per category directly from reset views for --cat-reweight
    env_cats_init = views["category"].copy()
    cat_target_share: Dict[int, float] = {}
    for c in cat_names:
        cnt = int(np.sum(env_cats_init == c))
        if cnt > 0:
            cat_target_share[c] = float(cnt) / float(n_envs)

    cat_scores: Dict[int, deque] = {c: deque(maxlen=250) for c in cat_names}
    live_v5_cycle = [
        ("ajin", "fan", "control"),
        ("ajin", "fan", "control"),
        ("ajin", "youmiya", "field"),
        ("fan", "control", "field"),
        ("control", "youmiya", "fan"),
    ]
    slot_nets = [(0, actor), (1, v8_student), (2, hist_a), (3, hist_b), (4, actor_ema)]
    if use_v5_live:
        t0_tri = live_v5_cycle[0]
        slot_nets.extend([(5, live_v5_specs[t0_tri[0]]), (6, live_v5_specs[t0_tri[1]]), (7, live_v5_specs[t0_tri[2]])])
    else:
        if live_top_opp is not None:
            slot_nets.append((5, live_top_opp))
        if live_ctrl_opp is not None:
            slot_nets.append((6, live_ctrl_opp))

    # Lagged empirical Dealer continuation model (estimated STRICTLY from completed PRIOR rollouts!):
    #   d = EV(dealer) - EV(non_dealer)   [normalized by 24*base]
    #   rho = P(dealer retains) - P(non_dealer becomes dealer)
    #   D_0 = 0;  D_k = d + gamma_cont * rho * D_{k-1}
    ema_dealer_edge = 1.15 / 24.0
    ema_dealer_rho = 0.032
    ent_draw_end = args.ent_draw if args.ent_draw_end < 0 else args.ent_draw_end
    ent_resp_end = args.ent_resp if args.ent_resp_end < 0 else args.ent_resp_end
    mathbench_path = Path(args.mathbench_bin).resolve()

    def build_dealer_potentials(d_val: float, rho_val: float, gamma_c: float) -> np.ndarray:
        pot = np.zeros(9, dtype=np.float64)
        d_cl = max(0.0, min(0.30, d_val))
        r_cl = max(-0.20, min(0.50, rho_val))
        for k in range(1, 9):
            pot[k] = d_cl + gamma_c * r_cl * pot[k - 1]
        return pot

    try:
        for it in range(start_iter, args.iterations + 1):
            t_roll = time.perf_counter()
            actor.eval()
            critic.eval()

            if args.complete_match and it > start_iter:
                views = env_client.reset()

            # Cycle active 3 LiveV5 specialist slots across rollouts cleanly.
            if use_v5_live:
                tri = live_v5_cycle[(it - 1) % len(live_v5_cycle)]
                slot_nets = [
                    (0, actor), (1, v8_student), (2, hist_a), (3, hist_b), (4, actor_ema),
                    (5, live_v5_specs[tri[0]]), (6, live_v5_specs[tri[1]]), (7, live_v5_specs[tri[2]]),
                ]

            # Freeze lagged dealer continuation table for the entire rollout (ZERO current-round leakage!)
            dealer_pot = build_dealer_potentials(ema_dealer_edge, ema_dealer_rho, args.gamma_cont)
            roll_d_sum = 0.0
            roll_d_cnt = 0
            roll_dlr_ret = 0
            roll_non_win = 0
            roll_steps_done = 0
            roll_round_events = 0
            roll_match_ends = 0

            n_buf = 0
            # active_trajs[env][seat] stores current in-progress trajectory
            active_trajs: List[List[List[StepEntry]]] = [[[] for _ in range(4)] for _ in range(n_envs)]
            finished_trajs: List[Tuple[List[StepEntry], float, float]] = []
            actions_np = np.zeros(n_envs, dtype=np.int32)
            has_events = "event_count" in views and "env_active" in views

            def process_step_events(cur_views) -> None:
                nonlocal roll_d_sum, roll_d_cnt, roll_dlr_ret, roll_non_win, roll_round_events, roll_match_ends
                m_done = cur_views["match_done"]
                m_scores = cur_views["match_scores"]
                l_seats = cur_views["learner_seats"]
                cats = cur_views["category"]
                ev_cnts = cur_views["event_count"]
                ev_rnos = cur_views["event_round_no"]
                ev_dlrs = cur_views["event_dealer_before"]
                ev_next = cur_views["event_next_dealer"]
                ev_mend = cur_views["event_match_end"]
                ev_deltas = cur_views["event_delta"]

                ended_envs = np.nonzero((ev_cnts > 0) | (m_done > 0))[0]
                for env_i in ended_envs:
                    ec = int(ev_cnts[env_i])
                    roll_round_events += ec
                    for k_ev in range(ec):
                        r_ev = int(ev_rnos[env_i, k_ev])
                        d_bef = int(ev_dlrs[env_i, k_ev])
                        d_nxt = int(ev_next[env_i, k_ev])
                        m_ev = int(ev_mend[env_i, k_ev]) > 0
                        d_vec = ev_deltas[env_i, k_ev]

                        dlr_d = float(d_vec[d_bef])
                        non_d = float((float(d_vec.sum()) - dlr_d) / 3.0)
                        roll_d_sum += (dlr_d - non_d)
                        roll_d_cnt += 1
                        if d_nxt == d_bef:
                            roll_dlr_ret += 1
                        else:
                            roll_non_win += 1

                        rb_bonus = np.zeros(4, dtype=np.float32)
                        if args.use_rb_round and not m_ev and 1 <= r_ev < 8:
                            pot = float(dealer_pot[8 - r_ev])
                            rb_bonus[:] = -0.25 * pot
                            rb_bonus[d_nxt] += pot

                        for s in range(4):
                            if l_seats[env_i, s] == 0:
                                continue
                            traj = active_trajs[env_i][s]
                            if not traj:
                                continue
                            if args.use_rb_round:
                                if traj[-1].round_no == r_ev:
                                    rd_val = float(d_vec[s])
                                    if args.tail_risk_alpha > 0.0 and rd_val < -0.5:
                                        excess = -rd_val - 0.5
                                        rd_val -= args.tail_risk_alpha * excess * excess
                                    traj[-1].reward += rd_val + float(rb_bonus[s])
                                    traj[-1].round_end = True
                                    traj[-1].match_end = m_ev
                                    finished_trajs.append((traj, 0.0, 0.0))
                                    active_trajs[env_i][s] = []
                            else:
                                if traj[-1].round_no == r_ev:
                                    rd_val = float(d_vec[s])
                                    if args.tail_risk_alpha > 0.0 and rd_val < -0.5:
                                        excess = -rd_val - 0.5
                                        rd_val -= args.tail_risk_alpha * excess * excess
                                    traj[-1].reward += rd_val
                                    traj[-1].round_end = True
                                if m_ev:
                                    traj[-1].match_end = True
                                    finished_trajs.append((traj, 0.0, 0.0))
                                    active_trajs[env_i][s] = []

                    if int(m_done[env_i]) > 0:
                        roll_match_ends += 1
                        for s in range(4):
                            if active_trajs[env_i][s]:
                                active_trajs[env_i][s][-1].match_end = True
                                finished_trajs.append((active_trajs[env_i][s], 0.0, 0.0))
                                active_trajs[env_i][s] = []
                        cat = int(cats[env_i])
                        ls = l_seats[env_i] > 0
                        if ls.any():
                            avg_l_score = float(m_scores[env_i, ls].mean())
                            if cat in cat_scores:
                                cat_scores[cat].append(avg_l_score)
                            won = 1.0 if avg_l_score > 0 else (0.5 if avg_l_score == 0 else 0.0)
                            if league_mode in ("v4", "v5"):
                                if cat == 1:
                                    pool.update_winrate(cur_hist_a_idx, won)
                                elif cat == 2:
                                    pool.update_winrate(cur_hist_b_idx, won)
                            elif cat == 1:
                                pool.update_winrate(cur_hist_a_idx, won)
                                pool.update_winrate(cur_hist_b_idx, won)

            # Capture any rare native-only round endings occurring during ResetAll!
            if has_events:
                process_step_events(views)

            with torch.no_grad():
                step_limit = 6000 if args.complete_match else args.rollout_steps
                for _ in range(step_limit):
                    if args.complete_match and has_events:
                        active_mask = views["env_active"] > 0
                        if not active_mask.any():
                            break
                    else:
                        active_mask = np.ones(n_envs, dtype=bool)
                    roll_steps_done += 1

                    slots = views["policy_slot"]
                    active_seats = views["active_seat"]
                    round_nos = views["round_no"]
                    cats_cur = views["category"]

                    for slot_id, net in slot_nets:
                        idxs = np.nonzero(active_mask & (slots == slot_id))[0]
                        if idxs.size == 0:
                            continue
                        t_tile = torch.from_numpy(views["tile"][idxs].copy()).to(device, non_blocking=True)
                        t_seq = torch.from_numpy(views["seq"][idxs].copy()).to(device, non_blocking=True)
                        t_glob = torch.from_numpy(views["glob"][idxs].copy()).to(device, non_blocking=True)
                        t_mask = torch.from_numpy(views["mask"][idxs].copy()).to(device, non_blocking=True)

                        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                            logits = net.policy_logits(t_tile, t_seq, t_glob, t_mask)

                        logits_f = logits.float()
                        if slot_id == 0:
                            dist = Categorical(logits=logits_f)
                            act_t = dist.sample()
                            act_cpu = act_t.cpu().numpy().astype(np.int32)
                            actions_np[idxs] = act_cpu
                        else:
                            if args.opp_argmax:
                                act_cpu = logits_f.argmax(dim=-1).cpu().numpy().astype(np.int32)
                            else:
                                act_cpu = Categorical(logits=logits_f / max(args.opp_temp, 0.05)).sample().cpu().numpy().astype(np.int32)
                            actions_np[idxs] = act_cpu

                        if slot_id == 0:
                            logp_cpu = dist.log_prob(act_t).cpu().numpy()
                            t_otile = torch.from_numpy(views["o_tile"][idxs].copy()).to(device, non_blocking=True)
                            t_oglob = torch.from_numpy(views["o_glob"][idxs].copy()).to(device, non_blocking=True)
                            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                                vr_t, vm_t = critic.predict_values(t_tile, t_seq, t_glob, t_otile, t_oglob)
                            vr_cpu = vr_t.float().cpu().numpy()
                            vm_cpu = vm_t.float().cpu().numpy()

                            k = idxs.size
                            ensure_buf_cap(n_buf + k)
                            sl = slice(n_buf, n_buf + k)
                            buf_tile[sl] = views["tile"][idxs]
                            buf_seq[sl] = views["seq"][idxs]
                            buf_glob[sl] = views["glob"][idxs]
                            buf_mask[sl] = views["mask"][idxs]
                            buf_otile[sl] = views["o_tile"][idxs]
                            buf_oglob[sl] = views["o_glob"][idxs]
                            buf_act[sl] = act_cpu
                            buf_logp[sl] = logp_cpu
                            buf_cat[sl] = cats_cur[idxs]

                            for j, env_i in enumerate(idxs):
                                seat = int(active_seats[env_i])
                                active_trajs[env_i][seat].append(
                                    StepEntry(
                                        buf_idx=n_buf + j,
                                        round_no=int(round_nos[env_i]),
                                        v_match=float(vm_cpu[j]),
                                        v_round=float(vr_cpu[j]),
                                    )
                                )
                            n_buf += k

                    # Record current dealer seat per env BEFORE stepping (fallback when event ring unavailable)
                    rel_dlr_before = np.argmax(views["glob"][:, 4:8], axis=1)
                    dlr_before = (active_seats + rel_dlr_before) & 3

                    views = env_client.step(actions_np)

                    r_done = views["round_done"]
                    m_done = views["match_done"]
                    m_scores = views["match_scores"]
                    l_seats = views["learner_seats"]
                    cats = views["category"]

                    if has_events:
                        process_step_events(views)
                    else:
                        # Legacy fallback when running an older rlenv without event ring
                        r_delta = views["round_delta"]
                        ended_envs = np.nonzero((r_done > 0) | (m_done > 0))[0]
                        for env_i in ended_envs:
                            rd_flag = int(r_done[env_i]) > 0
                            md_flag = int(m_done[env_i]) > 0
                            rb_bonus = np.zeros(4, dtype=np.float32)
                            if rd_flag:
                                dlr_s = int(dlr_before[env_i])
                                if int(r_done[env_i]) == 1:
                                    dlr_d = float(r_delta[env_i, dlr_s])
                                    non_d = float((r_delta[env_i].sum() - dlr_d) / 3.0)
                                    roll_d_sum += (dlr_d - non_d)
                                    roll_d_cnt += 1
                                if args.use_rb_round and not md_flag:
                                    max_d = float(r_delta[env_i].max())
                                    next_dlr = int(np.argmax(r_delta[env_i])) if max_d > 1e-6 else dlr_s
                                    pot = float(dealer_pot[4])
                                    rb_bonus[:] = -0.25 * pot
                                    rb_bonus[next_dlr] += pot
                            for s in range(4):
                                if l_seats[env_i, s] == 0:
                                    continue
                                traj = active_trajs[env_i][s]
                                if traj:
                                    if rd_flag:
                                        rd_val = float(r_delta[env_i, s])
                                        if args.tail_risk_alpha > 0.0 and rd_val < -0.5:
                                            excess = -rd_val - 0.5
                                            rd_val -= args.tail_risk_alpha * excess * excess
                                        traj[-1].reward += rd_val + float(rb_bonus[s])
                                        traj[-1].round_end = True
                                    if md_flag:
                                        traj[-1].match_end = True
                                        finished_trajs.append((traj, 0.0, 0.0))
                                        active_trajs[env_i][s] = []
                            if md_flag:
                                cat = int(cats[env_i])
                                ls = l_seats[env_i] > 0
                                if ls.any():
                                    avg_l_score = float(m_scores[env_i, ls].mean())
                                    if cat in cat_scores:
                                        cat_scores[cat].append(avg_l_score)
                                    if cat == 1:
                                        won = 1.0 if avg_l_score > 0 else (0.5 if avg_l_score == 0 else 0.0)
                                        pool.update_winrate(cur_hist_a_idx, won)
                                        pool.update_winrate(cur_hist_b_idx, won)

                # Update lagged dealer continuation parameters AFTER rollout completes (used on NEXT iter!)
                if roll_d_cnt > 0:
                    batch_d = roll_d_sum / float(roll_d_cnt)
                    ema_dealer_edge = 0.90 * ema_dealer_edge + 0.10 * batch_d
                    if roll_dlr_ret + roll_non_win > 0:
                        tot_r = float(roll_dlr_ret + roll_non_win)
                        p_ret = float(roll_dlr_ret) / tot_r
                        p_non = (float(roll_non_win) / tot_r) / 3.0
                        ema_dealer_rho = 0.90 * ema_dealer_rho + 0.10 * (p_ret - p_non)

                # Bootstrap unfinished trajectories ONLY when NOT in complete-match mode!
                if not args.complete_match:
                    slots_end = views["policy_slot"]
                    active_end = views["active_seat"]
                    end_learner_envs = np.nonzero(slots_end == 0)[0]
                    end_vm = {}
                    end_vr = {}
                    if end_learner_envs.size > 0:
                        t_tile = torch.from_numpy(views["tile"][end_learner_envs].copy()).to(device)
                        t_seq = torch.from_numpy(views["seq"][end_learner_envs].copy()).to(device)
                        t_glob = torch.from_numpy(views["glob"][end_learner_envs].copy()).to(device)
                        t_otile = torch.from_numpy(views["o_tile"][end_learner_envs].copy()).to(device)
                        t_oglob = torch.from_numpy(views["o_glob"][end_learner_envs].copy()).to(device)
                        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                            vr_e, vm_e = critic.predict_values(t_tile, t_seq, t_glob, t_otile, t_oglob)
                        vr_ec = vr_e.float().cpu().numpy()
                        vm_ec = vm_e.float().cpu().numpy()
                        for j, env_i in enumerate(end_learner_envs):
                            end_vm[(int(env_i), int(active_end[env_i]))] = float(vm_ec[j])
                            end_vr[(int(env_i), int(active_end[env_i]))] = float(vr_ec[j])

                    for env_i in range(n_envs):
                        for s in range(4):
                            traj = active_trajs[env_i][s]
                            if traj:
                                bm = end_vm.get((env_i, s), traj[-1].v_match)
                                br = end_vr.get((env_i, s), traj[-1].v_round)
                                finished_trajs.append((traj, bm, br))

            if args.complete_match and has_events:
                if (views["env_active"] > 0).any():
                    raise RuntimeError(f"complete-match failed to drain all {n_envs} envs within {step_limit} steps")
                if roll_round_events != n_envs * 8 or roll_match_ends != n_envs:
                    raise RuntimeError(
                        f"lossless accounting failed: round_events={roll_round_events} (want {n_envs * 8}), "
                        f"match_ends={roll_match_ends} (want {n_envs})"
                    )
                assigned_steps = sum(len(tr) for tr, _, _ in finished_trajs)
                if assigned_steps != n_buf:
                    raise RuntimeError(
                        f"trajectory assignment mismatch: assigned={assigned_steps} != n_buf={n_buf}"
                    )

            t_roll_s = max(time.perf_counter() - t_roll, 1e-6)
            total_learner_steps += n_buf

            adv_np, ret_match_np, ret_round_np, val_match_np, val_round_np = compute_gae_for_trajs(
                finished_trajs, n_buf, args.gamma_round, args.gae_lambda, use_rb_round=args.use_rb_round
            )
            ev_m = explained_variance(val_match_np, ret_match_np)
            ev_r = explained_variance(val_round_np, ret_round_np)

            # Exclude forced single-action frames (mask.sum <= 1) from advantage normalization & actor PG/entropy!
            non_forced = buf_mask[:n_buf].sum(axis=1) > 1
            pg_weight_np = non_forced.astype(np.float32)
            if args.cat_reweight and non_forced.any() and cat_target_share:
                nf_cats = buf_cat[:n_buf][non_forced]
                tot_nf = float(nf_cats.size)
                for c, t_share in cat_target_share.items():
                    c_mask = (buf_cat[:n_buf] == c) & non_forced
                    c_cnt = int(c_mask.sum())
                    if c_cnt > 0:
                        emp_share = float(c_cnt) / tot_nf
                        w_c = float(np.clip(t_share / max(emp_share, 1e-6), 0.5, 2.0))
                        pg_weight_np[c_mask] = w_c

            # Normalize advantages with the EXACT same effective category weights used in loss_pg!
            w_tot = float(pg_weight_np.sum())
            if w_tot > 1e-6:
                adv_mean = float(np.sum(adv_np * pg_weight_np) / w_tot)
                adv_var = float(np.sum(((adv_np - adv_mean) ** 2) * pg_weight_np) / w_tot)
                adv_std = float(np.sqrt(max(adv_var, 1e-12)))
            else:
                adv_mean = float(np.mean(adv_np))
                adv_std = float(np.std(adv_np))
            adv_norm = (adv_np - adv_mean) / max(adv_std, 1e-6)

            frac = min(1.0, float(max(0, it - args.critic_warmup)) / max(1.0, float(max(1, args.iterations - args.critic_warmup))))
            cos_w = 0.5 * (1.0 + np.cos(np.pi * frac))
            kl_coef = args.kl_end + (args.kl_start - args.kl_end) * cos_w
            lr_end_ratio = args.actor_lr_end / max(args.actor_lr, 1e-12)
            lr_mult = lr_end_ratio + (1.0 - lr_end_ratio) * cos_w
            cur_ent_draw = ent_draw_end + (args.ent_draw - ent_draw_end) * cos_w
            cur_ent_resp = ent_resp_end + (args.ent_resp - ent_resp_end) * cos_w
            for pg in actor_opt.param_groups:
                pg["lr"] = pg["base_lr"] * lr_mult
            update_actor = it > args.critic_warmup
            gang_live_kl_coef = 0.0
            fan_live_kl_coef = 0.0
            if it > args.critic_warmup and it <= args.gang_live_kl_end_iter:
                span = max(1, args.gang_live_kl_end_iter - args.critic_warmup)
                decay = max(0.0, 1.0 - float(it - args.critic_warmup) / float(span))
                if (live_ctrl_opp is not None or live_top_opp is not None) and args.gang_live_kl_start > 0.0:
                    gang_live_kl_coef = args.gang_live_kl_start * decay
                if live_top_opp is not None and args.fan_live_kl_start > 0.0:
                    fan_live_kl_coef = args.fan_live_kl_start * decay

            # --- Upload rollout tensors to RTX 5080 VRAM ONCE for all PPO epochs (~3x faster opt!) ---
            t_opt = time.perf_counter()
            g_tile = torch.from_numpy(buf_tile[:n_buf]).to(device, non_blocking=True)
            g_seq = torch.from_numpy(buf_seq[:n_buf]).to(device, non_blocking=True)
            g_glob = torch.from_numpy(buf_glob[:n_buf]).to(device, non_blocking=True)
            g_mask = torch.from_numpy(buf_mask[:n_buf]).to(device, non_blocking=True)
            g_otile = torch.from_numpy(buf_otile[:n_buf]).to(device, non_blocking=True)
            g_oglob = torch.from_numpy(buf_oglob[:n_buf]).to(device, non_blocking=True)
            g_act = torch.from_numpy(buf_act[:n_buf]).to(device, non_blocking=True)
            g_old_lp = torch.from_numpy(buf_logp[:n_buf]).to(device, non_blocking=True)
            g_adv = torch.from_numpy(adv_norm).to(device, non_blocking=True)
            g_pgw = torch.from_numpy(pg_weight_np).to(device, non_blocking=True)
            g_ret_m = torch.from_numpy(ret_match_np).to(device, non_blocking=True)
            g_ret_r = torch.from_numpy(ret_round_np).to(device, non_blocking=True)

            use_v5_dual = args.kl_profile in ("v5-dual", "v5-dual-free")
            use_v5_dual_free = args.kl_profile == "v5-dual-free"
            g_tgt_lp = None
            g_route_cls = None
            dual_e3_pct = 0.0
            dual_e2_pct = 0.0
            dual_c_early = 0.0
            if use_v5_dual and update_actor:
                g_tgt_lp, g_route_cls = compute_v5_dual_target_log_probs(
                    ref_actor, v8_student, g_tile, g_seq, g_glob, g_mask,
                    use_bf16=use_bf16, chunk_size=2048, e2_mix=(not use_v5_dual_free),
                )
                nf_all = g_pgw > 0.0
                nf_cnt = max(1, int(nf_all.sum().item()))
                dual_e3_pct = 100.0 * float(((g_route_cls == CLS_E3) & nf_all).sum().item()) / nf_cnt
                dual_e2_pct = 100.0 * float(((g_route_cls == CLS_E2) & nf_all).sum().item()) / nf_cnt

            actor.train()
            critic.train()
            mb = min(args.minibatch, max(1, n_buf))
            sum_pg, sum_v, sum_kl, sum_aux, sum_ent_d, sum_ent_r, sum_clip = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            d_kl_sum = {"13": 0.0, "mix": 0.0, "v4": 0.0, "hp": 0.0, "dlr": 0.0}
            d_kl_cnt = {"13": 0, "mix": 0, "v4": 0, "hp": 0, "dlr": 0}
            n_updates = 0
            n_actor_updates = 0
            actor_stopped_early = False

            for ep_idx in range(args.ppo_epochs):
                perm = torch.randperm(n_buf, device=device)
                ep_kl_sum = 0.0
                ep_clip_sum = 0.0
                ep_actor_steps = 0
                for start in range(0, n_buf, mb):
                    idx = perm[start : start + mb]
                    if idx.numel() < 32:
                        continue

                    b_tile = g_tile[idx]
                    b_seq = g_seq[idx]
                    b_glob = g_glob[idx]
                    b_mask = g_mask[idx]
                    b_otile = g_otile[idx]
                    b_oglob = g_oglob[idx]
                    b_act = g_act[idx]
                    b_old_lp = g_old_lp[idx]
                    b_adv = g_adv[idx]
                    b_pgw = g_pgw[idx]
                    b_ret_m = g_ret_m[idx]
                    b_ret_r = g_ret_r[idx]

                    # Critic update (pure high-SNR round_head when match_val_weight == 0)
                    critic_opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        r_logits, m_logits = critic(b_tile, b_seq, b_glob, b_otile, b_oglob)
                    loss_v = critic.support.loss(r_logits, b_ret_r)
                    if args.match_val_weight > 0.0:
                        loss_v = loss_v + args.match_val_weight * critic.support.loss(m_logits, b_ret_m)
                    loss_v.backward()
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                    critic_opt.step()
                    sum_v += float(loss_v.item())

                    if update_actor and not actor_stopped_early:
                        actor_opt.zero_grad(set_to_none=True)
                        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                            logits, aux = actor(b_tile, b_seq, b_glob, b_mask)
                            ref_logits = None
                            if not use_v5_dual:
                                with torch.no_grad():
                                    ref_logits = ref_actor.policy_logits(b_tile, b_seq, b_glob, b_mask)
                        logits_f = logits.float()
                        log_probs = masked_log_softmax(logits_f, b_mask) if use_v5_dual else F.log_softmax(logits_f, dim=-1)
                        probs = log_probs.exp()
                        new_lp = log_probs.gather(-1, b_act.unsqueeze(-1)).squeeze(-1)
                        ent = -(probs * log_probs).sum(dim=-1)

                        # Exact zero-variance analytical KL(pi_theta || pi_ref) over legal actions
                        if use_v5_dual:
                            assert g_tgt_lp is not None and g_route_cls is not None
                            b_tgt_lp = g_tgt_lp[idx]
                            b_rcls = g_route_cls[idx]
                            kl_per = masked_kl(log_probs, b_tgt_lp, b_mask)
                        else:
                            assert ref_logits is not None
                            ref_log_probs = F.log_softmax(ref_logits.float(), dim=-1)
                            kl_per = (probs * (log_probs - ref_log_probs)).sum(dim=-1).clamp_min(0.0)
                        valid_nf = b_pgw > 0.0
                        w_sum = b_pgw.sum().clamp_min(1e-6)
                        exact_kl_ref = (kl_per * b_pgw).sum() / w_sum

                        log_ratio = (new_lp - b_old_lp).clamp(-10.0, 10.0)
                        ratio = torch.exp(log_ratio)
                        surr1 = ratio * b_adv
                        surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * b_adv
                        loss_pg = -(torch.min(surr1, surr2) * b_pgw).sum() / w_sum

                        is_draw = (b_glob[:, 0] > 0.5) & valid_nf
                        is_resp = (b_glob[:, 0] <= 0.5) & valid_nf
                        ent_d = ent[is_draw].mean() if is_draw.any() else torch.tensor(0.0, device=device)
                        ent_r = ent[is_resp].mean() if is_resp.any() else torch.tensor(0.0, device=device)
                        loss_ent = -(cur_ent_draw * ent_d + cur_ent_resp * ent_r)

                        loss_aux = compute_aux_belief_loss(aux, b_otile, b_oglob)
                        if args.kl_profile == "v5-selective":
                            # Per-decision-class cosine KL schedule to frozen pi_15 (protecting CanHu/Piao/NT-BuGang
                            # while allowing freer exploration on Sh2/Sh3+ efficiency & post-tenpai/MingGang decisions).
                            g98 = b_glob[:, 98]
                            is_d_raw = b_glob[:, 0] > 0.5
                            is_r_raw = ~is_d_raw
                            is_canhu_piao = is_d_raw & ((b_mask[:, 34] > 0.5) | (b_glob[:, 109] > 0.5))
                            has_nt_bu = is_d_raw & ((b_mask[:, 41:] > 0.5) & (b_tile[:, 95, :33] > 0.5) & (b_tile[:, 73, :33] <= 0.5)).any(dim=-1)
                            has_other_gang = (is_d_raw & (b_mask[:, 41:].sum(dim=-1) > 0.5) & (~has_nt_bu)) | (is_r_raw & (b_mask[:, 40] > 0.5))

                            c_sh3 = 0.003 + (0.012 - 0.003) * cos_w
                            c_sh2 = 0.004 + (0.014 - 0.004) * cos_w
                            c_sh1 = 0.010 + (0.025 - 0.010) * cos_w
                            c_sh0 = 0.014 + (0.035 - 0.014) * cos_w
                            c_resp = 0.008 + (0.025 - 0.008) * cos_w
                            c_ogang = 0.006 + (0.018 - 0.006) * cos_w
                            c_prot = 0.020 + (0.050 - 0.020) * cos_w

                            kl_w = torch.full_like(kl_per, c_sh3)
                            kl_w = torch.where(g98 < 0.39, torch.full_like(kl_w, c_sh2), kl_w)
                            kl_w = torch.where(g98 < 0.27, torch.full_like(kl_w, c_sh1), kl_w)
                            kl_w = torch.where(g98 < 0.10, torch.full_like(kl_w, c_sh0), kl_w)
                            kl_w = torch.where(is_r_raw, torch.full_like(kl_w, c_resp), kl_w)
                            kl_w = torch.where(has_other_gang, torch.full_like(kl_w, c_ogang), kl_w)
                            kl_w = torch.where(has_nt_bu | is_canhu_piao, torch.full_like(kl_w, c_prot), kl_w)
                            kl_term = (kl_per * kl_w * b_pgw).sum() / w_sum
                            loss_actor = loss_pg + loss_ent + kl_term + args.aux_weight * loss_aux
                        elif args.kl_profile == "v5-soup":
                            # Anchor low-SNR early-turn Sh2/Sh3+ efficiency to the Schema-v3 soup (94.6% Sh3+, 90.3% Sh2)
                            # while freeing high-SNR CanHu/Piao/SelfGang/MingGang for pure match-EV PPO optimization!
                            g98 = b_glob[:, 98]
                            is_d_raw = b_glob[:, 0] > 0.5
                            is_r_raw = ~is_d_raw
                            is_canhu_piao = is_d_raw & ((b_mask[:, 34] > 0.5) | (b_glob[:, 109] > 0.5))
                            has_any_gang = (is_d_raw & (b_mask[:, 41:].sum(dim=-1) > 0.5)) | (is_r_raw & (b_mask[:, 40] > 0.5))

                            c_early = 0.010 + (0.028 - 0.010) * cos_w   # Sh2/Sh3+ ordinary discards
                            c_mid = 0.006 + (0.018 - 0.006) * cos_w     # Sh0/Sh1 discards & ordinary Peng/Chi
                            c_free = 0.001 + (0.006 - 0.001) * cos_w    # High-SNR CanHu/Piao/SelfGang/MingGang

                            kl_w = torch.full_like(kl_per, c_early)
                            kl_w = torch.where(g98 < 0.27, torch.full_like(kl_w, c_mid), kl_w)
                            kl_w = torch.where(is_r_raw, torch.full_like(kl_w, c_mid), kl_w)
                            kl_w = torch.where(is_canhu_piao | has_any_gang, torch.full_like(kl_w, c_free), kl_w)
                            kl_term = (kl_per * kl_w * b_pgw).sum() / w_sum
                            loss_actor = loss_pg + loss_ent + kl_term + args.aux_weight * loss_aux
                        elif use_v5_dual:
                            if use_v5_dual_free:
                                kl_w, dual_c_early = v5_dual_free_kl_weights(b_rcls, cos_w, it)
                            else:
                                kl_w = v5_dual_kl_weights(b_rcls, cos_w)
                            kl_term = (kl_per * kl_w * b_pgw).sum() / w_sum
                            loss_actor = loss_pg + loss_ent + kl_term + args.aux_weight * loss_aux
                            with torch.no_grad():
                                for dk, dmk in (
                                    ("13", (b_rcls == CLS_E3) & valid_nf),
                                    ("mix", (b_rcls == CLS_E2) & valid_nf),
                                    ("v4", (b_rcls != CLS_E3) & (b_rcls != CLS_E2) & valid_nf),
                                    ("hp", (b_rcls == CLS_HP) & valid_nf),
                                    ("dlr", (b_rcls == CLS_DLR) & valid_nf),
                                ):
                                    dc = int(dmk.sum().item())
                                    if dc > 0:
                                        d_kl_sum[dk] += float(kl_per[dmk].sum().item())
                                        d_kl_cnt[dk] += dc
                        else:
                            loss_actor = loss_pg + loss_ent + kl_coef * exact_kl_ref + args.aux_weight * loss_aux

                        gang_teacher = live_ctrl_opp if live_ctrl_opp is not None else live_top_opp
                        if gang_live_kl_coef > 0.0 and gang_teacher is not None:
                            has_sg = b_mask[:, 41:].sum(dim=-1) > 0
                            if has_sg.any():
                                with torch.no_grad():
                                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                                        lt_logits = gang_teacher.policy_logits(b_tile[has_sg], b_seq[has_sg], b_glob[has_sg], b_mask[has_sg])
                                lt_lp = F.log_softmax(lt_logits.float(), dim=-1)
                                sg_kl = (probs[has_sg] * (log_probs[has_sg] - lt_lp)).sum(dim=-1).clamp_min(0.0).mean()
                                loss_actor = loss_actor + gang_live_kl_coef * sg_kl

                        if fan_live_kl_coef > 0.0 and live_top_opp is not None:
                            is_j2_draw = is_draw & (b_tile[:, 1, 33] > 0.5)
                            if is_j2_draw.any():
                                with torch.no_grad():
                                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                                        fn_logits = live_top_opp.policy_logits(b_tile[is_j2_draw], b_seq[is_j2_draw], b_glob[is_j2_draw], b_mask[is_j2_draw])
                                fn_lp = F.log_softmax(fn_logits.float(), dim=-1)
                                fn_kl = (probs[is_j2_draw] * (log_probs[is_j2_draw] - fn_lp)).sum(dim=-1).clamp_min(0.0).mean()
                                loss_actor = loss_actor + fan_live_kl_coef * fn_kl

                        loss_actor.backward()
                        torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
                        actor_opt.step()

                        if args.ema_decay > 0.0:
                            with torch.no_grad():
                                d_ema = args.ema_decay
                                for p_ema, p_cur in zip(actor_ema.parameters(), actor.parameters()):
                                    p_ema.mul_(d_ema).add_(p_cur, alpha=1.0 - d_ema)

                        with torch.no_grad():
                            approx_kl = (((ratio - 1.0) - log_ratio) * b_pgw).sum().item() / float(w_sum.item())
                            clip_frac = (((ratio - 1.0).abs() > args.clip_eps).float() * b_pgw).sum().item() / float(w_sum.item())
                        ep_kl_sum += approx_kl
                        ep_clip_sum += clip_frac
                        ep_actor_steps += 1
                        sum_pg += float(loss_pg.item())
                        sum_kl += float(exact_kl_ref.item())
                        sum_aux += float(loss_aux.item())
                        sum_ent_d += float(ent_d.item())
                        sum_ent_r += float(ent_r.item())
                        sum_clip += clip_frac
                        n_actor_updates += 1

                    n_updates += 1

                if update_actor and ep_actor_steps > 0:
                    mean_ep_kl = ep_kl_sum / ep_actor_steps
                    mean_ep_clip = ep_clip_sum / ep_actor_steps
                    if (args.target_kl > 0 and mean_ep_kl > args.target_kl) or (args.max_clip_frac > 0 and mean_ep_clip > args.max_clip_frac):
                        actor_stopped_early = True

            if g_tgt_lp is not None:
                del g_tgt_lp, g_route_cls
            del g_tile, g_seq, g_glob, g_mask, g_otile, g_oglob, g_act, g_old_lp, g_adv, g_pgw, g_ret_m, g_ret_r
            t_opt_s = max(time.perf_counter() - t_opt, 1e-6)
            denom = max(n_updates, 1)
            a_denom = max(n_actor_updates, 1)

            if it % args.snapshot_every == 0:
                if update_actor:
                    pool.add(actor_ema if args.ema_decay > 0.0 else actor)
                cur_hist_a_idx = pool.sample_index(rng)
                cur_hist_b_idx = pool.sample_index(rng)
                hist_a.load_state_dict(pool.states[cur_hist_a_idx])
                hist_b.load_state_dict(pool.states[cur_hist_b_idx])

            sps = (n_buf if args.complete_match else n_envs * args.rollout_steps) / (t_roll_s + t_opt_s)
            score_summary = " ".join(
                f"{name}={np.mean(dq):+.1f}({len(dq)})"
                for c, name in cat_names.items()
                for dq in [cat_scores[c]]
                if len(dq) > 0
            )
            es_tag = " [ES]" if actor_stopped_early else ""
            dual_tag = ""
            if use_v5_dual and update_actor:
                dk13 = d_kl_sum["13"] / max(1, d_kl_cnt["13"])
                dkmx = d_kl_sum["mix"] / max(1, d_kl_cnt["mix"])
                dkv4 = d_kl_sum["v4"] / max(1, d_kl_cnt["v4"])
                dkhp = d_kl_sum["hp"] / max(1, d_kl_cnt["hp"])
                dkdl = d_kl_sum["dlr"] / max(1, d_kl_cnt["dlr"])
                ce_tag = f",ce={dual_c_early:.4f}" if use_v5_dual_free else ""
                dual_tag = f" dual[e3={dk13:.4f},e2={dkmx:.4f},v4={dkv4:.4f},hp={dkhp:.4f},dlr={dkdl:.4f}{ce_tag},s={dual_e3_pct:.1f}/{dual_e2_pct:.1f}%]"
                writer.add_scalar("ppo/dual_kl_13", dk13, total_learner_steps)
                writer.add_scalar("ppo/dual_kl_mix", dkmx, total_learner_steps)
                writer.add_scalar("ppo/dual_kl_v4", dkv4, total_learner_steps)
                writer.add_scalar("ppo/dual_kl_hp", dkhp, total_learner_steps)
                writer.add_scalar("ppo/dual_kl_dlr", dkdl, total_learner_steps)
                writer.add_scalar("ppo/dual_share_e3", dual_e3_pct, total_learner_steps)
                writer.add_scalar("ppo/dual_share_e2", dual_e2_pct, total_learner_steps)
            print(
                f"[iter {it:04d}/{args.iterations}] steps={total_learner_steps:,} ({sps:,.0f} sps | roll={t_roll_s:.2f}s opt={t_opt_s:.2f}s{es_tag}) "
                f"v={sum_v/denom:.3f}(evM={ev_m:.3f},evR={ev_r:.3f}) pg={sum_pg/a_denom:+.4f} kl={sum_kl/a_denom:.4f}(b={kl_coef:.4f}){dual_tag} "
                f"entD={sum_ent_d/a_denom:.3f} entR={sum_ent_r/a_denom:.3f} clip={100*sum_clip/a_denom:.1f}% "
                f"eff=({actor.eff_beta_sh2.item():.2f},{actor.eff_beta_sh3.item():.2f}) "
                f"dlr=({ema_dealer_edge*24.0:+.2f},r={ema_dealer_rho:.3f}) | {score_summary}",
                flush=True,
            )

            writer.add_scalar("ppo/v_loss", sum_v / denom, total_learner_steps)
            writer.add_scalar("ppo/ev_match", ev_m, total_learner_steps)
            writer.add_scalar("ppo/ev_round", ev_r, total_learner_steps)
            writer.add_scalar("ppo/pg_loss", sum_pg / a_denom, total_learner_steps)
            writer.add_scalar("ppo/kl_ref", sum_kl / a_denom, total_learner_steps)
            writer.add_scalar("ppo/kl_coef", kl_coef, total_learner_steps)
            writer.add_scalar("ppo/aux_loss", sum_aux / a_denom, total_learner_steps)
            writer.add_scalar("ppo/ent_draw", sum_ent_d / a_denom, total_learner_steps)
            writer.add_scalar("ppo/ent_resp", sum_ent_r / a_denom, total_learner_steps)
            writer.add_scalar("ppo/clip_frac", sum_clip / a_denom, total_learner_steps)
            writer.add_scalar("ppo/eff_beta_sh2", float(actor.eff_beta_sh2.item()), total_learner_steps)
            writer.add_scalar("ppo/eff_beta_sh3", float(actor.eff_beta_sh3.item()), total_learner_steps)
            writer.add_scalar("perf/env_sps", sps, total_learner_steps)
            for c, name in cat_names.items():
                if cat_scores[c]:
                    writer.add_scalar(f"league/score_{name}", float(np.mean(cat_scores[c])), total_learner_steps)

            if args.eval_every > 0 and (it % args.eval_every == 0 or it == args.iterations):
                eval_net = actor_ema if (args.ema_decay > 0.0 and update_actor) else actor
                ckpt_payload = {
                    "iter": it,
                    "total_learner_steps": total_learner_steps,
                    "best_eval_diff": best_eval_diff,
                    "args": vars(args),
                    "ema_dealer_edge": ema_dealer_edge,
                    "ema_dealer_rho": ema_dealer_rho,
                    "model_cfg": model_cfg,
                    "actor": actor.state_dict(),
                    "actor_ema": actor_ema.state_dict(),
                    "critic": critic.state_dict(),
                    "actor_opt": actor_opt.state_dict(),
                    "critic_opt": critic_opt.state_dict(),
                }
                torch.save(ckpt_payload, out_dir / "ppo_last.pt")
                torch.save(
                    {
                        "iter": it,
                        "total_learner_steps": total_learner_steps,
                        "args": vars(args),
                        "model_cfg": model_cfg,
                        "actor": actor.state_dict(),
                        "actor_ema": actor_ema.state_dict(),
                    },
                    out_dir / f"snap_it{it:05d}.pt",
                )
                if mathbench_path.is_file() and args.eval_rounds > 0:
                    onnx_path = out_dir / f"iter_{it:05d}.onnx"
                    ev_res = run_heldout_eval(
                        eval_net, onnx_path, mathbench_path, args.eval_rounds, args.eval_seed, f"ppo_iter_{it}", eval_log_path
                    )
                    ev_rlv1: Dict[str, float] = {}
                    if args.eval_rlv1_onnx and os.path.isfile(args.eval_rlv1_onnx):
                        ev_rlv1 = run_heldout_eval(
                            eval_net, onnx_path, mathbench_path, args.eval_rounds, args.eval_rlv1_seed,
                            f"ppo_iter_{it}", eval_log_path, baseline_onnx=args.eval_rlv1_onnx, skip_export=True,
                        )
                    if ev_res:
                        print(f"  >>> [HELDOUT EVAL vs V8   (EMA={args.ema_decay > 0})] iter={it} {ev_res}", flush=True)
                        for k, v in ev_res.items():
                            writer.add_scalar(f"eval_v8/{k}", v, total_learner_steps)
                    if ev_rlv1:
                        print(f"  >>> [HELDOUT EVAL vs RLv1 (EMA={args.ema_decay > 0})] iter={it} {ev_rlv1}", flush=True)
                        for k, v in ev_rlv1.items():
                            writer.add_scalar(f"eval_rlv1/{k}", v, total_learner_steps)
                    if ev_res:
                        # Score checkpoint selection: if tracking RLv1 H2H, combine both (vs_rlv1 + 0.5*vs_v8)
                        score_metric = ev_rlv1["paired_diff"] + 0.5 * ev_res["paired_diff"] if ("paired_diff" in ev_rlv1 and "paired_diff" in ev_res) else ev_res.get("paired_diff", -1e9)
                        if score_metric > best_eval_diff:
                            best_eval_diff = score_metric
                            ckpt_payload["best_eval"] = ev_res
                            ckpt_payload["best_eval_rlv1"] = ev_rlv1
                            ckpt_payload["best_eval_diff"] = best_eval_diff
                            export_actor_onnx(eval_net, out_dir / "best_vs_v8.onnx", model_id=f"ppo_best_it{it}", parity_samples=8)
                            torch.save(ckpt_payload, out_dir / "ppo_best.pt")
    finally:
        env_client.close()
        writer.close()


if __name__ == "__main__":
    main()
