"""Export Actor-only ONNX model (strictly stripping Oracle Critic & Aux heads),
embed schema metadata, verify PyTorch vs Python ONNX Runtime parity (<1e-4),
and optionally emit a binary parity fixture for Go internal/rlinfer tests.
"""

from __future__ import annotations

import argparse
import copy
import struct
import subprocess
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from model import (
    ActorONNXWrapper,
    FEATURE_SCHEMA_VERSION,
    GLOBAL_DIM,
    HangzhouActor,
    NUM_ACTIONS,
    NUM_TILES,
    SEQ_LEN,
    SEQ_PAD_TOKEN,
    SEQ_SEATS,
    TILE_CHANNELS,
    load_actor_compat,
)


def git_short_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def export_actor_onnx(
    actor: HangzhouActor,
    out_path: Path,
    model_id: str = "hachimitsu_rl",
    opset: int = 17,
    parity_out: Path | None = None,
    parity_samples: int = 32,
) -> float:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Deep-copy onto CPU and algebraically fold v3/v4 residual adapters into stem/ctx_mlp
    # so exported ONNX has zero extra projection overhead while remaining bit-equivalent.
    actor_orig_cpu = copy.deepcopy(actor).eval().cpu()
    actor_cpu = copy.deepcopy(actor_orig_cpu).eval().cpu()
    if hasattr(actor_cpu, "fold_adapters_"):
        actor_cpu.fold_adapters_()
    elif hasattr(actor_cpu, "fold_v3_adapters_"):
        actor_cpu.fold_v3_adapters_()
    schema_ver = int(getattr(actor_cpu, "schema_version", FEATURE_SCHEMA_VERSION))
    tc = int(getattr(actor_cpu, "tile_channels", TILE_CHANNELS))
    gd = int(getattr(actor_cpu, "global_dim", GLOBAL_DIM))
    wrapper = ActorONNXWrapper(actor_cpu).eval().cpu()

    dummy_tile = torch.zeros(2, tc, NUM_TILES, dtype=torch.float32)
    dummy_seq = torch.full((2, SEQ_SEATS, SEQ_LEN), SEQ_PAD_TOKEN, dtype=torch.int32)
    dummy_glob = torch.zeros(2, gd, dtype=torch.float32)
    dummy_mask = torch.ones(2, NUM_ACTIONS, dtype=torch.float32)

    # Use legacy TorchScript ONNX exporter (dynamo=False) to guarantee single-file
    # self-contained .onnx with standard static-graph ops compatible with Go ORT.
    torch.onnx.export(
        wrapper,
        (dummy_tile, dummy_seq, dummy_glob, dummy_mask),
        str(out_path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["tile", "seq", "glob", "mask"],
        output_names=["logits"],
        dynamic_axes={
            "tile": {0: "batch"},
            "seq": {0: "batch"},
            "glob": {0: "batch"},
            "mask": {0: "batch"},
            "logits": {0: "batch"},
        },
        dynamo=False,
    )

    # Embed strict schema & provenance metadata into the ONNX protobuf.
    model_proto = onnx.load(str(out_path))
    meta = {
        "schema_version": str(schema_ver),
        "model_id": model_id,
        "num_actions": str(NUM_ACTIONS),
        "tile_channels": str(tc),
        "seq_seats": str(SEQ_SEATS),
        "seq_len": str(SEQ_LEN),
        "global_dim": str(gd),
        "git_commit": git_short_rev(),
    }
    for k, v in meta.items():
        entry = model_proto.metadata_props.add()
        entry.key = k
        entry.value = v
    onnx.checker.check_model(model_proto)
    onnx.save(model_proto, str(out_path))

    # Numerical verification against Python ONNX Runtime (CPU EP).
    rng = np.random.default_rng(20261210)
    b = max(parity_samples, 8)
    t_np = rng.uniform(0.0, 1.0, size=(b, tc, NUM_TILES)).astype(np.float32)
    s_np = rng.integers(0, SEQ_PAD_TOKEN + 1, size=(b, SEQ_SEATS, SEQ_LEN), dtype=np.int32)
    g_np = rng.uniform(-1.0, 1.0, size=(b, gd)).astype(np.float32)
    m_np = np.zeros((b, NUM_ACTIONS), dtype=np.float32)
    for i in range(b):
        legal = rng.choice(NUM_ACTIONS, size=int(rng.integers(2, 15)), replace=False)
        m_np[i, legal] = 1.0

    with torch.no_grad():
        # Verify against UNFOLDED PyTorch actor so adapter folding itself is also parity-verified!
        pt_logits = actor_orig_cpu.policy_logits(
            torch.from_numpy(t_np),
            torch.from_numpy(s_np),
            torch.from_numpy(g_np),
            torch.from_numpy(m_np),
        ).numpy()

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    ort_logits = sess.run(
        ["logits"],
        {"tile": t_np, "seq": s_np, "glob": g_np, "mask": m_np},
    )[0]

    # Compare legal logits (masked illegal entries are both ~ -1e9).
    legal_bool = m_np > 0.5
    max_diff = float(np.max(np.abs(pt_logits[legal_bool] - ort_logits[legal_bool])))
    argmax_match = int(np.sum(pt_logits.argmax(axis=-1) == ort_logits.argmax(axis=-1)))
    if max_diff > 1e-4 or argmax_match != b:
        raise RuntimeError(
            f"ONNX parity check FAILED: max_legal_diff={max_diff:.6g}, argmax_match={argmax_match}/{b}"
        )

    if parity_out is not None:
        parity_out.parent.mkdir(parents=True, exist_ok=True)
        with open(parity_out, "wb") as f:
            # Header: magic(8B) + count(u32) + schema(u32)
            f.write(b"HMPR0001")
            f.write(struct.pack("<II", b, schema_ver))
            f.write(t_np.tobytes())
            f.write(s_np.tobytes())
            f.write(g_np.tobytes())
            f.write(m_np.astype(np.uint8).tobytes())
            f.write(pt_logits.astype(np.float32).tobytes())

    return max_diff


def main():
    parser = argparse.ArgumentParser(description="Export HangzhouActor checkpoint to ONNX")
    parser.add_argument("--ckpt", type=str, default="", help="Path to .pt checkpoint (empty = random smoke export)")
    parser.add_argument("--out", type=str, required=True, help="Output .onnx path")
    parser.add_argument("--model-id", type=str, default="hachimitsu_rl_v1")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--parity-out", type=str, default="", help="Optional binary parity fixture for Go ORT tests")
    parser.add_argument("--parity-samples", type=int, default=32)
    parser.add_argument("--use-ema", action="store_true", help="Export actor_ema weights instead of raw actor when present")
    args = parser.parse_args()

    if args.ckpt:
        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        cfg = ckpt.get("model_cfg", {})
        actor = HangzhouActor(
            dim=int(cfg.get("dim", 192)),
            num_conv_blocks=int(cfg.get("conv_blocks", 6)),
            num_attn_blocks=int(cfg.get("attn_blocks", 2)),
            schema_version=int(cfg.get("schema_version", FEATURE_SCHEMA_VERSION)),
        )
        sd = ckpt["actor_ema"] if (args.use_ema and "actor_ema" in ckpt) else ckpt["actor"]
        load_actor_compat(actor, sd)
    else:
        torch.manual_seed(42)
        actor = HangzhouActor()

    parity_path = Path(args.parity_out) if args.parity_out else None
    max_diff = export_actor_onnx(
        actor,
        Path(args.out),
        model_id=args.model_id,
        opset=args.opset,
        parity_out=parity_path,
        parity_samples=args.parity_samples,
    )
    print(f"Exported {args.out} (max PyTorch-vs-ORT legal logit diff = {max_diff:.2e})")


if __name__ == "__main__":
    main()
