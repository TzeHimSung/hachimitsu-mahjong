"""Cross-backend PyTorch device utilities supporting NVIDIA CUDA, Intel XPU, and CPU.

Centralizes device discovery, BF16 autocast, cache/RNG management, and OS-aware
default Go binary paths so every RL training/evaluation script runs seamlessly
on both Windows + NVIDIA RTX GPUs and Linux + Intel Arc (XPU) GPUs.
"""

from __future__ import annotations

import argparse
import os
from contextlib import nullcontext
from typing import Any, Optional

import torch


def has_xpu() -> bool:
    return hasattr(torch, "xpu") and bool(torch.xpu.is_available())


def select_device(requested: str = "auto") -> torch.device:
    req = (requested or "").strip().lower()
    if not req or req == "auto":
        env_req = os.environ.get("HACHIMITSU_DEVICE", "").strip().lower()
        if env_req:
            req = env_req
    if not req or req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if has_xpu():
            return torch.device("xpu")
        return torch.device("cpu")
    if req.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"requested device '{requested}', but torch.cuda.is_available() is False")
        return torch.device(req)
    if req.startswith("xpu"):
        if not has_xpu():
            raise RuntimeError(f"requested device '{requested}', but torch.xpu.is_available() is False")
        return torch.device(req)
    if req == "cpu":
        return torch.device("cpu")
    return torch.device(req)


def is_gpu_device(device: torch.device) -> bool:
    return device.type in ("cuda", "xpu")


def supports_bf16(device: torch.device) -> bool:
    if device.type == "cuda":
        fn = getattr(torch.cuda, "is_bf16_supported", None)
        return bool(fn()) if callable(fn) else True
    if device.type == "xpu":
        fn = getattr(torch.xpu, "is_bf16_supported", None)
        return bool(fn()) if callable(fn) else True
    return False


def supports_cuda_graph(device: torch.device) -> bool:
    return device.type == "cuda"


def configure_device(device: torch.device) -> None:
    if is_gpu_device(device):
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass


def autocast_ctx(device: torch.device, enabled: bool = True, dtype: torch.dtype = torch.bfloat16):
    use = bool(enabled and is_gpu_device(device))
    if not use:
        return nullcontext()
    return torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=True)


def get_device_name(device: torch.device) -> str:
    try:
        if device.type == "cuda":
            return str(torch.cuda.get_device_name(device))
        if device.type == "xpu" and hasattr(torch, "xpu"):
            return str(torch.xpu.get_device_name(device))
    except Exception:
        pass
    return device.type.upper()


def empty_device_cache(device: torch.device) -> None:
    try:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        elif device.type == "xpu" and hasattr(torch, "xpu") and hasattr(torch.xpu, "empty_cache"):
            torch.xpu.empty_cache()
    except Exception:
        pass


def synchronize_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "xpu" and hasattr(torch, "xpu") and hasattr(torch.xpu, "synchronize"):
        torch.xpu.synchronize(device)


def get_device_rng_state(device: torch.device) -> Optional[Any]:
    if device.type == "cuda":
        return torch.cuda.get_rng_state(device)
    if device.type == "xpu" and hasattr(torch, "xpu") and hasattr(torch.xpu, "get_rng_state"):
        return torch.xpu.get_rng_state(device)
    return None


def set_device_rng_state(device: torch.device, state: Any) -> None:
    if state is None:
        return
    if device.type == "cuda":
        torch.cuda.set_rng_state(state, device)
    elif device.type == "xpu" and hasattr(torch, "xpu") and hasattr(torch.xpu, "set_rng_state"):
        torch.xpu.set_rng_state(state, device)


def default_bin_path(name: str) -> str:
    ext = ".exe" if os.name == "nt" else ""
    return f"./bin/{name}{ext}"


def add_device_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device: auto | cuda | xpu | cpu (or cuda:N / xpu:N; overrides HACHIMITSU_DEVICE)",
    )
