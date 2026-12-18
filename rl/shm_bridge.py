"""Zero-copy cross-platform shared-memory client bridging Go shard/env servers
and PyTorch training loops over localhost TCP_NODELAY sync tokens.
Supports Windows named pagefile shared memory and Linux/POSIX /dev/shm mmap.
"""

from __future__ import annotations

import json
import mmap
import os
import socket
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def open_shm_mmap(shm_name: str, total_bytes: int, write: bool = False) -> Tuple[mmap.mmap, Optional[int]]:
    """Opens a shared memory region created by Go internal/rlshm on Windows or POSIX."""
    access = mmap.ACCESS_WRITE if write else mmap.ACCESS_READ
    if sys.platform == "win32":
        return mmap.mmap(-1, total_bytes, tagname=shm_name, access=access), None
    flags = os.O_RDWR if write else os.O_RDONLY
    fd = os.open(shm_name, flags)
    try:
        mm = mmap.mmap(fd, total_bytes, access=access)
    except Exception:
        os.close(fd)
        raise
    return mm, fd

from model import (
    GLOBAL_DIM,
    NUM_ACTIONS,
    NUM_TILES,
    ORACLE_GLOBAL_DIM,
    ORACLE_TILE_CHANNELS,
    SEQ_LEN,
    SEQ_SEATS,
    TILE_CHANNELS,
)


class ShardServerClient:
    """Manages a `rldata -mode serve-shards` subprocess and provides zero-copy
    numpy views over its 2-slot Windows shared-memory batch buffer.
    """

    def __init__(self, cmd: List[str]):
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdout is not None
        ready_line = self.proc.stdout.readline()
        if not ready_line:
            raise RuntimeError(f"rldata shard server exited early (rc={self.proc.poll()})")
        info = json.loads(ready_line)
        if not info.get("ready"):
            raise RuntimeError(f"unexpected shard server ready message: {info}")

        self.port: int = int(info["port"])
        self.shm_name: str = str(info["shm"])
        self.total_bytes: int = int(info["bytes"])
        self.num_slots: int = int(info["slots"])
        self.total_frames: int = int(info["total_frames"])
        self.batch_size: int = int(info["batch"])
        self.offsets: Dict[str, int] = info["offsets"]
        self.slot_bytes: int = int(self.offsets["slot_bytes"])

        self.mm, self._shm_fd = open_shm_mmap(self.shm_name, self.total_bytes, write=False)
        self.sock = socket.create_connection(("127.0.0.1", self.port), timeout=60.0)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.rfile = self.sock.makefile("r", encoding="utf-8", newline="\n")

        self._slot_views: List[Dict[str, np.ndarray]] = [self._build_slot_views(s) for s in range(self.num_slots)]

    def _build_slot_views(self, slot: int) -> Dict[str, np.ndarray]:
        base = slot * self.slot_bytes
        b = self.batch_size
        o = self.offsets
        d = {
            "tile": np.frombuffer(self.mm, dtype=np.float32, count=b * TILE_CHANNELS * NUM_TILES, offset=base + o["tile"]).reshape(b, TILE_CHANNELS, NUM_TILES),
            "seq": np.frombuffer(self.mm, dtype=np.int32, count=b * SEQ_SEATS * SEQ_LEN, offset=base + o["seq"]).reshape(b, SEQ_SEATS, SEQ_LEN),
            "glob": np.frombuffer(self.mm, dtype=np.float32, count=b * GLOBAL_DIM, offset=base + o["glob"]).reshape(b, GLOBAL_DIM),
            "mask": np.frombuffer(self.mm, dtype=np.uint8, count=b * NUM_ACTIONS, offset=base + o["mask"]).reshape(b, NUM_ACTIONS),
            "o_tile": np.frombuffer(self.mm, dtype=np.float32, count=b * ORACLE_TILE_CHANNELS * NUM_TILES, offset=base + o["o_tile"]).reshape(b, ORACLE_TILE_CHANNELS, NUM_TILES),
            "o_glob": np.frombuffer(self.mm, dtype=np.float32, count=b * ORACLE_GLOBAL_DIM, offset=base + o["o_glob"]).reshape(b, ORACLE_GLOBAL_DIM),
            "ev_diff": np.frombuffer(self.mm, dtype=np.float32, count=b * NUM_ACTIONS, offset=base + o["ev_diff"]).reshape(b, NUM_ACTIONS),
            "action": np.frombuffer(self.mm, dtype=np.int32, count=b, offset=base + o["action"]),
            "weight": np.frombuffer(self.mm, dtype=np.float32, count=b, offset=base + o["weight"]),
            "round_delta": np.frombuffer(self.mm, dtype=np.float32, count=b, offset=base + o["round_delta"]),
            "match_ret": np.frombuffer(self.mm, dtype=np.float32, count=b, offset=base + o["match_ret"]),
            "match_rank": np.frombuffer(self.mm, dtype=np.float32, count=b, offset=base + o["match_rank"]),
        }
        if "spec_id" in o:
            d["spec_id"] = np.frombuffer(self.mm, dtype=np.int32, count=b, offset=base + o["spec_id"])
        if "era_id" in o:
            d["era_id"] = np.frombuffer(self.mm, dtype=np.int32, count=b, offset=base + o["era_id"])
        return d

    def reset(self) -> int:
        self.sock.sendall(b"RESET\n")
        resp = self.rfile.readline().strip()
        if not resp.startswith("OK"):
            raise RuntimeError(f"RESET failed: {resp}")
        return int(resp.split()[1])

    def next_batch(self) -> Optional[Tuple[Dict[str, np.ndarray], int]]:
        self.sock.sendall(b"NEXT\n")
        resp = self.rfile.readline().strip()
        if resp == "EOF" or resp == "":
            return None
        parts = resp.split()
        if parts[0] != "OK":
            raise RuntimeError(f"NEXT failed: {resp}")
        slot = int(parts[1])
        cnt = int(parts[2])
        return self._slot_views[slot], cnt

    def close(self) -> None:
        try:
            self.sock.sendall(b"QUIT\n")
        except Exception:
            pass
        try:
            self.rfile.close()
        except Exception:
            pass
        try:
            self.sock.close()
        except Exception:
            pass
        # Release numpy views before closing mmap
        self._slot_views.clear()
        try:
            self.mm.close()
        except Exception:
            pass
        if self._shm_fd is not None:
            try:
                os.close(self._shm_fd)
            except Exception:
                pass
            self._shm_fd = None
        try:
            self.proc.wait(timeout=5.0)
        except Exception:
            self.proc.kill()


class VecEnvClient:
    """Manages a `bin/rlenv.exe` subprocess running N parallel 8-round Hangzhou
    Mahjong matches and exposes zero-copy numpy views over Windows shared memory.
    """

    def __init__(self, cmd: List[str]):
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdout is not None
        ready_line = self.proc.stdout.readline()
        if not ready_line:
            raise RuntimeError(f"rlenv exited early (rc={self.proc.poll()})")
        info = json.loads(ready_line)
        if not info.get("ready"):
            raise RuntimeError(f"unexpected rlenv ready payload: {info}")

        self.port: int = int(info["port"])
        self.shm_name: str = str(info["shm"])
        self.total_bytes: int = int(info["bytes"])
        self.num_envs: int = int(info["envs"])
        self.offsets: Dict[str, int] = info["offsets"]

        self.mm, self._shm_fd = open_shm_mmap(self.shm_name, self.total_bytes, write=True)
        self.sock = socket.create_connection(("127.0.0.1", self.port), timeout=120.0)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.rfile = self.sock.makefile("r", encoding="utf-8", newline="\n")

        n = self.num_envs
        o = self.offsets
        self.actions = np.frombuffer(self.mm, dtype=np.int32, count=n, offset=o["actions"])
        self.views: Dict[str, np.ndarray] = {
            "tile": np.frombuffer(self.mm, dtype=np.float32, count=n * TILE_CHANNELS * NUM_TILES, offset=o["tile"]).reshape(n, TILE_CHANNELS, NUM_TILES),
            "seq": np.frombuffer(self.mm, dtype=np.int32, count=n * SEQ_SEATS * SEQ_LEN, offset=o["seq"]).reshape(n, SEQ_SEATS, SEQ_LEN),
            "glob": np.frombuffer(self.mm, dtype=np.float32, count=n * GLOBAL_DIM, offset=o["glob"]).reshape(n, GLOBAL_DIM),
            "mask": np.frombuffer(self.mm, dtype=np.uint8, count=n * NUM_ACTIONS, offset=o["mask"]).reshape(n, NUM_ACTIONS),
            "o_tile": np.frombuffer(self.mm, dtype=np.float32, count=n * ORACLE_TILE_CHANNELS * NUM_TILES, offset=o["o_tile"]).reshape(n, ORACLE_TILE_CHANNELS, NUM_TILES),
            "o_glob": np.frombuffer(self.mm, dtype=np.float32, count=n * ORACLE_GLOBAL_DIM, offset=o["o_glob"]).reshape(n, ORACLE_GLOBAL_DIM),
            "active_seat": np.frombuffer(self.mm, dtype=np.int32, count=n, offset=o["active_seat"]),
            "policy_slot": np.frombuffer(self.mm, dtype=np.int32, count=n, offset=o["policy_slot"]),
            "round_no": np.frombuffer(self.mm, dtype=np.int32, count=n, offset=o["round_no"]),
            "category": np.frombuffer(self.mm, dtype=np.int32, count=n, offset=o["category"]),
            "round_done": np.frombuffer(self.mm, dtype=np.uint8, count=n, offset=o["round_done"]),
            "match_done": np.frombuffer(self.mm, dtype=np.uint8, count=n, offset=o["match_done"]),
            "round_delta": np.frombuffer(self.mm, dtype=np.float32, count=n * 4, offset=o["round_delta"]).reshape(n, 4),
            "match_scores": np.frombuffer(self.mm, dtype=np.float32, count=n * 4, offset=o["match_scores"]).reshape(n, 4),
            "learner_seats": np.frombuffer(self.mm, dtype=np.uint8, count=n * 4, offset=o["learner_seats"]).reshape(n, 4),
        }
        if "env_active" in o:
            k_ev = int(info.get("max_round_events", 4))
            self.max_round_events = k_ev
            self.views["env_active"] = np.frombuffer(self.mm, dtype=np.uint8, count=n, offset=o["env_active"])
            self.views["event_count"] = np.frombuffer(self.mm, dtype=np.uint8, count=n, offset=o["event_count"])
            self.views["event_round_no"] = np.frombuffer(self.mm, dtype=np.uint8, count=n * k_ev, offset=o["event_round_no"]).reshape(n, k_ev)
            self.views["event_dealer_before"] = np.frombuffer(self.mm, dtype=np.uint8, count=n * k_ev, offset=o["event_dealer_before"]).reshape(n, k_ev)
            self.views["event_next_dealer"] = np.frombuffer(self.mm, dtype=np.uint8, count=n * k_ev, offset=o["event_next_dealer"]).reshape(n, k_ev)
            self.views["event_match_end"] = np.frombuffer(self.mm, dtype=np.uint8, count=n * k_ev, offset=o["event_match_end"]).reshape(n, k_ev)
            self.views["event_delta"] = np.frombuffer(self.mm, dtype=np.float32, count=n * k_ev * 4, offset=o["event_delta"]).reshape(n, k_ev, 4)

    def reset(self) -> Dict[str, np.ndarray]:
        self.sock.sendall(b"RESET\n")
        resp = self.rfile.readline().strip()
        if resp != "OK":
            raise RuntimeError(f"rlenv RESET failed: {resp}")
        return self.views

    def step(self, actions_np: np.ndarray) -> Dict[str, np.ndarray]:
        np.copyto(self.actions, actions_np.astype(np.int32, copy=False))
        self.sock.sendall(b"STEP\n")
        resp = self.rfile.readline().strip()
        if resp != "OK":
            raise RuntimeError(f"rlenv STEP failed: {resp}")
        return self.views

    def close(self) -> None:
        try:
            self.sock.sendall(b"QUIT\n")
        except Exception:
            pass
        try:
            self.rfile.close()
        except Exception:
            pass
        try:
            self.sock.close()
        except Exception:
            pass
        self.views.clear()
        del self.actions
        try:
            self.mm.close()
        except Exception:
            pass
        if self._shm_fd is not None:
            try:
                os.close(self._shm_fd)
            except Exception:
                pass
            self._shm_fd = None
        try:
            self.proc.wait(timeout=5.0)
        except Exception:
            self.proc.kill()

