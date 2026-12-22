"""Fine-grained CUDA Event + VRAM/RAM ledger for DiffSynth-Studio pipelines."""

from __future__ import annotations

import gc
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import psutil
import torch
import torch.nn as nn


def reset_cuda_memory_stats(device: str | torch.device = "cuda") -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def get_memory_snapshot_mb(device: str | torch.device = "cuda") -> dict[str, float]:
    proc = psutil.Process()
    rss_mb = proc.memory_info().rss / (1024 ** 2)
    if not torch.cuda.is_available():
        return {"vram_alloc_mb": 0.0, "vram_peak_alloc_mb": 0.0, "vram_reserved_mb": 0.0, "vram_peak_reserved_mb": 0.0, "ram_rss_mb": rss_mb}
    return {
        "vram_alloc_mb": torch.cuda.memory_allocated(device) / (1024 ** 2),
        "vram_peak_alloc_mb": torch.cuda.max_memory_allocated(device) / (1024 ** 2),
        "vram_reserved_mb": torch.cuda.memory_reserved(device) / (1024 ** 2),
        "vram_peak_reserved_mb": torch.cuda.max_memory_reserved(device) / (1024 ** 2),
        "ram_rss_mb": rss_mb,
    }


@dataclass
class StageRecord:
    name: str
    wall_ms: float
    cuda_ms: float
    peak_alloc_mb: float
    peak_reserved_mb: float
    ram_rss_mb: float


class HardwareLedger:
    """Profiles stage-level and submodule-level GPU latency & memory without altering math."""

    def __init__(self, device: str = "cuda"):
        self.device = device
        self.stages: list[StageRecord] = []
        self._event_pairs: dict[str, list[tuple[torch.cuda.Event, torch.cuda.Event]]] = defaultdict(list)
        self._hooks: list[Any] = []
        self._active_events: dict[int, tuple[str, torch.cuda.Event]] = {}

    @contextmanager
    def measure_stage(self, name: str):
        torch.cuda.synchronize(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)
        start_evt = torch.cuda.Event(enable_timing=True)
        end_evt = torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        start_evt.record()
        try:
            yield
        finally:
            end_evt.record()
            torch.cuda.synchronize(self.device)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            cuda_ms = float(start_evt.elapsed_time(end_evt))
            snap = get_memory_snapshot_mb(self.device)
            self.stages.append(
                StageRecord(
                    name=name,
                    wall_ms=round(wall_ms, 2),
                    cuda_ms=round(cuda_ms, 2),
                    peak_alloc_mb=round(snap["vram_peak_alloc_mb"], 2),
                    peak_reserved_mb=round(snap["vram_peak_reserved_mb"], 2),
                    ram_rss_mb=round(snap["ram_rss_mb"], 2),
                )
            )

    def attach_dit_submodule_hooks(self, dit: nn.Module) -> None:
        """Attach lightweight CUDA-event hooks to WanModel DiTBlock submodules."""
        self.remove_hooks()
        self._event_pairs.clear()
        blocks = getattr(dit, "blocks", None)
        if blocks is None:
            return

        def make_pre(bucket: str):
            def _pre(mod, _inp):
                ev = torch.cuda.Event(enable_timing=True)
                ev.record()
                self._active_events[id(mod)] = (bucket, ev)
            return _pre

        def make_post():
            def _post(mod, _inp, _out):
                entry = self._active_events.pop(id(mod), None)
                if entry is not None:
                    bucket, start_ev = entry
                    end_ev = torch.cuda.Event(enable_timing=True)
                    end_ev.record()
                    self._event_pairs[bucket].append((start_ev, end_ev))
            return _post

        for blk in blocks:
            raw = blk.module if hasattr(blk, "module") else blk
            for attr, bucket in [
                ("self_attn", "self_attn"),
                ("cross_attn", "cross_attn"),
                ("ffn", "ffn"),
                ("norm1", "norm_gate"),
                ("norm2", "norm_gate"),
                ("norm3", "norm_gate"),
            ]:
                sub = getattr(raw, attr, None)
                if sub is not None:
                    self._hooks.append(sub.register_forward_pre_hook(make_pre(bucket)))
                    self._hooks.append(sub.register_forward_hook(make_post()))

    def summarize_submodules(self) -> dict[str, dict[str, float]]:
        torch.cuda.synchronize(self.device)
        out: dict[str, dict[str, float]] = {}
        total_ms = 0.0
        for bucket, pairs in self._event_pairs.items():
            ms = sum(float(s.elapsed_time(e)) for s, e in pairs)
            total_ms += ms
            out[bucket] = {"total_ms": round(ms, 2), "calls": len(pairs), "avg_ms": round(ms / max(len(pairs), 1), 4)}
        for bucket in out:
            out[bucket]["share_pct"] = round(100.0 * out[bucket]["total_ms"] / max(total_ms, 1e-6), 2)
        return out

    def remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._active_events.clear()

    def to_dict(self) -> dict[str, Any]:
        return {
            "stages": [vars(s) for s in self.stages],
            "submodules": self.summarize_submodules(),
        }


def _ssim_2d(img1: np.ndarray, img2: np.ndarray) -> float:
    """Fast standard windowless/box-filtered luminance-channel SSIM (Wang et al. 2004)."""
    from scipy.ndimage import uniform_filter

    x = img1.astype(np.float64)
    y = img2.astype(np.float64)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    mu_x = uniform_filter(x, size=7)
    mu_y = uniform_filter(y, size=7)
    sigma_x2 = np.maximum(uniform_filter(x * x, size=7) - mu_x * mu_x, 0.0)
    sigma_y2 = np.maximum(uniform_filter(y * y, size=7) - mu_y * mu_y, 0.0)
    sigma_xy = uniform_filter(x * y, size=7) - mu_x * mu_y

    num = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x2 + sigma_y2 + c2)
    return float(np.mean(num / np.maximum(den, 1e-12)))


def compute_video_fidelity(ref_frames: list, cand_frames: list) -> dict[str, float]:
    """Compute frame-averaged PSNR (dB), SSIM, and MAE vs BF16 reference frames."""
    assert len(ref_frames) == len(cand_frames) and len(ref_frames) > 0
    psnrs, ssims, maes = [], [], []
    for rf, cf in zip(ref_frames, cand_frames):
        a = np.asarray(rf, dtype=np.float64)
        b = np.asarray(cf, dtype=np.float64)
        mse = float(np.mean((a - b) ** 2))
        mae = float(np.mean(np.abs(a - b)))
        psnr = 100.0 if mse < 1e-12 else float(10.0 * np.log10((255.0 ** 2) / mse))
        # RGB channel-averaged SSIM
        ssim = float(np.mean([_ssim_2d(a[..., c], b[..., c]) for c in range(a.shape[-1])]))
        psnrs.append(psnr)
        ssims.append(ssim)
        maes.append(mae)
    return {
        "psnr_db": round(float(np.mean(psnrs)), 3),
        "psnr_min_db": round(float(np.min(psnrs)), 3),
        "ssim": round(float(np.mean(ssims)), 4),
        "mae_uint8": round(float(np.mean(maes)), 3),
    }
