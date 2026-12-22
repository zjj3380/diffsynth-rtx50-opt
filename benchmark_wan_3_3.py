"""End-to-end RTX 5060 Ti 16GB profiling & optimization benchmark for DiffSynth-Studio 2.2.5 (Topic 3.3).

Supports two runnable phases:
  --phase dit_offload_and_lora : Runs immediately once Wan2.1-T2V-1.3B DiT + VAE weights are cached.
      1) Fine-grained 30-block DiT hardware ledger (Self-Attn / Cross-Attn / FFN / Norm)
      2) Tight-VRAM streaming offload showdown on full 30-block pretrained Wan2.1-1.3B DiT:
         - DiffSynth Legacy AutoWrappedLinear (BF16 CPU->CUDA sync)
         - DiffSynth FastAutoWrappedLinear (Prefetch depth=2, default 64MB threshold -> silently skipped!)
         - DiffSynth FastAutoWrappedLinear (Prefetch depth=2, min_bytes=1MB)
         - DiffSynth-Opt BlockDoubleBufferOffloader (Single-DMA Pinned Ring BF16 — lossless!)
         - DiffSynth-Opt BlockDoubleBufferOffloader (Single-DMA Pinned Ring FP8 + Blackwell _scaled_mm!)
      3) Upstream DiffSynth 2.2.5 Blackwell sm_120 FP8 crash reproduction vs BlackwellTensorwiseFP8Linear
      4) Single-GPU 16GB LoRA fine-tuning memory boundary (No GC vs GC vs GC + CPU Offload)

  --phase full_e2e : Runs full Text-to-Video WanVideoPipeline (UMT5-XXL 10.6GB + 30-block DiT + VAE)
      on identical prompt & seed=42 (480x832, 21 frames, 25 steps) across 7 configurations:
      - C0: Upstream DiffSynth Baseline (BF16 model-offload, default WanModel)
      - C1: + FastWanOps (FP32 RoPE + Fused RMSNorm + Static Cross-Attn KV Cache — lossless)
      - C2: + BlackwellTensorwiseFP8Linear (Resident FP8 Tensor Cores + FastWanOps)
      - C3: + TeaCache (l1_thresh=0.08, Upstream BF16)
      - C4: Stacked: FastWanOps + Blackwell FP8 + TeaCache (l1_thresh=0.08)
      - C5: Ultra-Low-VRAM Streaming: BlockDoubleBufferOffloader (BF16 pinned ring + FastWanOps)
      - C6: Ultra-Low-VRAM + Compute Stacked: BlockDoubleBufferOffloader (FP8 pinned ring + Blackwell FP8 + TeaCache 0.08)
      Outputs exact Peak VRAM, Peak Host RAM, Stage Latency, Per-Step DiT Latency, PSNR/SSIM vs C0,
      and visual keyframe comparison PNGs.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from diffsynth.core import ModelConfig
from diffsynth.core.vram.layers import AutoWrappedLinear, AutoWrappedModule, enable_vram_management
from diffsynth.core.vram.layer_fast import FastAutoWrappedLinear, FastAutoWrappedModule
from diffsynth.core.vram.prefetch import PrefetchMixin
from diffsynth.models.wan_video_dit import WanModel, sinusoidal_embedding_1d
from diffsynth.pipelines.wan_video import WanVideoPipeline

from diffsynth_opt.optimizations import (
    BlockDoubleBufferOffloader,
    apply_blackwell_fp8_linear,
    apply_fast_wan_ops,
    audit_vram_wrappers,
    clear_static_cross_kv_cache,
    restore_fast_wan_ops,
)
from diffsynth_opt.profiler import (
    HardwareLedger,
    compute_video_fidelity,
    get_memory_snapshot_mb,
    reset_cuda_memory_stats,
)

MODEL_DIR = Path(os.environ.get("WAN_MODEL_DIR", r"E:\modelscope_cache\Wan2.1-T2V-1.3B"))
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BENCH_PROMPT = (
    "A cinematic drone shot glides over misty emerald mountain peaks at sunrise, "
    "warm golden sunlight piercing through drifting clouds above a calm alpine lake, "
    "crisp natural photography, smooth camera motion."
)
NEG_PROMPT = (
    "blurry, low quality, distorted, watermark, text, oversaturated, static, noisy, artifacts"
)


def _gpu_info() -> dict:
    free_b, total_b = torch.cuda.mem_get_info(0)
    return {
        "device_name": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "total_vram_gb": round(total_b / (1024 ** 3), 2),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }


def _load_pretrained_dit_cpu() -> WanModel:
    """Load pretrained Wan2.1-T2V-1.3B DiT cleanly onto CPU in BF16 via DiffSynth ModelPool."""
    from diffsynth.models.model_loader import ModelPool

    dit_path = str(MODEL_DIR / "diffusion_pytorch_model.safetensors")
    pool = ModelPool()
    pool.auto_load_model(dit_path, vram_config=None)
    dit = pool.fetch_model("wan_video_dit")
    dit = dit.to(device="cpu", dtype=torch.bfloat16).eval()
    return dit


def _make_wan_dit_inputs(dit: WanModel, f: int = 6, h: int = 30, w: int = 52, seed: int = 42):
    """Exact Wan2.1-T2V-1.3B DiT forward inputs for 480x832x21f (latent f=6, h=30, w=52 -> S=9360)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    S = f * h * w
    x = torch.randn((1, S, dit.dim), generator=gen, dtype=torch.bfloat16).to("cuda") * 0.25
    ctx = torch.randn((1, 512, dit.dim), generator=gen, dtype=torch.bfloat16).to("cuda") * 0.25
    t_mod = torch.randn((1, 6, dit.dim), generator=gen, dtype=torch.bfloat16).to("cuda") * 0.15
    freqs = torch.cat([
        dit.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
        dit.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
        dit.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
    ], dim=-1).reshape(S, 1, -1).to("cuda")
    return x, ctx, t_mod, freqs


def _run_30_blocks(dit: WanModel, x, ctx, t_mod, freqs, warmup: int = 1, iters: int = 3):
    with torch.no_grad():
        for _ in range(warmup):
            y = x
            for blk in dit.blocks:
                y = blk(y, ctx, t_mod, freqs)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(iters):
            y = x
            for blk in dit.blocks:
                y = blk(y, ctx, t_mod, freqs)
        torch.cuda.synchronize()
        avg_ms = (time.perf_counter() - t0) / iters * 1000.0
        snap = get_memory_snapshot_mb("cuda")
    return y, round(avg_ms, 2), snap


def run_phase_dit_offload_and_lora() -> dict:
    """Phase 1: Full 30-block pretrained Wan2.1-1.3B DiT ledger, offload showdown, FP8 bug check & LoRA boundary."""
    print("\n================ PHASE 1: PRETRAINED 30-BLOCK DiT LEDGER, OFFLOAD & LORA ================")
    out: dict = {"hardware": _gpu_info(), "latent_shape": {"f": 6, "h": 30, "w": 52, "tokens": 9360}}

    # --- 1A. GPU-Resident BF16 Baseline + Submodule Hardware Ledger ---
    reset_cuda_memory_stats()
    dit = _load_pretrained_dit_cpu().to("cuda", dtype=torch.bfloat16)
    x, ctx, t_mod, freqs = _make_wan_dit_inputs(dit)

    # First clean timing (without hook overhead)
    y_ref, ms_ref, snap_ref = _run_30_blocks(dit, x, ctx, t_mod, freqs, warmup=1, iters=3)
    print(f"[Ref Resident BF16] 30-block forward: {ms_ref:.2f} ms | peak VRAM: {snap_ref['vram_peak_alloc_mb']:.1f} MB")

    # Separate submodule hook profiling pass
    ledger = HardwareLedger("cuda")
    ledger.attach_dit_submodule_hooks(dit)
    with torch.no_grad():
        y_tmp = x
        for blk in dit.blocks:
            y_tmp = blk(y_tmp, ctx, t_mod, freqs)
    sub_ledger = ledger.summarize_submodules()
    ledger.remove_hooks()
    del y_tmp
    print("Submodule breakdown:", json.dumps(sub_ledger, indent=2))
    out["dit_submodule_ledger"] = sub_ledger

    # --- 1B. Upstream Blackwell sm_120 FP8 Crash Reproduction ---
    fp8_bug_report = {}
    try:
        from diffsynth.core.vram.layers import AutoWrappedLinear as _AWL
        sample_lin = nn.Linear(1536, 8960, bias=True).to("cuda", dtype=torch.bfloat16)
        awl = _AWL(
            sample_lin,
            offload_dtype=torch.bfloat16, offload_device="cuda",
            onload_dtype=torch.bfloat16, onload_device="cuda",
            preparing_dtype=torch.bfloat16, preparing_device="cuda",
            computation_dtype=torch.float8_e4m3fn, computation_device="cuda",
        )
        awl.state = 2
        with torch.no_grad():
            _ = awl(torch.randn(1, 512, 1536, device="cuda", dtype=torch.bfloat16))
        fp8_bug_report = {"crashed": False}
    except Exception as e:
        fp8_bug_report = {"crashed": True, "error_type": type(e).__name__, "message": str(e)}
        print(f"[Upstream DiffSynth 2.2.5 Bug Confirmed] AutoWrappedLinear.fp8_linear -> {type(e).__name__}: {e}")
    out["upstream_blackwell_fp8_bug"] = fp8_bug_report

    # --- 1C. Resident Optimizations: FastWanOps & BlackwellTensorwiseFP8 ---
    streaming_rows = [
        {
            "config": "GPU_Resident_BF16_Baseline",
            "category": "resident",
            "step_ms": ms_ref,
            "speedup_vs_resident": 1.0,
            "peak_vram_alloc_mb": round(snap_ref["vram_peak_alloc_mb"], 1),
            "peak_vram_reserved_mb": round(snap_ref["vram_peak_reserved_mb"], 1),
            "rel_l2_err_vs_bf16": 0.0,
        }
    ]

    apply_fast_wan_ops(dit, enable_fp32_rope=True, enable_fused_rmsnorm=True, enable_static_cross_kv=True)
    y_fast, ms_fast, snap_fast = _run_30_blocks(dit, x, ctx, t_mod, freqs, warmup=1, iters=3)
    rel_fast = float(((y_fast.float() - y_ref.float()).norm() / y_ref.float().norm()).item())
    print(f"[Resident + FastWanOps] {ms_fast:.2f} ms ({ms_ref/ms_fast:.2f}x) | peak VRAM: {snap_fast['vram_peak_alloc_mb']:.1f} MB | rel_err={rel_fast:.2e}")
    streaming_rows.append({
        "config": "GPU_Resident_FastWanOps",
        "category": "resident",
        "step_ms": ms_fast,
        "speedup_vs_resident": round(ms_ref / ms_fast, 3),
        "peak_vram_alloc_mb": round(snap_fast["vram_peak_alloc_mb"], 1),
        "peak_vram_reserved_mb": round(snap_fast["vram_peak_reserved_mb"], 1),
        "rel_l2_err_vs_bf16": round(rel_fast, 6),
    })

    clear_static_cross_kv_cache(dit)
    fp8_info = apply_blackwell_fp8_linear(dit, device="cuda")
    torch.cuda.empty_cache()
    y_fp8, ms_fp8, snap_fp8 = _run_30_blocks(dit, x, ctx, t_mod, freqs, warmup=1, iters=3)
    rel_fp8 = float(((y_fp8.float() - y_ref.float()).norm() / y_ref.float().norm()).item())
    print(f"[Resident + FastWanOps + BlackwellFP8] {ms_fp8:.2f} ms ({ms_ref/ms_fp8:.2f}x) | peak VRAM: {snap_fp8['vram_peak_alloc_mb']:.1f} MB | rel_err={rel_fp8:.4f}")
    streaming_rows.append({
        "config": "GPU_Resident_FastWanOps_BlackwellFP8",
        "category": "resident",
        "step_ms": ms_fp8,
        "speedup_vs_resident": round(ms_ref / ms_fp8, 3),
        "peak_vram_alloc_mb": round(snap_fp8["vram_peak_alloc_mb"], 1),
        "peak_vram_reserved_mb": round(snap_fp8["vram_peak_reserved_mb"], 1),
        "rel_l2_err_vs_bf16": round(rel_fp8, 5),
        "fp8_info": fp8_info,
    })

    restore_fast_wan_ops(dit)
    del dit, y_fast, y_fp8
    reset_cuda_memory_stats()

    # --- 1D. Tight-VRAM Streaming Offload Showdown (30 blocks streamed from CPU) ---
    # Compare:
    # (1) Upstream Legacy AutoWrappedLinear (WanModel default map, unpinned BF16 CPU -> CUDA)
    # (2) Upstream FastAutoWrappedLinear (Prefetch depth=2, default min_bytes=64MB -> skips all linears!)
    # (3) Upstream FastAutoWrappedLinear (Prefetch depth=2, min_bytes=1MB + pinned CPU)
    # (4) Ours: BlockDoubleBufferOffloader (BF16 Sync Single-DMA Pinned)
    # (5) Ours: BlockDoubleBufferOffloader (BF16 Async 2-Slot Double-Buffer Pinned — lossless!)
    # (6) Ours: BlockDoubleBufferOffloader (FP8 Async 2-Slot Double-Buffer Pinned + Blackwell _scaled_mm!)

    from diffsynth.models.wan_video_dit import RMSNorm as WanRMSNorm
    vram_cfg_stream_bf16 = {
        "offload_dtype": torch.bfloat16, "offload_device": "cpu",
        "onload_dtype": torch.bfloat16, "onload_device": "cpu",
        "preparing_dtype": torch.bfloat16, "preparing_device": "cpu",
        "computation_dtype": torch.bfloat16, "computation_device": "cuda",
    }

    # (1) Upstream Legacy AutoWrappedLinear
    dit_leg = _load_pretrained_dit_cpu()
    enable_vram_management(
        dit_leg,
        module_map={nn.Linear: AutoWrappedLinear, nn.LayerNorm: AutoWrappedModule, WanRMSNorm: AutoWrappedModule},
        vram_config=vram_cfg_stream_bf16,
        vram_limit=0.0,  # force streaming offload (simulate tight VRAM)
    )
    for m in dit_leg.modules():
        if hasattr(m, "onload"):
            m.onload()
    audit_leg = audit_vram_wrappers(dit_leg)
    y_leg, ms_leg, snap_leg = _run_30_blocks(dit_leg, x, ctx, t_mod, freqs, warmup=1, iters=2)
    rel_leg = float(((y_leg.float() - y_ref.float()).norm() / y_ref.float().norm()).item())
    print(f"[Offload 1: Upstream Legacy AutoWrapped] {ms_leg:.2f} ms ({ms_ref/ms_leg:.2f}x) | peak VRAM: {snap_leg['vram_peak_alloc_mb']:.1f} MB | audit={audit_leg}")
    streaming_rows.append({
        "config": "Offload_Upstream_Legacy_BF16",
        "category": "offload",
        "step_ms": ms_leg,
        "speedup_vs_resident": round(ms_ref / ms_leg, 3),
        "speedup_vs_legacy_offload": 1.0,
        "peak_vram_alloc_mb": round(snap_leg["vram_peak_alloc_mb"], 1),
        "peak_vram_reserved_mb": round(snap_leg["vram_peak_reserved_mb"], 1),
        "rel_l2_err_vs_bf16": round(rel_leg, 6),
        "audit": audit_leg,
    })
    del dit_leg, y_leg
    reset_cuda_memory_stats()

    # (2) Upstream FastAutoWrappedLinear (depth=2, default 64MB threshold) & (3) tuned 1MB + pinned
    for tag, min_mb, do_pin in [
        ("Offload_Upstream_FastPrefetch_Default64MB", 64, False),
        ("Offload_Upstream_FastPrefetch_Tuned1MB_Pinned", 1, True),
    ]:
        PrefetchMixin.prefetch_depth = 2
        PrefetchMixin.prefetch_min_bytes = min_mb * 1024 * 1024
        # Reset singleton scheduler between runs
        import diffsynth.core.vram.prefetch as pf_mod
        pf_mod._scheduler = None

        dit_f = _load_pretrained_dit_cpu()
        enable_vram_management(
            dit_f,
            module_map={nn.Linear: FastAutoWrappedLinear, nn.LayerNorm: FastAutoWrappedModule, WanRMSNorm: FastAutoWrappedModule},
            vram_config=vram_cfg_stream_bf16,
            vram_limit=0.0,
        )
        for m in dit_f.modules():
            if hasattr(m, "onload"):
                m.onload()
        if do_pin:
            for p in dit_f.parameters():
                if p.device.type == "cpu" and not p.is_pinned():
                    p.data = p.data.pin_memory()
        aud = audit_vram_wrappers(dit_f)
        y_f, ms_f, snap_f = _run_30_blocks(dit_f, x, ctx, t_mod, freqs, warmup=1, iters=2)
        rel_f = float(((y_f.float() - y_ref.float()).norm() / y_ref.float().norm()).item())
        print(f"[Offload: {tag}] {ms_f:.2f} ms ({ms_leg/ms_f:.2f}x vs legacy) | peak VRAM: {snap_f['vram_peak_alloc_mb']:.1f} MB | audit={aud}")
        streaming_rows.append({
            "config": tag,
            "category": "offload",
            "step_ms": ms_f,
            "speedup_vs_resident": round(ms_ref / ms_f, 3),
            "speedup_vs_legacy_offload": round(ms_leg / ms_f, 3),
            "peak_vram_alloc_mb": round(snap_f["vram_peak_alloc_mb"], 1),
            "peak_vram_reserved_mb": round(snap_f["vram_peak_reserved_mb"], 1),
            "rel_l2_err_vs_bf16": round(rel_f, 6),
            "audit": aud,
        })
        del dit_f, y_f
        PrefetchMixin.prefetch_depth = 0
        pf_mod._scheduler = None
        reset_cuda_memory_stats()

    # (4)-(6) Ours: BlockDoubleBufferOffloader (bf16_sync, bf16_double_buffer, fp8_double_buffer)
    for tag, mode in [
        ("Offload_Ours_PackedPinned_BF16_Sync", "bf16_sync"),
        ("Offload_Ours_DoubleBuffer_BF16_Async", "bf16_double_buffer"),
        ("Offload_Ours_DoubleBuffer_FP8_Blackwell", "fp8_double_buffer"),
    ]:
        dit_o = _load_pretrained_dit_cpu()
        off = BlockDoubleBufferOffloader(dit_o, device="cuda", mode=mode)
        for sl in off.slots:
            apply_fast_wan_ops(sl.block, enable_fp32_rope=True, enable_fused_rmsnorm=True, enable_static_cross_kv=False)
        y_o, ms_o, snap_o = _run_30_blocks(dit_o, x, ctx, t_mod, freqs, warmup=1, iters=3)
        rel_o = float(((y_o.float() - y_ref.float()).norm() / y_ref.float().norm()).item())
        st = off.stats()
        print(
            f"[Offload: {tag}] {ms_o:.2f} ms ({ms_leg/ms_o:.2f}x vs legacy, {ms_ref/ms_o:.2f}x vs resident) | "
            f"peak VRAM: {snap_o['vram_peak_alloc_mb']:.1f} MB (slots={st['resident_blocks_vram_mb']} MB) | rel_err={rel_o:.5f}"
        )
        streaming_rows.append({
            "config": tag,
            "category": "offload",
            "step_ms": ms_o,
            "speedup_vs_resident": round(ms_ref / ms_o, 3),
            "speedup_vs_legacy_offload": round(ms_leg / ms_o, 3),
            "peak_vram_alloc_mb": round(snap_o["vram_peak_alloc_mb"], 1),
            "peak_vram_reserved_mb": round(snap_o["vram_peak_reserved_mb"], 1),
            "rel_l2_err_vs_bf16": round(rel_o, 5),
            "offloader_stats": st,
        })
        restore_fast_wan_ops(dit_o)
        del dit_o, off, y_o
        reset_cuda_memory_stats()

    out["dit_streaming_ablation"] = streaming_rows
    del y_ref, x, ctx, t_mod, freqs
    reset_cuda_memory_stats()

    out["lora_training_boundary"] = run_lora_boundary_benchmark(update_phase1_json=False)
    save_path = RESULTS_DIR / "phase1_dit_offload_lora.json"
    save_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Phase 1 results -> {save_path}")
    return out


def _run_single_lora_trial(num_frames_lat: int, train_mode: str) -> dict:
    """Isolated function scope so OOM frames & activations release cleanly before next trial."""
    import traceback
    from peft import LoraConfig, inject_adapter_in_model
    from diffsynth.core.gradient import gradient_checkpoint_forward

    # Prevent Windows WDDM silent shared-RAM thrashing (>15.2 GB hard cap -> clean OOM)
    torch.cuda.set_per_process_memory_fraction(0.95, 0)
    reset_cuda_memory_stats()
    try:
        dit_tr = _load_pretrained_dit_cpu().to("cuda", dtype=torch.bfloat16)
        dit_tr.requires_grad_(False)
        lcfg = LoraConfig(r=16, lora_alpha=16, target_modules=["q", "k", "v", "o", "ffn.0", "ffn.2"])
        dit_tr = inject_adapter_in_model(lcfg, dit_tr)
        dit_tr.train()
        trainable = [p for p in dit_tr.parameters() if p.requires_grad]
        for p in trainable:
            p.data = p.data.to(device="cuda", dtype=torch.bfloat16)
        opt = torch.optim.AdamW(trainable, lr=1e-4)

        f_lat, h_lat, w_lat = num_frames_lat, 30, 52
        S_tr = f_lat * h_lat * w_lat
        x_tr = torch.randn((1, S_tr, dit_tr.dim), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        ctx_tr = torch.randn((1, 512, dit_tr.dim), device="cuda", dtype=torch.bfloat16)
        t_mod_tr = torch.randn((1, 6, dit_tr.dim), device="cuda", dtype=torch.bfloat16)
        freqs_tr = torch.cat([
            dit_tr.freqs[0][:f_lat].view(f_lat, 1, 1, -1).expand(f_lat, h_lat, w_lat, -1),
            dit_tr.freqs[1][:h_lat].view(1, h_lat, 1, -1).expand(f_lat, h_lat, w_lat, -1),
            dit_tr.freqs[2][:w_lat].view(1, 1, w_lat, -1).expand(f_lat, h_lat, w_lat, -1),
        ], dim=-1).reshape(S_tr, 1, -1).to("cuda")

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        h_cur = x_tr
        use_gc = train_mode in ("grad_ckpt", "grad_ckpt_cpu_offload")
        use_off = train_mode == "grad_ckpt_cpu_offload"
        for blk in dit_tr.blocks:
            h_cur = gradient_checkpoint_forward(
                blk, use_gradient_checkpointing=use_gc,
                use_gradient_checkpointing_offload=use_off,
                x=h_cur, context=ctx_tr, t_mod=t_mod_tr, freqs=freqs_tr,
            )
        loss = h_cur.float().pow(2).mean()
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        step_s = time.perf_counter() - t0
        snap_tr = get_memory_snapshot_mb("cuda")
        row = {
            "video_frames": (num_frames_lat - 1) * 4 + 1,
            "latent_frames": num_frames_lat,
            "tokens": S_tr,
            "mode": train_mode,
            "status": "OK",
            "step_sec": round(step_s, 3),
            "peak_vram_alloc_mb": round(snap_tr["vram_peak_alloc_mb"], 1),
            "peak_vram_reserved_mb": round(snap_tr["vram_peak_reserved_mb"], 1),
            "ram_rss_mb": round(snap_tr["ram_rss_mb"], 1),
        }
        print(f"  [LoRA {row['video_frames']:2d}f | {train_mode:22s}] OK | {step_s:.2f}s | peak VRAM {row['peak_vram_alloc_mb']:.1f} MB")
        return row
    except torch.OutOfMemoryError as exc:
        traceback.clear_frames(exc.__traceback__)
        row = {
            "video_frames": (num_frames_lat - 1) * 4 + 1,
            "latent_frames": num_frames_lat,
            "tokens": num_frames_lat * 30 * 52,
            "mode": train_mode,
            "status": "OOM",
            "step_sec": None,
            "peak_vram_alloc_mb": None,
            "peak_vram_reserved_mb": None,
            "ram_rss_mb": None,
        }
        print(f"  [LoRA {row['video_frames']:2d}f | {train_mode:22s}] OOM (>16 GB)")
        return row


def run_lora_boundary_benchmark(update_phase1_json: bool = True) -> list[dict]:
    print("\n--- 1E. Single-GPU 16GB LoRA Training Memory Boundary (Wan2.1-1.3B DiT, rank=16, 480x832) ---")
    lora_rows = []
    for num_frames_lat in [5, 9, 13, 21]:  # 17f, 33f, 49f, 81f at 480x832
        for train_mode in ["no_ckpt", "grad_ckpt", "grad_ckpt_cpu_offload"]:
            row = _run_single_lora_trial(num_frames_lat, train_mode)
            lora_rows.append(row)
            reset_cuda_memory_stats()

    if update_phase1_json:
        p1_path = RESULTS_DIR / "phase1_dit_offload_lora.json"
        if p1_path.exists():
            data = json.loads(p1_path.read_text(encoding="utf-8"))
            data["lora_training_boundary"] = lora_rows
            p1_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"Updated LoRA section in {p1_path}")
    return lora_rows


def _save_contact_sheet(frames: list[Image.Image], out_path: Path, indices: list[int] = [0, 5, 10, 15, 20]) -> None:
    picked = [frames[min(i, len(frames) - 1)] for i in indices]
    w, h = picked[0].size
    # Resize thumbnails cleanly to 416x240 for crisp side-by-side viewing
    tw, th = w // 2, h // 2
    sheet = Image.new("RGB", (tw * len(picked), th))
    for k, img in enumerate(picked):
        sheet.paste(img.resize((tw, th), Image.Resampling.LANCZOS), (k * tw, 0))
    sheet.save(out_path)


def _load_wan_e2e_pipeline(vram_limit_gb: float = 14.5, dit_on_cpu: bool = False, t5_stream_cpu: bool = False) -> WanVideoPipeline:
    """Load real Wan2.1-T2V-1.3B end-to-end pipeline from local E:/modelscope_cache."""
    # UMT5-XXL (10.6GB): model-offload on 16GB cards, or layer-stream on tight-VRAM (<6GB) mode
    t5_vram = {
        "offload_dtype": torch.bfloat16, "offload_device": "cpu",
        "onload_dtype": torch.bfloat16, "onload_device": "cpu" if t5_stream_cpu else "cuda",
        "preparing_dtype": torch.bfloat16, "preparing_device": "cpu" if t5_stream_cpu else "cuda",
        "computation_dtype": torch.bfloat16, "computation_device": "cuda",
    }
    dit_vram = {
        "offload_dtype": torch.bfloat16, "offload_device": "cpu",
        "onload_dtype": torch.bfloat16, "onload_device": "cpu" if dit_on_cpu else "cuda",
        "preparing_dtype": torch.bfloat16, "preparing_device": "cpu" if dit_on_cpu else "cuda",
        "computation_dtype": torch.bfloat16, "computation_device": "cuda",
    }
    vae_vram = {
        "offload_dtype": torch.bfloat16, "offload_device": "cpu",
        "onload_dtype": torch.bfloat16, "onload_device": "cuda",
        "preparing_dtype": torch.bfloat16, "preparing_device": "cuda",
        "computation_dtype": torch.bfloat16, "computation_device": "cuda",
    }

    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device="cuda",
        model_configs=[
            ModelConfig(path=str(MODEL_DIR / "diffusion_pytorch_model.safetensors"), **dit_vram),
            ModelConfig(path=str(MODEL_DIR / "models_t5_umt5-xxl-enc-bf16.safetensors"), **t5_vram),
            ModelConfig(path=str(MODEL_DIR / "Wan2.1_VAE.safetensors"), **vae_vram),
        ],
        tokenizer_config=ModelConfig(path=str(MODEL_DIR / "google" / "umt5-xxl")),
        redirect_common_files=False,
        vram_limit=0.0 if t5_stream_cpu else vram_limit_gb,
    )
    return pipe


def run_phase_full_e2e(num_frames: int = 21, num_steps: int = 25, seed: int = 42) -> dict:
    """Phase 2: Full Text-to-Video WanVideoPipeline end-to-end benchmark & Pareto frontier."""
    print(f"\n================ PHASE 2: FULL END-TO-END Wan2.1-T2V-1.3B ({num_frames}f, {num_steps} steps, 480x832) ================")

    # Verify all 3 weight files exist
    for fn in ["diffusion_pytorch_model.safetensors", "models_t5_umt5-xxl-enc-bf16.safetensors", "Wan2.1_VAE.safetensors"]:
        fp = MODEL_DIR / fn
        if not fp.exists():
            raise FileNotFoundError(f"Missing model file: {fp}")

    configs = [
        {
            "id": "C0_Baseline_BF16",
            "label": "Upstream Baseline (BF16)",
            "fast_ops": False,
            "fp8_resident": False,
            "double_buffer": None,
            "tea_thresh": None,
        },
        {
            "id": "C1_FastWanOps",
            "label": "+ FastWanOps (Lossless)",
            "fast_ops": True,
            "fp8_resident": False,
            "double_buffer": None,
            "tea_thresh": None,
        },
        {
            "id": "C2_Blackwell_FP8",
            "label": "+ Blackwell FP8 + FastOps",
            "fast_ops": True,
            "fp8_resident": True,
            "double_buffer": None,
            "tea_thresh": None,
        },
        {
            "id": "C3_TeaCache_008",
            "label": "Upstream TeaCache (0.08)",
            "fast_ops": False,
            "fp8_resident": False,
            "double_buffer": None,
            "tea_thresh": 0.08,
        },
        {
            "id": "C4_Stacked_Fast_FP8_Tea008",
            "label": "Stacked: FastOps+FP8+Tea0.08",
            "fast_ops": True,
            "fp8_resident": True,
            "double_buffer": None,
            "tea_thresh": 0.08,
        },
        {
            "id": "C5_LowVRAM_BF16_DB",
            "label": "Low-VRAM BF16 DoubleBuffer",
            "fast_ops": True,
            "fp8_resident": False,
            "double_buffer": "bf16_double_buffer",
            "tea_thresh": None,
        },
        {
            "id": "C6_LowVRAM_FP8_DB_Tea008",
            "label": "Low-VRAM FP8 DB + Tea0.08",
            "fast_ops": True,
            "fp8_resident": False,
            "double_buffer": "fp8_double_buffer",
            "tea_thresh": 0.08,
        },
    ]

    ref_frames: list[Image.Image] | None = None
    e2e_rows = []
    cached_pipe_standard = None
    cached_pipe_lowvram = None
    orig_model_fn_std = None
    orig_te_fwd_std = None
    orig_vae_dec_std = None
    orig_model_fn_low = None
    orig_te_fwd_low = None
    orig_vae_dec_low = None

    for cfg in configs:
        print(f"\n>>> Running {cfg['id']} ({cfg['label']}) ...")
        reset_cuda_memory_stats()

        low_vram_mode = cfg["double_buffer"] is not None
        if not low_vram_mode:
            if cached_pipe_standard is None:
                cached_pipe_standard = _load_wan_e2e_pipeline(vram_limit_gb=14.5, dit_on_cpu=False, t5_stream_cpu=False)
                orig_te_fwd_std = cached_pipe_standard.text_encoder.forward
                orig_model_fn_std = cached_pipe_standard.model_fn
                orig_vae_dec_std = cached_pipe_standard.vae.decode
            pipe = cached_pipe_standard
            orig_te_fwd, orig_model_fn, orig_vae_dec = orig_te_fwd_std, orig_model_fn_std, orig_vae_dec_std
        else:
            # Release standard pipeline (10.6 GB UMT5-XXL) before instantiating low-VRAM streaming pipeline
            if cached_pipe_standard is not None:
                del cached_pipe_standard
                cached_pipe_standard = None
                reset_cuda_memory_stats()
            if cached_pipe_lowvram is None:
                cached_pipe_lowvram = _load_wan_e2e_pipeline(vram_limit_gb=14.5, dit_on_cpu=False, t5_stream_cpu=True)
                orig_te_fwd_low = cached_pipe_lowvram.text_encoder.forward
                orig_model_fn_low = cached_pipe_lowvram.model_fn
                orig_vae_dec_low = cached_pipe_lowvram.vae.decode
            pipe = cached_pipe_lowvram
            orig_te_fwd, orig_model_fn, orig_vae_dec = orig_te_fwd_low, orig_model_fn_low, orig_vae_dec_low

        # Always swap in a clean fresh DiT for each configuration (only 2.7 GB, fast load, zero cross-contamination)
        if pipe.dit is not None:
            restore_fast_wan_ops(pipe.dit)
            del pipe.dit
            pipe.dit = None
            reset_cuda_memory_stats()

        offloader = None
        fp8_dit_on_cpu = False
        if cfg["double_buffer"] is not None:
            raw_dit = _load_pretrained_dit_cpu()
            offloader = BlockDoubleBufferOffloader(raw_dit, device="cuda", mode=cfg["double_buffer"])
            raw_dit.vram_management_enabled = False
            pipe.dit = raw_dit
            if cfg["fast_ops"]:
                for sl in offloader.slots:
                    apply_fast_wan_ops(sl.block, enable_fp32_rope=True, enable_fused_rmsnorm=True, enable_static_cross_kv=False)
        elif cfg["fp8_resident"]:
            raw_dit = _load_pretrained_dit_cpu().to("cuda", dtype=torch.bfloat16)
            apply_fast_wan_ops(raw_dit, enable_fp32_rope=True, enable_fused_rmsnorm=True, enable_static_cross_kv=True)
            apply_blackwell_fp8_linear(raw_dit, device="cuda")
            raw_dit.to("cpu")
            torch.cuda.empty_cache()
            fp8_dit_on_cpu = True
            raw_dit.vram_management_enabled = False
            pipe.dit = raw_dit
        else:
            raw_dit = _load_pretrained_dit_cpu()
            if cfg["fast_ops"]:
                apply_fast_wan_ops(raw_dit, enable_fp32_rope=True, enable_fused_rmsnorm=True, enable_static_cross_kv=True)
            fp8_dit_on_cpu = True  # Move to CUDA strictly when DiT stage starts & offload before VAE!
            raw_dit.vram_management_enabled = False
            pipe.dit = raw_dit

        # Measure Text Encoding + DiT Denoise + VAE Decode cleanly with isolated per-stage peak VRAM
        te_ms = [0.0]
        dit_step_ms = []
        vae_ms = [0.0]
        dit_peak_mb = [0.0]
        te_peak_mb = [0.0]
        vae_peak_mb = [0.0]
        dit_started = [False]

        def timed_te(*args, **kwargs):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            r = orig_te_fwd(*args, **kwargs)
            torch.cuda.synchronize()
            te_ms[0] += (time.perf_counter() - t0) * 1000.0
            te_peak_mb[0] = max(te_peak_mb[0], torch.cuda.max_memory_allocated() / 1024**2)
            return r
        pipe.text_encoder.forward = timed_te

        def timed_model_fn(*args, **kwargs):
            nonlocal fp8_dit_on_cpu
            if not dit_started[0]:
                dit_started[0] = True
                if fp8_dit_on_cpu:
                    pipe.dit.to("cuda")
                    fp8_dit_on_cpu = False
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            r = orig_model_fn(*args, **kwargs)
            torch.cuda.synchronize()
            dit_step_ms.append((time.perf_counter() - t0) * 1000.0)
            dit_peak_mb[0] = max(dit_peak_mb[0], torch.cuda.max_memory_allocated() / 1024**2)
            return r
        pipe.model_fn = timed_model_fn

        def timed_vae_dec(*args, **kwargs):
            if cfg["double_buffer"] is None:
                pipe.dit.to("cpu")
                torch.cuda.empty_cache()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            r = orig_vae_dec(*args, **kwargs)
            torch.cuda.synchronize()
            vae_ms[0] += (time.perf_counter() - t0) * 1000.0
            vae_peak_mb[0] = max(vae_peak_mb[0], torch.cuda.max_memory_allocated() / 1024**2)
            return r
        pipe.vae.decode = timed_vae_dec

        # For double-buffer / resident FP8 where pipe.dit isn't managed by AutoTorchModule,
        # keep pipe.dit slots/weights out of GPU during UMT5-XXL encoding?
        # Even better: UMT5-XXL uses 10.6 GB + DiT FP8 uses 1.35 GB = 11.95 GB < 15.93 GB!
        # Let's track GLOBAL peak across the whole generation AND DiT-stage peak separately!
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t_start = time.perf_counter()

        tea_kwargs = {}
        if cfg["tea_thresh"] is not None:
            tea_kwargs = {"tea_cache_l1_thresh": cfg["tea_thresh"], "tea_cache_model_id": "Wan2.1-T2V-1.3B"}

        video_frames = pipe(
            prompt=BENCH_PROMPT,
            negative_prompt=NEG_PROMPT,
            seed=seed,
            height=480,
            width=832,
            num_frames=num_frames,
            num_inference_steps=num_steps,
            cfg_scale=5.0,
            tiled=True,
            progress_bar_cmd=lambda x: x,
            **tea_kwargs,
        )
        torch.cuda.synchronize()
        total_s = time.perf_counter() - t_start
        snap_all = get_memory_snapshot_mb("cuda")

        # Save contact sheet PNG for visual verification
        sheet_path = RESULTS_DIR / f"frames_{cfg['id']}.png"
        _save_contact_sheet(video_frames, sheet_path)

        if ref_frames is None:
            ref_frames = video_frames
            fidelity = {"psnr_db": float("inf"), "psnr_min_db": float("inf"), "ssim": 1.0, "mae_uint8": 0.0}
        else:
            fidelity = compute_video_fidelity(ref_frames, video_frames)

        dit_total_s = sum(dit_step_ms) / 1000.0
        # Note: each step does 2 CFG passes (pos + neg), so per denoising step = dit_total_s / num_steps
        per_denoise_step_ms = (dit_total_s / num_steps) * 1000.0
        # Also count TeaCache skipped passes (passes taking < 150 ms)
        skipped_passes = sum(1 for ms in dit_step_ms if ms < 150.0)

        row = {
            "id": cfg["id"],
            "label": cfg["label"],
            "total_e2e_s": round(total_s, 2),
            "text_enc_s": round(te_ms[0] / 1000.0, 2),
            "dit_total_s": round(dit_total_s, 2),
            "dit_per_step_ms": round(per_denoise_step_ms, 1),
            "vae_decode_s": round(vae_ms[0] / 1000.0, 2),
            "dit_peak_vram_mb": round(dit_peak_mb[0], 1),
            "te_peak_vram_mb": round(te_peak_mb[0], 1),
            "vae_peak_vram_mb": round(vae_peak_mb[0], 1),
            "global_peak_vram_mb": round(max(te_peak_mb[0], dit_peak_mb[0], vae_peak_mb[0]), 1),
            "ram_rss_mb": round(snap_all["ram_rss_mb"], 1),
            "dit_passes": len(dit_step_ms),
            "teacache_skipped_passes": skipped_passes,
            "psnr_db": 99.99 if fidelity["psnr_db"] == float("inf") else fidelity["psnr_db"],
            "ssim": fidelity["ssim"],
            "mae_uint8": fidelity["mae_uint8"],
            "contact_sheet": sheet_path.name,
        }
        if offloader is not None:
            row["offloader_stats"] = offloader.stats()

        e2e_rows.append(row)
        print(
            f"  DONE {cfg['id']}: E2E={row['total_e2e_s']:.2f}s (DiT={row['dit_total_s']:.2f}s, "
            f"{row['dit_per_step_ms']:.1f}ms/step) | DiT_VRAM={row['dit_peak_vram_mb']:.0f}MB | "
            f"PSNR={row['psnr_db']}dB SSIM={row['ssim']:.4f}"
        )

        restore_fast_wan_ops(pipe.dit)
        pipe.text_encoder.forward = orig_te_fwd
        pipe.model_fn = orig_model_fn
        pipe.vae.decode = orig_vae_dec
        del offloader, video_frames
        reset_cuda_memory_stats()

    del cached_pipe_standard, cached_pipe_lowvram
    reset_cuda_memory_stats()

    # Compute speedups vs C0
    base_e2e = e2e_rows[0]["total_e2e_s"]
    base_dit = e2e_rows[0]["dit_total_s"]
    for r in e2e_rows:
        r["e2e_speedup"] = round(base_e2e / max(r["total_e2e_s"], 1e-6), 3)
        r["dit_speedup"] = round(base_dit / max(r["dit_total_s"], 1e-6), 3)

    summary = {
        "hardware": _gpu_info(),
        "benchmark_spec": {
            "model": "Wan-AI/Wan2.1-T2V-1.3B",
            "resolution": "480x832",
            "num_frames": num_frames,
            "num_inference_steps": num_steps,
            "cfg_scale": 5.0,
            "seed": seed,
            "prompt": BENCH_PROMPT,
        },
        "e2e_ablation": e2e_rows,
    }
    save_path = RESULTS_DIR / "phase2_e2e_ablation.json"
    save_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Phase 2 E2E results -> {save_path}")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["dit_offload_and_lora", "lora_only", "full_e2e", "all"], default="all")
    parser.add_argument("--num_frames", type=int, default=21)
    parser.add_argument("--num_steps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.phase in ("dit_offload_and_lora", "all"):
        run_phase_dit_offload_and_lora()
    if args.phase == "lora_only":
        run_lora_boundary_benchmark(update_phase1_json=True)
    if args.phase in ("full_e2e", "all"):
        run_phase_full_e2e(num_frames=args.num_frames, num_steps=args.num_steps, seed=args.seed)


if __name__ == "__main__":
    main()
