"""Phase 3 End-to-End Benchmark: cuDNN FMHA + Fused Triton 3D Block-Sparse FlashAttention
coupled with Blackwell FP8, TeaCache, and 2-Slot Double-Buffer Offloading on RTX 5060 Ti 16 GB.

Tests both Topic 3.3 (Compute/VRAM Optimization) and Topic 2.1 (Spatiotemporal Sparse Attention
x Dynamic Caching synergy & error-coupling boundary) on pretrained Wan-AI/Wan2.1-T2V-1.3B.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from PIL import Image
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from diffsynth.core import ModelConfig
from diffsynth.pipelines.wan_video import WanVideoPipeline
from diffsynth_opt.optimizations import (
    BlockDoubleBufferOffloader,
    apply_blackwell_fp8_linear,
    apply_fast_wan_ops,
    restore_fast_wan_ops,
)
from diffsynth_opt.profiler import (
    compute_video_fidelity,
    get_memory_snapshot_mb,
    reset_cuda_memory_stats,
)
from diffsynth_opt.sparse_attention import (
    TRITON_AVAILABLE,
    WanSparseAttentionController,
    cudnn_dense_attention,
    triton_block_sparse_3d_attention,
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


def _load_pretrained_dit_cpu():
    from diffsynth.models.model_loader import ModelPool
    pool = ModelPool()
    pool.auto_load_model(str(MODEL_DIR / "diffusion_pytorch_model.safetensors"), vram_config=None)
    return pool.fetch_model("wan_video_dit").to(device="cpu", dtype=torch.bfloat16).eval()


def _load_wan_pipe(t5_stream_cpu: bool = False) -> WanVideoPipeline:
    t5_vram = {
        "offload_dtype": torch.bfloat16, "offload_device": "cpu",
        "onload_dtype": torch.bfloat16, "onload_device": "cpu" if t5_stream_cpu else "cuda",
        "preparing_dtype": torch.bfloat16, "preparing_device": "cpu" if t5_stream_cpu else "cuda",
        "computation_dtype": torch.bfloat16, "computation_device": "cuda",
    }
    vae_vram = {
        "offload_dtype": torch.bfloat16, "offload_device": "cpu",
        "onload_dtype": torch.bfloat16, "onload_device": "cuda",
        "preparing_dtype": torch.bfloat16, "preparing_device": "cuda",
        "computation_dtype": torch.bfloat16, "computation_device": "cuda",
    }
    dit_vram = dict(vae_vram)
    return WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device="cuda",
        model_configs=[
            ModelConfig(path=str(MODEL_DIR / "diffusion_pytorch_model.safetensors"), **dit_vram),
            ModelConfig(path=str(MODEL_DIR / "models_t5_umt5-xxl-enc-bf16.safetensors"), **t5_vram),
            ModelConfig(path=str(MODEL_DIR / "Wan2.1_VAE.safetensors"), **vae_vram),
        ],
        tokenizer_config=ModelConfig(path=str(MODEL_DIR / "google" / "umt5-xxl")),
        redirect_common_files=False,
        vram_limit=0.0 if t5_stream_cpu else 14.5,
    )


def _save_contact_sheet(frames: list[Image.Image], out_path: Path, indices: list[int] = [0, 5, 10, 15, 20]) -> None:
    picked = [frames[min(i, len(frames) - 1)] for i in indices]
    w, h = picked[0].size
    tw, th = w // 2, h // 2
    sheet = Image.new("RGB", (tw * len(picked), th))
    for k, img in enumerate(picked):
        sheet.paste(img.resize((tw, th), Image.Resampling.LANCZOS), (k * tw, 0))
    sheet.save(out_path)


def run_attention_kernel_scaling_bench() -> list[dict]:
    """Micro-benchmark Auto SDPA vs Strict cuDNN FMHA vs Fused Triton 128x64 3D Block-Sparse across 21f/49f/81f."""
    print("\n================ PHASE 3A: 3D ATTENTION KERNEL SCALING (21f / 49f / 81f) ================")
    rows = []

    def bench(fn, iters=10, warmup=4):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / iters * 1000.0

    for label, vid_f, grid in [
        ("21f (480x832)", 21, (6, 30, 52)),
        ("49f (480x832)", 49, (13, 30, 52)),
        ("81f (480x832)", 81, (21, 30, 52)),
    ]:
        S = grid[0] * grid[1] * grid[2]
        torch.manual_seed(0)
        q = torch.randn(1, 12, S, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        k = torch.randn(1, 12, S, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        v = torch.randn(1, 12, S, 128, device="cuda", dtype=torch.bfloat16) * 0.5

        ms_auto = bench(lambda: F.scaled_dot_product_attention(q, k, v), iters=6, warmup=2)
        o_cdn = cudnn_dense_attention(q, k, v)
        ms_cdn = bench(lambda: cudnn_dense_attention(q, k, v), iters=8, warmup=3)

        o_tri1 = triton_block_sparse_3d_attention(q, k, v, grid, keep_ratio=1.0, block_m=128)
        rel_full = float(((o_tri1.float() - o_cdn.float()).norm() / o_cdn.float().norm()).item())

        rec = {
            "label": label,
            "video_frames": vid_f,
            "grid": list(grid),
            "tokens": S,
            "auto_sdpa_ms": round(ms_auto, 2),
            "cudnn_fmha_ms": round(ms_cdn, 2),
            "cudnn_speedup_vs_auto": round(ms_auto / ms_cdn, 3),
            "triton_keep100_rel_err": round(rel_full, 5),
            "triton_sparse": {},
        }
        print(f"[{label} | S={S}] Auto={ms_auto:.2f}ms | cuDNN={ms_cdn:.2f}ms ({ms_auto/ms_cdn:.2f}x lossless) | exact_err={rel_full:.2e}")
        for kr in [0.50, 0.35, 0.25, 0.20]:
            ms_t = bench(lambda: triton_block_sparse_3d_attention(q, k, v, grid, keep_ratio=kr, block_m=128), iters=10, warmup=3)
            rec["triton_sparse"][f"{kr:.2f}"] = {
                "ms": round(ms_t, 2),
                "speedup_vs_auto": round(ms_auto / ms_t, 3),
                "speedup_vs_cudnn": round(ms_cdn / ms_t, 3),
                "30_blocks_ms": round(ms_t * 30.0, 1),
            }
            print(f"   Triton 128x64 keep={kr:.2f}: {ms_t:6.2f} ms | {ms_auto/ms_t:4.2f}x vs Auto | {ms_cdn/ms_t:4.2f}x vs cuDNN")
        rows.append(rec)
        del q, k, v, o_cdn, o_tri1
        reset_cuda_memory_stats()
    return rows


def run_e2e_sparse_stack_bench(num_frames: int = 21, num_steps: int = 25, seed: int = 42) -> list[dict]:
    print(f"\n================ PHASE 3B: E2E SPARSE 3D-ATTN x FP8 x TEACACHE x DOUBLE-BUFFER ({num_frames}f, {num_steps} steps) ================")

    # Reuse exact cached C0 reference frames if present from Phase 2? No — run S0 fresh in-process
    # so PSNR/SSIM and wall-clock timing are measured on the exact same machine state!
    configs = [
        {
            "id": "S0_Upstream_Baseline",
            "label": "Upstream Baseline (Auto SDPA + BF16)",
            "attn_mode": None,
            "keep_ratio": 1.0,
            "fast_ops": False,
            "fp8_resident": False,
            "double_buffer": None,
            "tea_thresh": None,
        },
        {
            "id": "S1_CuDNN_Lossless",
            "label": "Lossless: cuDNN FMHA + FastOps",
            "attn_mode": "cudnn_dense",
            "keep_ratio": 1.0,
            "fast_ops": True,
            "fp8_resident": False,
            "double_buffer": None,
            "tea_thresh": None,
        },
        {
            "id": "S2_CuDNN_BlackwellFP8",
            "label": "High-Fidelity: cuDNN + BW FP8",
            "attn_mode": "cudnn_dense",
            "keep_ratio": 1.0,
            "fast_ops": True,
            "fp8_resident": True,
            "double_buffer": None,
            "tea_thresh": None,
        },
        {
            "id": "S3_Triton3D_Sparse_FP8",
            "label": "Triton 3D-Sparse (35->25%) + BW FP8",
            "attn_mode": "triton_sparse",
            "keep_ratio": 0.35,
            "late_keep": 0.25,
            "fast_ops": True,
            "fp8_resident": True,
            "double_buffer": None,
            "tea_thresh": None,
        },
        {
            "id": "S4_FullStack_16GB",
            "label": "Full Stack: Triton3D+FP8+Tea0.08",
            "attn_mode": "triton_sparse",
            "keep_ratio": 0.35,
            "late_keep": 0.25,
            "fast_ops": True,
            "fp8_resident": True,
            "double_buffer": None,
            "tea_thresh": 0.08,
        },
        {
            "id": "S5_FullStack_Sub4GB",
            "label": "Sub-4GB: FP8 DB+Triton3D+Tea0.08",
            "attn_mode": "triton_sparse",
            "keep_ratio": 0.35,
            "late_keep": 0.25,
            "fast_ops": True,
            "fp8_resident": False,
            "double_buffer": "fp8_double_buffer",
            "tea_thresh": 0.08,
        },
    ]

    grid_shape = ((num_frames - 1) // 4 + 1, 30, 52)
    ref_frames: list[Image.Image] | None = None
    e2e_rows = []
    pipe_std = None
    pipe_low = None
    orig_std = None
    orig_low = None

    for cfg in configs:
        print(f"\n>>> Running {cfg['id']} ({cfg['label']}) ...")
        reset_cuda_memory_stats()

        low_vram = cfg["double_buffer"] is not None
        if not low_vram:
            if pipe_std is None:
                pipe_std = _load_wan_pipe(t5_stream_cpu=False)
                orig_std = (pipe_std.text_encoder.forward, pipe_std.model_fn, pipe_std.vae.decode)
            pipe = pipe_std
            orig_te_fwd, orig_model_fn, orig_vae_dec = orig_std
        else:
            if pipe_std is not None:
                del pipe_std
                pipe_std = None
                reset_cuda_memory_stats()
            if pipe_low is None:
                pipe_low = _load_wan_pipe(t5_stream_cpu=True)
                orig_low = (pipe_low.text_encoder.forward, pipe_low.model_fn, pipe_low.vae.decode)
            pipe = pipe_low
            orig_te_fwd, orig_model_fn, orig_vae_dec = orig_low

        if pipe.dit is not None:
            restore_fast_wan_ops(pipe.dit)
            del pipe.dit
            pipe.dit = None
            reset_cuda_memory_stats()

        offloader = None
        ctrl = None
        dit_on_cpu = False

        if cfg["double_buffer"] is not None:
            raw_dit = _load_pretrained_dit_cpu()
            offloader = BlockDoubleBufferOffloader(raw_dit, device="cuda", mode=cfg["double_buffer"])
            raw_dit.vram_management_enabled = False
            pipe.dit = raw_dit
            if cfg["fast_ops"]:
                for sl in offloader.slots:
                    apply_fast_wan_ops(sl.block, enable_fp32_rope=True, enable_fused_rmsnorm=True, enable_static_cross_kv=False)
            if cfg["attn_mode"] is not None:
                ctrl = WanSparseAttentionController(
                    mode=cfg["attn_mode"], grid_shape=grid_shape, keep_ratio=cfg["keep_ratio"],
                    total_steps=num_steps, dense_warmup_steps=4, dense_final_steps=2,
                    protect_layers=(0,), progressive_late_keep=cfg.get("late_keep"),
                )
                ctrl.attach([sl.block for sl in offloader.slots], num_layers=30)
        elif cfg["fp8_resident"]:
            raw_dit = _load_pretrained_dit_cpu().to("cuda", dtype=torch.bfloat16)
            apply_fast_wan_ops(raw_dit, enable_fp32_rope=True, enable_fused_rmsnorm=True, enable_static_cross_kv=True)
            apply_blackwell_fp8_linear(raw_dit, device="cuda")
            if cfg["attn_mode"] is not None:
                ctrl = WanSparseAttentionController(
                    mode=cfg["attn_mode"], grid_shape=grid_shape, keep_ratio=cfg["keep_ratio"],
                    total_steps=num_steps, dense_warmup_steps=4, dense_final_steps=2,
                    protect_layers=(0,), progressive_late_keep=cfg.get("late_keep"),
                )
                ctrl.attach(raw_dit, num_layers=30)
            raw_dit.to("cpu")
            torch.cuda.empty_cache()
            dit_on_cpu = True
            raw_dit.vram_management_enabled = False
            pipe.dit = raw_dit
        else:
            raw_dit = _load_pretrained_dit_cpu()
            if cfg["fast_ops"]:
                apply_fast_wan_ops(raw_dit, enable_fp32_rope=True, enable_fused_rmsnorm=True, enable_static_cross_kv=True)
            if cfg["attn_mode"] is not None:
                ctrl = WanSparseAttentionController(
                    mode=cfg["attn_mode"], grid_shape=grid_shape, keep_ratio=cfg["keep_ratio"],
                    total_steps=num_steps, dense_warmup_steps=4, dense_final_steps=2,
                    protect_layers=(0,), progressive_late_keep=cfg.get("late_keep"),
                )
                ctrl.attach(raw_dit, num_layers=30)
            dit_on_cpu = True
            raw_dit.vram_management_enabled = False
            pipe.dit = raw_dit

        # Warm up Triton JIT kernels once on dummy shape for both early & late keep ratios
        if cfg["attn_mode"] == "triton_sparse":
            dq = torch.randn(1, 12, grid_shape[0] * grid_shape[1] * grid_shape[2], 128, device="cuda", dtype=torch.bfloat16)
            _ = triton_block_sparse_3d_attention(dq, dq, dq, grid_shape, keep_ratio=cfg["keep_ratio"], block_m=128)
            if cfg.get("late_keep") is not None:
                _ = triton_block_sparse_3d_attention(dq, dq, dq, grid_shape, keep_ratio=cfg["late_keep"], block_m=128)
            del dq
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        te_ms = [0.0]
        dit_step_ms = []
        vae_ms = [0.0]
        te_peak_mb = [0.0]
        dit_peak_mb = [0.0]
        vae_peak_mb = [0.0]
        dit_started = [False]
        pass_counter = [0]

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
            nonlocal dit_on_cpu
            if not dit_started[0]:
                dit_started[0] = True
                if dit_on_cpu:
                    pipe.dit.to("cuda")
                    dit_on_cpu = False
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            if ctrl is not None:
                ctrl.cur_step = pass_counter[0] // 2
            pass_counter[0] += 1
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

        tea_kwargs = {}
        if cfg["tea_thresh"] is not None:
            tea_kwargs = {"tea_cache_l1_thresh": cfg["tea_thresh"], "tea_cache_model_id": "Wan2.1-T2V-1.3B"}

        torch.cuda.synchronize()
        t_start = time.perf_counter()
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

        sheet_path = RESULTS_DIR / f"frames_{cfg['id']}.png"
        _save_contact_sheet(video_frames, sheet_path)

        if ref_frames is None:
            ref_frames = video_frames
            fid = {"psnr_db": 99.99, "ssim": 1.0, "mae_uint8": 0.0}
        else:
            fid = compute_video_fidelity(ref_frames, video_frames)

        dit_total_s = sum(dit_step_ms) / 1000.0
        row = {
            "id": cfg["id"],
            "label": cfg["label"],
            "total_e2e_s": round(total_s, 2),
            "text_enc_s": round(te_ms[0] / 1000.0, 2),
            "dit_total_s": round(dit_total_s, 2),
            "dit_per_step_ms": round(dit_total_s / num_steps * 1000.0, 1),
            "vae_decode_s": round(vae_ms[0] / 1000.0, 2),
            "dit_peak_vram_mb": round(dit_peak_mb[0], 1),
            "te_peak_vram_mb": round(te_peak_mb[0], 1),
            "vae_peak_vram_mb": round(vae_peak_mb[0], 1),
            "global_peak_vram_mb": round(max(te_peak_mb[0], dit_peak_mb[0], vae_peak_mb[0]), 1),
            "sparse_attn_calls": ctrl.sparse_calls if ctrl else 0,
            "dense_attn_calls": ctrl.dense_calls if ctrl else 0,
            "psnr_db": fid["psnr_db"],
            "ssim": fid["ssim"],
            "mae_uint8": fid["mae_uint8"],
            "contact_sheet": sheet_path.name,
        }
        e2e_rows.append(row)
        print(
            f"  DONE {cfg['id']}: E2E={row['total_e2e_s']:.2f}s (DiT={row['dit_total_s']:.2f}s, "
            f"{row['dit_per_step_ms']:.1f}ms/step) | GlobalVRAM={row['global_peak_vram_mb']/1024:.2f}GB "
            f"(DiT={row['dit_peak_vram_mb']/1024:.2f}GB) | PSNR={row['psnr_db']}dB SSIM={row['ssim']:.4f}"
        )

        if ctrl is not None:
            ctrl.detach()
        restore_fast_wan_ops(pipe.dit)
        pipe.text_encoder.forward = orig_te_fwd
        pipe.model_fn = orig_model_fn
        pipe.vae.decode = orig_vae_dec
        del offloader, video_frames
        reset_cuda_memory_stats()

    del pipe_std, pipe_low
    reset_cuda_memory_stats()

    base_e2e = e2e_rows[0]["total_e2e_s"]
    base_dit = e2e_rows[0]["dit_total_s"]
    for r in e2e_rows:
        r["e2e_speedup"] = round(base_e2e / max(r["total_e2e_s"], 1e-6), 3)
        r["dit_speedup"] = round(base_dit / max(r["dit_total_s"], 1e-6), 3)
    return e2e_rows


def main():
    kernel_rows = run_attention_kernel_scaling_bench()
    e2e_rows = run_e2e_sparse_stack_bench(num_frames=21, num_steps=25, seed=42)
    out = {
        "hardware": {
            "device_name": torch.cuda.get_device_name(0),
            "compute_capability": list(torch.cuda.get_device_capability(0)),
            "torch_version": torch.__version__,
            "triton_available": TRITON_AVAILABLE,
        },
        "attention_kernel_scaling": kernel_rows,
        "e2e_sparse_stack": e2e_rows,
    }
    save_path = RESULTS_DIR / "phase3_sparse_attention_stack.json"
    save_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Phase 3 results -> {save_path}")


if __name__ == "__main__":
    main()
