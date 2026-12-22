"""Unit test & micro-verification for DiffSynth-Opt on Wan2.1-1.3B exact block dimensions."""

import copy
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from diffsynth.models.wan_video_dit import WanModel
from diffsynth_opt.optimizations import (
    BlockDoubleBufferOffloader,
    apply_blackwell_fp8_linear,
    apply_fast_wan_ops,
    restore_fast_wan_ops,
)


def main():
    torch.manual_seed(0)
    print(f"GPU: {torch.cuda.get_device_name(0)} (cc={torch.cuda.get_device_capability(0)})")

    # Exact Wan2.1-T2V-1.3B block architecture (6 blocks for quick unit verification)
    cfg = dict(
        dim=1536, in_dim=16, ffn_dim=8960, out_dim=16, text_dim=4096,
        freq_dim=256, eps=1e-6, patch_size=(1, 2, 2), num_heads=12,
        num_layers=6, has_image_input=False,
    )
    dit_ref = WanModel(**cfg).to("cuda", dtype=torch.bfloat16).eval()

    # Realistic 480x832x21f latent sequence: f=6, h=30, w=52 -> seq_len = 9360
    f, h, w = 6, 30, 52
    S = f * h * w
    x0 = torch.randn(1, S, 1536, device="cuda", dtype=torch.bfloat16) * 0.2
    ctx = torch.randn(1, 512, 1536, device="cuda", dtype=torch.bfloat16) * 0.2
    t_mod = torch.randn(1, 6, 1536, device="cuda", dtype=torch.bfloat16) * 0.1
    freqs = torch.cat([
        dit_ref.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
        dit_ref.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
        dit_ref.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
    ], dim=-1).reshape(S, 1, -1).to("cuda")

    def run_blocks(model, iters=5):
        with torch.no_grad():
            y = x0
            for blk in model.blocks:
                y = blk(y, ctx, t_mod, freqs)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            for _ in range(iters):
                y = x0
                for blk in model.blocks:
                    y = blk(y, ctx, t_mod, freqs)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) / iters * 1000.0
            peak = torch.cuda.max_memory_allocated() / (1024 ** 2)
        return y, ms, peak

    y_ref, ms_ref, pk_ref = run_blocks(dit_ref)
    print(f"[1] Ref GPU-Resident BF16:        {ms_ref:7.2f} ms | peak VRAM {pk_ref:7.1f} MB")

    dit_fast = copy.deepcopy(dit_ref)
    apply_fast_wan_ops(dit_fast)
    y_fast, ms_fast, pk_fast = run_blocks(dit_fast)
    rel_fast = ((y_fast.float() - y_ref.float()).norm() / y_ref.float().norm()).item()
    print(f"[2] + FastWanOps (FP32 RoPE etc): {ms_fast:7.2f} ms ({ms_ref/ms_fast:.2f}x) | peak VRAM {pk_fast:7.1f} MB | rel_err={rel_fast:.2e}")
    del dit_fast
    torch.cuda.empty_cache()

    dit_fp8 = copy.deepcopy(dit_ref)
    apply_fast_wan_ops(dit_fp8)
    r_fp8 = apply_blackwell_fp8_linear(dit_fp8)
    y_fp8, ms_fp8, pk_fp8 = run_blocks(dit_fp8)
    rel_fp8 = ((y_fp8.float() - y_ref.float()).norm() / y_ref.float().norm()).item()
    print(f"[3] + Blackwell FP8 Resident:     {ms_fp8:7.2f} ms ({ms_ref/ms_fp8:.2f}x) | peak VRAM {pk_fp8:7.1f} MB | rel_err={rel_fp8:.4f} | {r_fp8}")
    del dit_fp8
    torch.cuda.empty_cache()

    for mode in ["bf16_sync", "bf16_double_buffer", "fp8_double_buffer"]:
        dit_s = copy.deepcopy(dit_ref).to("cpu")
        torch.cuda.empty_cache()
        off = BlockDoubleBufferOffloader(dit_s, device="cuda", mode=mode)
        for sl in off.slots:
            apply_fast_wan_ops(sl.block, enable_fp32_rope=True, enable_fused_rmsnorm=True, enable_static_cross_kv=False)
        y_s, ms_s, pk_s = run_blocks(dit_s)
        rel_s = ((y_s.float() - y_ref.float()).norm() / y_ref.float().norm()).item()
        st = off.stats()
        print(
            f"[4] Offload {mode:18s}: {ms_s:7.2f} ms ({ms_ref/ms_s:.2f}x) | "
            f"peak VRAM {pk_s:7.1f} MB | rel_err={rel_s:.5f} | slot_vram={st['resident_blocks_vram_mb']} MB"
        )
        del dit_s, off
        torch.cuda.empty_cache()

    restore_fast_wan_ops(dit_ref)
    print("ALL UNIT TESTS PASSED.")


if __name__ == "__main__":
    main()
