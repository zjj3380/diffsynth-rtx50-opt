"""Scientific 3D Spatiotemporal Attention Sparsity Profiler on Pretrained Wan2.1-T2V-1.3B.

Measures real attention mass concentration across:
  - Denoising timesteps (early global structure vs middle vs late fine texture)
  - All 30 DiT layers (layer-wise sparsity profile)
  - Routing schemes: 1D Raster Top-K vs 3D Spatiotemporal Tile Top-K vs Pure 3D Local Window
Uses exact softmax attention weights on sampled query tiles (zero approximation of ground-truth mass).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from diffsynth.core import ModelConfig
from diffsynth.pipelines.wan_video import WanVideoPipeline
from diffsynth_opt.profiler import reset_cuda_memory_stats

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


def build_3d_tile_permutation(f: int, h: int, w: int, bt: int = 1, bh: int = 5, bw: int = 13, device="cuda"):
    """Permute (f, h, w) raster indices into contiguous 3D spatiotemporal tiles (bt, bh, bw).

    For Wan2.1 480x832x21f (f=6, h=30, w=52):
      bt=1, bh=5, bw=13 -> tile_size=65, grid=(6, 6, 4) = 144 3D tiles (exact divisor, zero padding!).
      bt=2, bh=6, bw=13 -> tile_size=156, grid=(3, 5, 4) = 60 3D tiles (exact divisor, zero padding!).
    """
    assert f % bt == 0 and h % bh == 0 and w % bw == 0
    tf, th, tw = f // bt, h // bh, w // bw
    idx = torch.arange(f * h * w, device=device).view(f, h, w)
    perm = idx.view(tf, bt, th, bh, tw, bw).permute(0, 2, 4, 1, 3, 5).reshape(-1)
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(f * h * w, device=device)
    # 3D tile coordinates for local-window baseline
    coords = torch.stack(
        torch.meshgrid(
            torch.arange(tf, device=device),
            torch.arange(th, device=device),
            torch.arange(tw, device=device),
            indexing="ij",
        ),
        dim=-1,
    ).reshape(-1, 3).float()
    return perm, inv_perm, (tf, th, tw), coords


@torch.no_grad()
def measure_attention_sparsity_for_qkv(
    q: torch.Tensor,  # (1, H, S, D)
    k: torch.Tensor,  # (1, H, S, D)
    perm_3d: torch.Tensor,
    tile_size: int = 65,
    coords_3d: torch.Tensor | None = None,
    keep_ratios: tuple[float, ...] = (0.10, 0.20, 0.30, 0.40, 0.50),
    sample_q_tiles: int = 24,
) -> dict:
    """Exact softmax attention-mass recall for 1D-Raster Top-K, 3D-Tile Top-K, Oracle Top-K, and Local-3D."""
    _, H, S, D = q.shape
    N_tiles = S // tile_size
    scale = 1.0 / math.sqrt(D)

    # Sample evenly spaced query tiles across spacetime to measure exact softmax weights fast & cleanly
    q_tile_ids = torch.linspace(0, N_tiles - 1, steps=min(sample_q_tiles, N_tiles), device=q.device).long()
    M_s = q_tile_ids.numel()

    def _eval_ordering(q_ord: torch.Tensor, k_ord: torch.Tensor, eval_local: bool = False):
        # q_ord, k_ord: (H, N_tiles, tile_size, D)
        q_bar = q_ord.mean(dim=2)  # (H, N_tiles, D)
        k_bar = k_ord.mean(dim=2)  # (H, N_tiles, D)
        coarse = torch.bmm(q_bar[:, q_tile_ids, :], k_bar.transpose(1, 2)) * scale  # (H, M_s, N_tiles)

        # Exact token-level softmax mass summed per key tile: (H, M_s, N_tiles)
        # Compute exact scores for sampled query tokens against ALL S key tokens
        # Shape: (H, M_s * tile_size, D) @ (H, D, S) -> (H, M_s * tile_size, S)
        q_samp = q_ord[:, q_tile_ids].reshape(H, M_s * tile_size, D)
        k_flat = k_ord.reshape(H, S, D)
        logits = torch.bmm(q_samp, k_flat.transpose(1, 2)).float() * scale
        probs = torch.softmax(logits, dim=-1)  # exact attention probability distribution
        # Sum probability mass inside each key tile, averaged across tokens inside each query tile
        tile_mass = probs.view(H, M_s, tile_size, N_tiles, tile_size).sum(dim=-1).mean(dim=2)  # (H, M_s, N_tiles)

        # Recall at each keep_ratio
        recalls_pred = {}
        recalls_oracle = {}
        recalls_local = {}

        # Always include diagonal self-tile in coarse routing
        coarse_diag = coarse.clone()
        ar_m = torch.arange(M_s, device=q.device)
        coarse_diag[:, ar_m, q_tile_ids] = 1e4

        if eval_local and coords_3d is not None:
            dist2 = torch.cdist(coords_3d[q_tile_ids], coords_3d, p=2)  # (M_s, N_tiles)
            local_order = torch.argsort(dist2, dim=-1)  # nearest 3D tiles first

        for r in keep_ratios:
            K = max(1, int(round(N_tiles * r)))
            # Dynamic coarse-routing Top-K
            top_idx = coarse_diag.topk(K, dim=-1).indices  # (H, M_s, K)
            recalls_pred[f"{r:.2f}"] = float(tile_mass.gather(-1, top_idx).sum(dim=-1).mean().item())
            # Oracle upper bound (true Top-K tiles)
            orc_idx = tile_mass.topk(K, dim=-1).indices
            recalls_oracle[f"{r:.2f}"] = float(tile_mass.gather(-1, orc_idx).sum(dim=-1).mean().item())
            if eval_local and coords_3d is not None:
                loc_idx = local_order[:, :K].unsqueeze(0).expand(H, -1, -1)
                recalls_local[f"{r:.2f}"] = float(tile_mass.gather(-1, loc_idx).sum(dim=-1).mean().item())

        # Normalized entropy of tile mass (0 = pure 1-tile delta, 1 = uniform dense)
        p_clamped = tile_mass.clamp(min=1e-9)
        norm_ent = float((-(p_clamped * p_clamped.log()).sum(dim=-1) / math.log(N_tiles)).mean().item())
        return recalls_pred, recalls_oracle, recalls_local, norm_ent

    q_1d = q[0].view(H, N_tiles, tile_size, D)
    k_1d = k[0].view(H, N_tiles, tile_size, D)
    pred_1d, orc_1d, _, ent_1d = _eval_ordering(q_1d, k_1d, eval_local=False)

    q_3d = q[0, :, perm_3d, :].view(H, N_tiles, tile_size, D)
    k_3d = k[0, :, perm_3d, :].view(H, N_tiles, tile_size, D)
    pred_3d, orc_3d, loc_3d, ent_3d = _eval_ordering(q_3d, k_3d, eval_local=True)

    return {
        "pred_1d_recall": pred_1d,
        "oracle_1d_recall": orc_1d,
        "pred_3d_recall": pred_3d,
        "oracle_3d_recall": orc_3d,
        "local_3d_recall": loc_3d,
        "norm_entropy_1d": round(ent_1d, 4),
        "norm_entropy_3d": round(ent_3d, 4),
    }


def main():
    reset_cuda_memory_stats()
    print("=== Analyzing Real 3D Spatiotemporal Attention Sparsity on Wan2.1-T2V-1.3B ===")

    t5_vram = {
        "offload_dtype": torch.bfloat16, "offload_device": "cpu",
        "onload_dtype": torch.bfloat16, "onload_device": "cuda",
        "preparing_dtype": torch.bfloat16, "preparing_device": "cuda",
        "computation_dtype": torch.bfloat16, "computation_device": "cuda",
    }
    vae_vram = dict(t5_vram)
    dit_vram = dict(t5_vram)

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
        vram_limit=14.5,
    )

    f, h, w = 6, 30, 52
    perm_3d, _, grid_3d, coords_3d = build_3d_tile_permutation(f, h, w, bt=1, bh=5, bw=13, device="cuda")

    # Instrument SelfAttention.attn (AttentionModule) on positive CFG pass at steps [0, 6, 12, 18, 24]
    target_steps = {0, 6, 12, 18, 24}
    state = {"call_idx": 0, "records": []}

    # Wrap model_fn to track exact denoising step & positive/negative pass
    orig_model_fn = pipe.model_fn
    def tracked_model_fn(*args, **kwargs):
        # Each denoising step invokes model_fn twice: even=positive, odd=negative
        step_id = state["call_idx"] // 2
        is_pos = (state["call_idx"] % 2 == 0)
        state["cur_step"] = step_id
        state["cur_is_pos"] = is_pos
        state["call_idx"] += 1
        return orig_model_fn(*args, **kwargs)
    pipe.model_fn = tracked_model_fn

    # Also use lossless cuDNN FMHA during the profiling pass so 25-step collection completes fast
    from diffsynth_opt.sparse_attention import WanSparseAttentionController
    ctrl_cdn = WanSparseAttentionController(mode="cudnn_dense")
    ctrl_cdn.attach(pipe.dit)

    hooks = []
    for blk_idx, blk in enumerate(pipe.dit.blocks):
        raw_blk = blk.module if hasattr(blk, "module") else blk
        attn_mod = raw_blk.self_attn.attn

        def make_hook(layer_id: int):
            def _pre(_mod, inputs):
                if state.get("cur_is_pos") and state.get("cur_step") in target_steps:
                    q_in, k_in, _v_in = inputs
                    # Shape in Wan AttentionModule is (1, S, H*D) -> (1, H, S, D)
                    q_h = rearrange(q_in, "b s (n d) -> b n s d", n=12)
                    k_h = rearrange(k_in, "b s (n d) -> b n s d", n=12)
                    stats = measure_attention_sparsity_for_qkv(
                        q_h, k_h, perm_3d, tile_size=65, coords_3d=coords_3d,
                    )
                    stats["step"] = state["cur_step"]
                    stats["layer"] = layer_id
                    state["records"].append(stats)
            return _pre

        hooks.append(attn_mod.register_forward_pre_hook(make_hook(blk_idx)))

    t0 = time.perf_counter()
    _ = pipe(
        prompt=BENCH_PROMPT,
        negative_prompt=NEG_PROMPT,
        seed=42,
        height=480,
        width=832,
        num_frames=21,
        num_inference_steps=25,
        cfg_scale=5.0,
        tiled=True,
        progress_bar_cmd=lambda x: x,
    )
    dt = time.perf_counter() - t0
    for hk in hooks:
        hk.remove()

    # Aggregate summary by step and overall
    recs = state["records"]
    print(f"Collected {len(recs)} (step, layer) real attention maps in {dt:.1f}s.")
    by_step = {}
    for st in sorted(target_steps):
        sub = [r for r in recs if r["step"] == st]
        by_step[str(st)] = {
            "pred_3d_keep30": round(float(np.mean([r["pred_3d_recall"]["0.30"] for r in sub])), 4),
            "pred_1d_keep30": round(float(np.mean([r["pred_1d_recall"]["0.30"] for r in sub])), 4),
            "local_3d_keep30": round(float(np.mean([r["local_3d_recall"]["0.30"] for r in sub])), 4),
            "oracle_3d_keep30": round(float(np.mean([r["oracle_3d_recall"]["0.30"] for r in sub])), 4),
            "norm_entropy_3d": round(float(np.mean([r["norm_entropy_3d"] for r in sub])), 4),
        }
        print(f"  Step {st:2d}: 3D-Dyn@30%={by_step[str(st)]['pred_3d_keep30']:.4f} | "
              f"1D-Dyn@30%={by_step[str(st)]['pred_1d_keep30']:.4f} | "
              f"Local3D@30%={by_step[str(st)]['local_3d_keep30']:.4f} | "
              f"Oracle@30%={by_step[str(st)]['oracle_3d_keep30']:.4f} | Ent={by_step[str(st)]['norm_entropy_3d']:.4f}")

    overall = {}
    for k_name in ["pred_3d_recall", "pred_1d_recall", "local_3d_recall", "oracle_3d_recall"]:
        overall[k_name] = {
            kr: round(float(np.mean([r[k_name][kr] for r in recs])), 4)
            for kr in ["0.10", "0.20", "0.30", "0.40", "0.50"]
        }
    print("Overall attention mass recall across all 5 steps x 30 layers:")
    print(json.dumps(overall, indent=2))

    out_path = RESULTS_DIR / "phase3_attention_sparsity_audit.json"
    out_path.write_text(
        json.dumps(
            {
                "grid_3d": list(grid_3d),
                "tile_size": 65,
                "sampled_steps": sorted(list(target_steps)),
                "summary_by_step": by_step,
                "overall_recall_curves": overall,
                "per_step_layer_records": recs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved sparsity audit -> {out_path}")


if __name__ == "__main__":
    main()
