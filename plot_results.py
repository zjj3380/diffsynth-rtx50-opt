"""Generate publication-grade engineering charts for Topic 3.3 (DiffSynth-Studio on RTX 5060 Ti 16GB)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 160,
})


def plot_phase1(p1: dict) -> None:
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    # Figure 1: Hardware Ledger (Submodule share) + Tight-VRAM Streaming Offload Showdown
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.9), gridspec_kw={"width_ratios": [1.0, 1.65]})

    # (a) Submodule compute breakdown
    ax = axes[0]
    sub = p1["dit_submodule_ledger"]
    order = ["self_attn", "ffn", "cross_attn", "norm_gate"]
    labels = ["3D Self-Attn\n(RoPE+SDPA+QKV)", "FFN MLP\n(1536->8960->1536)", "Cross-Attn\n(Text K/V+Q/O)", "LayerNorm &\nModulation"]
    vals = [sub[k]["total_ms"] for k in order if k in sub]
    pcts = [sub[k]["share_pct"] for k in order if k in sub]
    used_labels = [l for k, l in zip(order, labels) if k in sub]
    colors = ["#2563EB", "#EA580C", "#0D9488", "#64748B"][:len(vals)]

    y_pos = np.arange(len(vals))
    bars = ax.barh(y_pos, vals, color=colors, height=0.56, edgecolor="white", linewidth=1.2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(used_labels)
    ax.invert_yaxis()
    ax.set_xlabel("CUDA Time per 30-Block Pass (ms)")
    ax.set_title("(a) Wan2.1-1.3B DiT Submodule Ledger (S=9,360)")
    ax.set_xlim(0, max(vals) * 1.35)
    for bar, v, p in zip(bars, vals, pcts):
        ax.text(v + max(vals) * 0.025, bar.get_y() + bar.get_height() / 2,
                f"{v:.1f} ms ({p:.1f}%)", va="center", fontsize=9.5, fontweight="bold")

    # (b) Streaming offload showdown (latency vs peak VRAM)
    ax2 = axes[1]
    rows = p1["dit_streaming_ablation"]
    short_map = {
        "GPU_Resident_BF16_Baseline": "Resident BF16 (Ref)",
        "GPU_Resident_FastWanOps": "Resident +FastOps",
        "GPU_Resident_FastWanOps_BlackwellFP8": "Resident +BW FP8",
        "Offload_Upstream_Legacy_BF16": "Upstream Legacy",
        "Offload_Upstream_FastPrefetch_Default64MB": "Upstream Fast (64M)",
        "Offload_Upstream_FastPrefetch_Tuned1MB_Pinned": "Upstream Fast (1M+Pin)",
        "Offload_Ours_PackedPinned_BF16_Sync": "Ours Packed Sync",
        "Offload_Ours_DoubleBuffer_BF16_Async": "Ours 2-Slot BF16",
        "Offload_Ours_DoubleBuffer_FP8_Blackwell": "Ours 2-Slot FP8",
    }
    xs = np.arange(len(rows))
    ms_vals = [r["step_ms"] for r in rows]
    vram_vals = [r["peak_vram_alloc_mb"] / 1024.0 for r in rows]
    bar_colors = []
    for r in rows:
        if "Ours" in r["config"]:
            bar_colors.append("#047857" if "FP8" in r["config"] else "#10B981")
        elif "Upstream" in r["config"]:
            bar_colors.append("#DC2626")
        else:
            bar_colors.append("#2563EB")

    bars2 = ax2.bar(xs, ms_vals, color=bar_colors, width=0.58, alpha=0.9)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([short_map.get(r["config"], r["config"]) for r in rows], fontsize=8.4, rotation=32, ha="right")
    ax2.set_ylabel("30-Block Forward Latency (ms, lower is better)")
    ax2.set_title("(b) Resident vs Tight-VRAM Streaming Offload (RTX 5060 Ti)")
    ax2.set_ylim(0, max(ms_vals) * 1.30)
    for b, m in zip(bars2, ms_vals):
        ax2.text(b.get_x() + b.get_width() / 2, m + max(ms_vals) * 0.015,
                 f"{m:.0f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(xs, vram_vals, color="#0F172A", marker="o", linewidth=2.0, markersize=6, zorder=5)
    ax2_r.set_ylabel("Peak Allocated VRAM (GB)", color="#0F172A")
    ax2_r.set_ylim(0, max(vram_vals) * 1.42)
    ax2_r.grid(False)

    legend_handles = [
        Patch(facecolor="#2563EB", label="GPU-Resident"),
        Patch(facecolor="#DC2626", label="Upstream Offload"),
        Patch(facecolor="#10B981", label="Ours 2-Slot Ring"),
        Line2D([0], [0], color="#0F172A", marker="o", lw=2, label="Peak VRAM (GB)"),
    ]
    ax2.legend(handles=legend_handles, loc="upper right", ncol=2, fontsize=8.3, frameon=True)

    fig.suptitle("DiffSynth-Studio 2.2.5 on RTX 5060 Ti (16 GB Blackwell): Wan2.1-T2V-1.3B DiT Ledger & Streaming Offload", fontsize=12.5, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    out_p = RESULTS / "fig1_dit_ledger_and_offload.png"
    fig.savefig(out_p, dpi=180)
    plt.close(fig)
    print(f"Saved {out_p}")

    # Figure 2: Single-GPU 16GB LoRA Fine-Tuning Memory Boundary
    lora = p1.get("lora_training_boundary", [])
    if lora:
        fig, ax = plt.subplots(figsize=(9.2, 5.1))
        frames_list = sorted(list({r["video_frames"] for r in lora}))
        modes = ["no_ckpt", "grad_ckpt", "grad_ckpt_cpu_offload"]
        mode_labels = ["No Checkpointing", "Gradient Checkpointing", "Grad Ckpt + CPU Offload (upstream bug: 0 MB saved)"]
        mode_colors = ["#DC2626", "#2563EB", "#059669"]
        x = np.arange(len(frames_list))
        w = 0.25
        for idx, (m, ml, mc) in enumerate(zip(modes, mode_labels, mode_colors)):
            heights = []
            statuses = []
            steps = []
            for fr in frames_list:
                rec = next((r for r in lora if r["video_frames"] == fr and r["mode"] == m), None)
                if rec and rec["status"] == "OK":
                    heights.append(rec["peak_vram_alloc_mb"] / 1024.0)
                    statuses.append("OK")
                    steps.append(rec["step_sec"])
                else:
                    heights.append(15.93)
                    statuses.append("OOM")
                    steps.append(None)
            bars = ax.bar(x + (idx - 1) * w, heights, width=w, label=ml, color=mc, alpha=0.88,
                          hatch=["//" if s == "OOM" else "" for s in statuses], edgecolor="white")
            for b, h, s, st in zip(bars, heights, statuses, steps):
                txt = "OOM\n(>16G)" if s == "OOM" else f"{h:.2f}G\n({st:.1f}s)"
                ax.text(b.get_x() + b.get_width() / 2, h + 0.3, txt, ha="center", va="bottom",
                        fontsize=8.2, fontweight="bold", color="#991B1B" if s == "OOM" else "#1E293B")

        ax.axhline(15.93, color="#991B1B", linestyle="--", linewidth=1.3, label="RTX 5060 Ti 15.93 GB Ceiling")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{fr} Frames\n(480x832)" for fr in frames_list])
        ax.set_ylabel("Peak Allocated VRAM (GB)")
        ax.set_ylim(0, 18.6)
        ax.set_title("Wan2.1-T2V-1.3B LoRA (r=16) Single-GPU 16 GB Training Memory Boundary", pad=34)
        ax.legend(bbox_to_anchor=(0.5, 1.13), loc="upper center", ncol=2, fontsize=8.4, frameon=True)
        fig.tight_layout()
        out_p2 = RESULTS / "fig2_lora_16gb_boundary.png"
        fig.savefig(out_p2, dpi=180)
        plt.close(fig)
        print(f"Saved {out_p2}")


def plot_phase2(p2: dict) -> None:
    rows = p2["e2e_ablation"]
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.7), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # (a) End-to-End Stage Breakdown Stacked Bar (TextEnc / DiT / VAE)
    ax = axes[0]
    y = np.arange(len(rows))
    te = [r["text_enc_s"] for r in rows]
    dit = [r["dit_total_s"] for r in rows]
    vae = [r["vae_decode_s"] for r in rows]
    other = [max(0.0, r["total_e2e_s"] - (r["text_enc_s"] + r["dit_total_s"] + r["vae_decode_s"])) for r in rows]

    ax.barh(y, te, color="#6366F1", height=0.56, label="UMT5-XXL Text Enc")
    ax.barh(y, dit, left=te, color="#2563EB", height=0.56, label="DiT Denoising (25 steps)")
    left2 = [a + b for a, b in zip(te, dit)]
    ax.barh(y, vae, left=left2, color="#0D9488", height=0.56, label="3D VAE Decode")
    left3 = [a + b for a, b in zip(left2, vae)]
    ax.barh(y, other, left=left3, color="#CBD5E1", height=0.56, label="Offload Swap / Overhead")

    ax.set_yticks(y)
    ax.set_yticklabels([r["label"] for r in rows], fontsize=9.2)
    ax.invert_yaxis()
    ax.set_xlabel("End-to-End Generation Latency (s, lower is better)")
    ax.set_title("(a) End-to-End Stage Latency (480x832, 21f)")
    max_t = max(r["total_e2e_s"] for r in rows)
    ax.set_xlim(0, max_t * 1.32)
    for idx, r in enumerate(rows):
        ax.text(r["total_e2e_s"] + max_t * 0.018, idx,
                f"{r['total_e2e_s']:.1f}s ({r['e2e_speedup']:.2f}x)", va="center", fontsize=8.8, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.2, frameon=True)

    # (b) Pareto Frontier: Global Peak VRAM vs E2E Latency, colored by SSIM
    ax2 = axes[1]
    lat = [r["total_e2e_s"] for r in rows]
    vram = [r["global_peak_vram_mb"] / 1024.0 for r in rows]
    ssims = [r["ssim"] for r in rows]

    # Plot Pareto frontier connecting non-dominated Latency-VRAM points (C4 -> C6 -> C5)
    pareto_ids = ["C4_Stacked_Fast_FP8_Tea008", "C6_LowVRAM_FP8_DB_Tea008", "C5_LowVRAM_BF16_DB"]
    p_pts = [(r["total_e2e_s"], r["global_peak_vram_mb"] / 1024.0) for r in rows if r["id"] in pareto_ids]
    p_pts.sort(key=lambda t: t[0])
    if len(p_pts) >= 2:
        ax2.plot([p[0] for p in p_pts], [p[1] for p in p_pts], linestyle="--", color="#059669",
                 linewidth=1.8, alpha=0.85, zorder=2, label="Latency-VRAM Pareto Frontier")

    sc = ax2.scatter(lat, vram, c=ssims, cmap="viridis", vmin=max(0.80, min(ssims) - 0.02), vmax=1.0,
                     s=185, edgecolors="#0F172A", linewidth=1.4, zorder=4)
    cb = fig.colorbar(sc, ax=ax2, pad=0.02)
    cb.set_label("Frame-Avg SSIM vs BF16 Ref")

    # Hand-tuned collision-free offsets per config ID
    offset_map = {
        "C0_Baseline_BF16": (-46, -42),
        "C1_FastWanOps": (-22, 18),
        "C2_Blackwell_FP8": (-10, 18),
        "C3_TeaCache_008": (12, -38),
        "C4_Stacked_Fast_FP8_Tea008": (-8, 18),
        "C5_LowVRAM_BF16_DB": (-18, 18),
        "C6_LowVRAM_FP8_DB_Tea008": (16, 12),
    }
    for idx, r in enumerate(rows):
        dx, dy = offset_map.get(r["id"], (8, 8))
        psnr_str = "Ref" if r["psnr_db"] >= 99.0 else f"{r['psnr_db']:.1f}dB"
        ax2.annotate(
            f"{r['id'].split('_')[0]} ({psnr_str})\nDiT {r['dit_peak_vram_mb']/1024:.1f}G",
            (lat[idx], vram[idx]),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=8.1, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#64748B", alpha=0.92),
            arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.9, shrinkA=0, shrinkB=5),
            zorder=5,
        )

    ax2.set_xlabel("End-to-End Latency (s, lower is better)")
    ax2.set_ylabel("Global Peak Allocated VRAM (GB, lower is better)")
    ax2.set_title("(b) Pareto Frontier: Latency vs Global Peak VRAM")
    ax2.set_xlim(min(lat) * 0.80, max(lat) * 1.18)
    ax2.set_ylim(0, max(vram) * 1.32)
    ax2.legend(loc="center right", fontsize=8.3, frameon=True)

    fig.suptitle("Wan2.1-T2V-1.3B End-to-End Optimization Ablation on RTX 5060 Ti 16 GB (Seed=42)", fontsize=12.5, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.945], w_pad=2.5)
    out_p = RESULTS / "fig3_e2e_pareto_frontier.png"
    fig.savefig(out_p, dpi=180)
    plt.close(fig)
    print(f"Saved {out_p}")

    # Figure 4: Visual Side-by-Side Keyframe Grid across key configs
    pick_ids = ["C0_Baseline_BF16", "C2_Blackwell_FP8", "C4_Stacked_Fast_FP8_Tea008", "C6_LowVRAM_FP8_DB_Tea008"]
    avail = [r for r in rows if r["id"] in pick_ids and (RESULTS / r["contact_sheet"]).exists()]
    if avail:
        fig, axes = plt.subplots(len(avail), 1, figsize=(13.0, 2.35 * len(avail)))
        if len(avail) == 1:
            axes = [axes]
        for ax, r in zip(axes, avail):
            img = Image.open(RESULTS / r["contact_sheet"])
            ax.imshow(img)
            ax.axis("off")
            psnr_str = "BF16 Reference" if r["psnr_db"] >= 99.0 else f"PSNR={r['psnr_db']:.2f} dB, SSIM={r['ssim']:.4f}"
            ax.set_title(
                f"{r['label']}  |  E2E: {r['total_e2e_s']:.1f}s ({r['e2e_speedup']:.2f}x)  |  "
                f"Global Peak VRAM: {r['global_peak_vram_mb']/1024:.2f} GB (DiT: {r['dit_peak_vram_mb']/1024:.2f} GB)  |  {psnr_str}",
                fontsize=10.2, loc="left", pad=4,
            )
        fig.suptitle("Visual Fidelity Verification: Keyframes (t = 0, 5, 10, 15, 20) — Identical Seed=42", fontsize=12, fontweight="bold", y=0.995)
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        out_v = RESULTS / "fig4_visual_comparison.png"
        fig.savefig(out_v, dpi=160)
        plt.close(fig)
        print(f"Saved {out_v}")


def plot_phase3(sp_audit: dict | None, p3: dict | None) -> None:
    # Figure 5: 3D Spatiotemporal Attention Sparsity Analysis + Kernel Scaling (21f / 49f / 81f)
    if sp_audit is not None and p3 is not None:
        fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), gridspec_kw={"width_ratios": [1.15, 1.0, 1.15]})

        # (a) Layer x Timestep Attention Concentration Heatmap (3D-Dyn Recall @ 30% keep)
        ax = axes[0]
        steps = sp_audit["sampled_steps"]
        mat = np.zeros((len(steps), 30), dtype=np.float64)
        for rec in sp_audit["per_step_layer_records"]:
            si = steps.index(rec["step"])
            mat[si, rec["layer"]] = rec["pred_3d_recall"]["0.30"] * 100.0
        im = ax.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=60.0, vmax=98.0)
        ax.set_yticks(np.arange(len(steps)))
        ax.set_yticklabels([f"Step {s}" for s in steps])
        ax.set_xticks([0, 5, 10, 15, 20, 25, 29])
        ax.set_xlabel("DiT Layer Index (0..29)")
        ax.set_title("(a) 3D-Cube Attention Recall @ 30% Keep (%)")
        cb = fig.colorbar(im, ax=ax, pad=0.02)
        cb.set_label("Attention Mass Captured (%)")

        # (b) Routing Recall Curves: Dynamic 3D-Cube vs 1D-Raster vs Local-3D vs Oracle
        ax2 = axes[1]
        curves = sp_audit["overall_recall_curves"]
        krs = [10, 20, 30, 40, 50]
        keys = ["0.10", "0.20", "0.30", "0.40", "0.50"]
        ax2.plot(krs, [curves["oracle_3d_recall"][k] * 100 for k in keys], "--", color="#64748B", lw=1.8, marker="s", ms=5, label="Oracle 3D Upper Bound")
        ax2.plot(krs, [curves["pred_3d_recall"][k] * 100 for k in keys], "-", color="#059669", lw=2.4, marker="o", ms=6, label="Ours: Dynamic 3D-Cube Top-K")
        ax2.plot(krs, [curves["pred_1d_recall"][k] * 100 for k in keys], "-", color="#2563EB", lw=1.9, marker="^", ms=5.5, label="1D Raster Top-K")
        ax2.plot(krs, [curves["local_3d_recall"][k] * 100 for k in keys], ":", color="#DC2626", lw=2.0, marker="x", ms=6, label="Static 3D Local Window")
        ax2.set_xlabel("Retained Key/Value Blocks (%)")
        ax2.set_ylabel("Captured Softmax Mass (%)")
        ax2.set_title("(b) Routing Quality (All 5 Steps x 30 Layers)")
        ax2.set_ylim(42, 100)
        ax2.legend(loc="lower right", fontsize=8.1, frameon=True)

        # (c) Operator Latency Scaling across 21f / 49f / 81f (Auto SDPA vs cuDNN vs Triton 3D-Sparse)
        ax3 = axes[2]
        krows = p3["attention_kernel_scaling"]
        x = np.arange(len(krows))
        w = 0.20
        auto_ms = [r["auto_sdpa_ms"] for r in krows]
        cdn_ms = [r["cudnn_fmha_ms"] for r in krows]
        tri35 = [r["triton_sparse"]["0.35"]["ms"] for r in krows]
        tri25 = [r["triton_sparse"]["0.25"]["ms"] for r in krows]

        b1 = ax3.bar(x - 1.5 * w, auto_ms, width=w, color="#DC2626", label="Upstream Auto SDPA")
        b2 = ax3.bar(x - 0.5 * w, cdn_ms, width=w, color="#2563EB", label="Strict cuDNN FMHA (Lossless)")
        b3 = ax3.bar(x + 0.5 * w, tri35, width=w, color="#10B981", label="Triton 128x64 (keep=35%)")
        b4 = ax3.bar(x + 1.5 * w, tri25, width=w, color="#047857", label="Triton 128x64 (keep=25%)")
        ax3.set_xticks(x)
        ax3.set_xticklabels([f"{r['video_frames']}f\n(S={r['tokens']:,})" for r in krows], fontsize=8.8)
        ax3.set_ylabel("Single-Layer 3D Self-Attn Latency (ms, log)")
        ax3.set_yscale("log")
        ax3.set_ylim(3, max(auto_ms) * 2.4)
        ax3.set_title("(c) Single-Layer Attention Kernel Scaling")
        for idx, (ba, bt) in enumerate(zip(b1, b4)):
            sp = krows[idx]["triton_sparse"]["0.25"]["speedup_vs_auto"]
            ax3.text(bt.get_x() + bt.get_width() / 2, bt.get_height() * 1.15, f"{sp:.1f}x", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#065F46")
        ax3.legend(loc="upper left", fontsize=7.8, frameon=True)

        fig.suptitle("Wan2.1-T2V-1.3B 3D Spatiotemporal Attention Sparsity & Fused Triton 128x64 Kernel on RTX 5060 Ti (sm_120)", fontsize=12.5, fontweight="bold", y=0.99)
        fig.tight_layout(rect=[0, 0, 1, 0.945])
        out5 = RESULTS / "fig5_sparse_3d_attention_analysis.png"
        fig.savefig(out5, dpi=180)
        plt.close(fig)
        print(f"Saved {out5}")

    # Figure 6: Full-Stack E2E Synergy (Auto SDPA -> cuDNN -> FP8 -> Triton 3D-Sparse -> TeaCache -> Sub-4GB)
    if p3 is not None and p3.get("e2e_sparse_stack"):
        rows = p3["e2e_sparse_stack"]
        fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.4), gridspec_kw={"width_ratios": [1.1, 1.1]})

        ax = axes[0]
        y = np.arange(len(rows))
        te = [r["text_enc_s"] for r in rows]
        dit = [r["dit_total_s"] for r in rows]
        vae = [r["vae_decode_s"] for r in rows]
        other = [max(0.0, r["total_e2e_s"] - (r["text_enc_s"] + r["dit_total_s"] + r["vae_decode_s"])) for r in rows]

        ax.barh(y, te, color="#6366F1", height=0.56, label="UMT5-XXL Text Enc")
        ax.barh(y, dit, left=te, color="#2563EB", height=0.56, label="DiT Denoising (25 steps)")
        left2 = [a + b for a, b in zip(te, dit)]
        ax.barh(y, vae, left=left2, color="#0D9488", height=0.56, label="3D VAE Decode")
        left3 = [a + b for a, b in zip(left2, vae)]
        ax.barh(y, other, left=left3, color="#CBD5E1", height=0.56, label="Offload / Overhead")

        ax.set_yticks(y)
        ax.set_yticklabels([r["label"] for r in rows], fontsize=9.0)
        ax.invert_yaxis()
        ax.set_xlabel("End-to-End Generation Time (s, lower is better)")
        ax.set_title("(a) Full-Stack Latency Breakdown (480x832, 21f)")
        max_t = max(r["total_e2e_s"] for r in rows)
        ax.set_xlim(0, max_t * 1.48)
        for idx, r in enumerate(rows):
            ax.text(r["total_e2e_s"] + max_t * 0.018, idx,
                    f"{r['total_e2e_s']:.1f}s ({r['e2e_speedup']:.2f}x | DiT {r['dit_speedup']:.2f}x)",
                    va="center", fontsize=8.3, fontweight="bold")
        ax.legend(bbox_to_anchor=(0.5, -0.22), loc="upper center", ncol=2, fontsize=8.0, frameon=True)

        ax2 = axes[1]
        lat = [r["total_e2e_s"] for r in rows]
        vram = [r["global_peak_vram_mb"] / 1024.0 for r in rows]
        ssims = [r["ssim"] for r in rows]

        sc = ax2.scatter(lat, vram, c=ssims, cmap="viridis", vmin=max(0.78, min(ssims) - 0.02), vmax=1.0,
                         s=195, edgecolors="#0F172A", linewidth=1.4, zorder=4)
        cb = fig.colorbar(sc, ax=ax2, pad=0.02)
        cb.set_label("Frame-Avg SSIM vs S0 BF16 Ref")

        offset_map = {
            "S0_Upstream_Baseline": (-22, -46),
            "S1_CuDNN_Lossless": (18, 16),
            "S2_CuDNN_BlackwellFP8": (16, -46),
            "S3_Triton3D_Sparse_FP8": (-52, 22),
            "S4_FullStack_16GB": (-12, -46),
            "S5_FullStack_Sub4GB": (22, 10),
        }
        for idx, r in enumerate(rows):
            dx, dy = offset_map.get(r["id"], (8, 8))
            psnr_str = "Ref" if r["psnr_db"] >= 99.0 else f"{r['psnr_db']:.1f}dB"
            ax2.annotate(
                f"{r['id'].split('_')[0]} ({psnr_str})\n{r['total_e2e_s']:.1f}s | {vram[idx]:.1f}G",
                (lat[idx], vram[idx]),
                xytext=(dx, dy), textcoords="offset points",
                fontsize=8.1, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#64748B", alpha=0.92),
                arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.9, shrinkA=0, shrinkB=5),
                zorder=5,
            )

        ax2.set_xlabel("End-to-End Latency (s, lower is better)")
        ax2.set_ylabel("Global Peak Allocated VRAM (GB, lower is better)")
        ax2.set_title("(b) Full-Stack Pareto: Latency vs Global Peak VRAM")
        ax2.set_xlim(min(lat) * 0.72, max(lat) * 1.18)
        ax2.set_ylim(0, max(vram) * 1.32)

        fig.suptitle("Full-Stack Synergy: cuDNN FMHA + Fused Triton 3D-Sparse + Blackwell FP8 + TeaCache + 2-Slot Ring", fontsize=12.2, fontweight="bold", y=0.985)
        fig.tight_layout(rect=[0, 0, 1, 0.945], w_pad=2.2)
        out6 = RESULTS / "fig6_full_stack_3x_frontier.png"
        fig.savefig(out6, dpi=180)
        plt.close(fig)
        print(f"Saved {out6}")

        # Figure 7: Visual Keyframes for S0, S1 (Lossless cuDNN), S3 (Triton 3D-Sparse+FP8), S4 (Full Stack 16GB), S5 (Sub-4GB Full Stack)
        pick = ["S0_Upstream_Baseline", "S1_CuDNN_Lossless", "S3_Triton3D_Sparse_FP8", "S4_FullStack_16GB", "S5_FullStack_Sub4GB"]
        avail = [r for r in rows if r["id"] in pick and (RESULTS / r["contact_sheet"]).exists()]
        if avail:
            fig, axes = plt.subplots(len(avail), 1, figsize=(13.0, 2.25 * len(avail)))
            if len(avail) == 1:
                axes = [axes]
            for ax, r in zip(axes, avail):
                ax.imshow(Image.open(RESULTS / r["contact_sheet"]))
                ax.axis("off")
                psnr_str = "BF16 Reference" if r["psnr_db"] >= 99.0 else f"PSNR={r['psnr_db']:.2f} dB, SSIM={r['ssim']:.4f}"
                ax.set_title(
                    f"{r['label']}  |  E2E: {r['total_e2e_s']:.1f}s ({r['e2e_speedup']:.2f}x, DiT {r['dit_speedup']:.2f}x)  |  "
                    f"Global Peak VRAM: {r['global_peak_vram_mb']/1024:.2f} GB  |  {psnr_str}",
                    fontsize=9.8, loc="left", pad=4,
                )
            fig.suptitle("Full-Stack Visual Fidelity Check: Keyframes (t = 0, 5, 10, 15, 20) — Seed=42", fontsize=12, fontweight="bold", y=0.995)
            fig.tight_layout(rect=[0, 0, 1, 0.97])
            out7 = RESULTS / "fig7_sparse_stack_visual_comparison.png"
            fig.savefig(out7, dpi=160)
            plt.close(fig)
            print(f"Saved {out7}")


def main():
    p1_path = RESULTS / "phase1_dit_offload_lora.json"
    p2_path = RESULTS / "phase2_e2e_ablation.json"
    sp_path = RESULTS / "phase3_attention_sparsity_audit.json"
    p3_path = RESULTS / "phase3_sparse_attention_stack.json"
    if p1_path.exists():
        plot_phase1(json.loads(p1_path.read_text(encoding="utf-8")))
    if p2_path.exists():
        plot_phase2(json.loads(p2_path.read_text(encoding="utf-8")))
    if sp_path.exists() or p3_path.exists():
        sp_d = json.loads(sp_path.read_text(encoding="utf-8")) if sp_path.exists() else None
        p3_d = json.loads(p3_path.read_text(encoding="utf-8")) if p3_path.exists() else None
        plot_phase3(sp_d, p3_d)


if __name__ == "__main__":
    main()
