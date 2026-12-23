# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "matplotlib",
#   "numpy",
# ]
# ///
"""
make_figures_part1.py — Publication-Grade 300 DPI Figures 1–3 from exp02 & exp03
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LAB_DIR = Path(__file__).resolve().parent.parent
RES_DIR = LAB_DIR / "results"
FIG_DIR = LAB_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

PALETTE = {
    "0.8B": "#2563EB",   # royal blue
    "2B":   "#D97706",   # amber
    "4B":   "#DC2626",   # crimson
    "teal": "#0D9488",
    "slate": "#475569",
    "purple": "#7C3AED",
}


def make_fig1(e3: dict):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), gridspec_kw={"width_ratios": [1.35, 1.15, 0.95]})
    scales = [
        ("Qwen/Qwen3.5-0.8B", "0.8B", "Qwen3.5-0.8B (18 DN + 6 FA)"),
        ("Qwen/Qwen3.5-2B",   "2B",   "Qwen3.5-2B (18 DN + 6 FA)"),
        ("Qwen/Qwen3.5-4B",   "4B",   "Qwen3.5-4B (24 DN + 8 FA)"),
    ]

    # Panel A: Spectral Hourglass across normalized depth
    ax = axes[0]
    for mid, key, lbl in scales:
        pl = e3[mid]["part_a_spectral_anatomy"]["per_layer"]
        n_tot = e3[mid]["n_layers"]
        depths = [x["layer"] / (n_tot - 1) for x in pl]
        e1 = [100.0 * x["top1_energy"] for x in pl]
        ax.plot(depths, e1, marker="o", markersize=4.5, lw=2.0, color=PALETTE[key], label=lbl, alpha=0.92)
    ax.axhspan(74, 83.5, color="#F1F5F9", alpha=0.7, zorder=0)
    ax.annotate("L0 Universal Sink:\n98.1% / 98.8% / 99.8%\n|cos(v₁)| = 1.000",
                xy=(0.0, 99.2), xytext=(0.11, 95.8),
                fontsize=8.3, fontweight="bold", color="#1E293B",
                arrowprops=dict(arrowstyle="->", color="#475569", lw=1.2),
                bbox=dict(boxstyle="round,pad=0.3", fc="#FFFBEB", ec="#D97706", lw=0.9))
    ax.text(0.45, 72.3, "Mid-layer semantic belly (EffRank_NoSink up to 16 / 128)", ha="center", fontsize=8.3, color="#475569", style="italic")
    ax.set_xlabel("Normalized Layer Depth (Layer / L_max)")
    ax.set_ylabel("Top-1 Singular Energy  σ₁² / ||S||_F²  (%)")
    ax.set_title("A. Universal 'Spectral Hourglass' Across 3 Scales")
    ax.set_ylim(70.5, 104.5)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.2, frameon=True, framealpha=0.94)

    # Panel B: Cross-domain alignment drop across modes k=1..4
    ax = axes[1]
    modes = [1, 2, 3, 4]
    for mid, key, _ in scales:
        pa = e3[mid]["part_a_spectral_anatomy"]
        cu = [pa["mode_alignment_u"][f"mode_{k}"] for k in modes]
        cv = [pa["mode_alignment_v"][f"mode_{k}"] for k in modes]
        ax.plot(modes, cv, marker="s", markersize=5.5, lw=2.1, color=PALETTE[key], label=f"{key} |cos(v_k)| (Value)")
        ax.plot(modes, cu, marker="o", markersize=4.5, lw=1.4, linestyle="--", color=PALETTE[key], alpha=0.65, label=f"{key} |cos(u_k)| (Key)")
    ax.axvspan(0.75, 1.35, color="#FEF2F2", alpha=0.8, zorder=0)
    ax.text(1.05, 0.56, "Rank-1 Sink\n(Domain-\nInvariant)", ha="center", fontsize=8.5, fontweight="bold", color="#991B1B")
    ax.set_xticks(modes)
    ax.set_xticklabels(["Mode 1\n(Sink)", "Mode 2", "Mode 3", "Mode 4"])
    ax.set_ylabel("Cross-Domain Singular Vector |cos| (8 Domains)")
    ax.set_title("B. Sharp Domain-Invariance Phase Boundary")
    ax.set_ylim(0.42, 1.01)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="upper right", ncol=1, fontsize=7.8, frameon=True, framealpha=0.94)

    # Panel C: Effective Rank Before vs After Sink Removal
    ax = axes[2]
    x = np.arange(3)
    w = 0.34
    r_full = [e3[mid]["part_a_spectral_anatomy"]["mean_eff_rank_full"] for mid, _, _ in scales]
    r_ns = [e3[mid]["part_a_spectral_anatomy"]["mean_eff_rank_nosink"] for mid, _, _ in scales]
    b1 = ax.bar(x - w / 2, r_full, width=w, color="#64748B", label="Full Matrix S (dim=128)")
    b2 = ax.bar(x + w / 2, r_ns, width=w, color=PALETTE["teal"], label="After Removing Mode 1 (S − S_sink)")
    for i in range(3):
        gain = 100.0 * (r_ns[i] - r_full[i]) / r_full[i]
        ax.text(x[i] - w / 2, r_full[i] + 0.25, f"{r_full[i]:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#334155")
        ax.text(x[i] + w / 2, r_ns[i] + 0.25, f"{r_ns[i]:.2f}\n(+{gain:.0f}%)", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0F766E")
    ax.set_xticks(x)
    ax.set_xticklabels(["Qwen3.5\n0.8B", "Qwen3.5\n2B", "Qwen3.5\n4B"])
    ax.set_ylabel("Mean Effective Rank (out of 128)")
    ax.set_title("C. Semantic Rank Underutilization")
    ax.set_ylim(0, 14.5)
    ax.grid(True, axis="y", linestyle="--", alpha=0.3)
    ax.legend(loc="upper left", fontsize=8.2, frameon=True, framealpha=0.92)

    fig.suptitle("Gated DeltaNet Rank-1 Sink Anatomy Across 2026 Hybrid Qwen3.5 Scales (8 Unrelated Domains)", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = FIG_DIR / "fig1_deltanet_rank1_sink_hourglass.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out}")


def make_fig2(e3: dict):
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    scales = [
        ("Qwen/Qwen3.5-0.8B", "0.8B", "Qwen3.5-0.8B"),
        ("Qwen/Qwen3.5-2B",   "2B",   "Qwen3.5-2B"),
        ("Qwen/Qwen3.5-4B",   "4B",   "Qwen3.5-4B"),
    ]
    conds = [
        ("Zero_Rank1_Sink",             "Zero Mode 1\n(−85–89% Energy)"),
        ("Transplant_Haiku_Rank1_Sink", "Haiku Transplant\nMode 1 (Sink)"),
        ("Zero_Modes_2_to_8",           "Zero Modes 2–8\n(−10% Energy)"),
        ("Zero_Tail_9_to_128",          "Zero Tail 9–128\n(−4% Energy)"),
        ("Transplant_Haiku_Semantic",   "Haiku Transplant\nModes 2–128 (Sem)"),
    ]
    x = np.arange(len(conds))
    w = 0.25

    # Panel A: Relative GSM8K PPL shift vs Intact (%)
    ax = axes[0]
    ax.axhline(0.0, color="#1E293B", lw=1.1, linestyle="-")
    for si, (mid, key, lbl) in enumerate(scales):
        pb = e3[mid]["part_b_double_dissociation"]
        p0 = pb["Intact"]["gsm8k_ppl"]
        deltas = [100.0 * (pb[c]["gsm8k_ppl"] - p0) / p0 for c, _ in conds]
        bars = ax.bar(x + (si - 1) * w, deltas, width=w, color=PALETTE[key], label=f"{lbl} (Intact PPL={p0:.2f})", alpha=0.9)
        for bi, val in enumerate(deltas):
            y_off = 0.35 if val >= 0 else -0.45
            va = "bottom" if val >= 0 else "top"
            ax.text(x[bi] + (si - 1) * w, val + y_off, f"{val:+.1f}%", ha="center", va=va, fontsize=7.0, fontweight="bold", color=PALETTE[key])
    ax.annotate("2B Double Dissociation:\nDeleting Sink spikes PPL +14.5%,\nHaiku Sink restores PPL −0.4%!",
                xy=(0.0, 14.5), xytext=(1.35, 11.2),
                fontsize=8.3, fontweight="bold", color="#92400E",
                arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.3),
                bbox=dict(boxstyle="round,pad=0.35", fc="#FFFBEB", ec="#D97706", lw=0.9))
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in conds], fontsize=8.8)
    ax.set_ylabel("GSM8K Continuation Perplexity Change vs Intact (%)")
    ax.set_title("A. Calibration Sensitivity: Sink Deletion vs. Haiku Sink Transplant")
    ax.set_ylim(-6.2, 18.2)
    ax.grid(True, axis="y", linestyle="--", alpha=0.3)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel B: Live Executable MBPP Accuracy (% relative to Intact or absolute %)
    ax = axes[1]
    conds_b = [("Intact", "Intact\n(Baseline)")] + conds
    xb = np.arange(len(conds_b))
    for si, (mid, key, lbl) in enumerate(scales):
        pb = e3[mid]["part_b_double_dissociation"]
        accs = [pb[c]["mbpp_acc_pct"] for c, _ in conds_b]
        ax.bar(xb + (si - 1) * w, accs, width=w, color=PALETTE[key], label=lbl, alpha=0.9)
        for bi, val in enumerate(accs):
            ax.text(xb[bi] + (si - 1) * w, val + 1.2, f"{val:.0f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=PALETTE[key])
    ax.annotate("Semantic Subspace (<15% energy):\nHaiku Sem cuts 0.8B −60%, 2B −50%;\n4B bypasses DeltaNet via 8 Full-Attn layers!",
                xy=(5.0, 29.0), xytext=(2.05, 81.5),
                fontsize=8.1, fontweight="bold", color="#1E293B",
                arrowprops=dict(arrowstyle="->", color="#475569", lw=1.2),
                bbox=dict(boxstyle="round,pad=0.35", fc="#F8FAFC", ec="#64748B", lw=0.9))
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl in conds_b], fontsize=8.3)
    ax.set_ylabel("Executable MBPP Python Unit-Test Accuracy (%)")
    ax.set_title("B. Functional Code Execution Under Spectral Ablation & Transplant")
    ax.set_ylim(0, 96)
    ax.grid(True, axis="y", linestyle="--", alpha=0.3)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    fig.suptitle("Causal Double Dissociation of DeltaNet Rank-1 Sink vs. Semantic Subspace (GSM8K N=24 & MBPP N=20)", fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = FIG_DIR / "fig2_haiku_sink_transplant_double_dissociation.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out}")


def make_fig3(e2: dict, e3: dict):
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.4), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Panel A: Creativity vs Pass@2 Tradeoff on Official MBPP N=80 (880 Python programs)
    ax = axes[0]
    s = e2["summary"]
    points = [
        ("Standard_Retry_Greedy",        "Standard Greedy",          "#64748B", "o",  (8, -6)),
        ("Standard_Retry_Temp08",        "Standard T=0.8",           "#0EA5E9", "s",  (-58, 10)),
        ("Indep_Sample_Temp08",          "Indep Sample T=0.8\n(Best Repair, −50% Novel)", "#D97706", "^", (-118, -26)),
        ("Wipe_FullAttn_Only",           "Wipe Full-Attn KV\n(Best R2=33/80)", "#DC2626", "D", (8, -8)),
        ("Wipe_DeltaNet_Only",           "Wipe DeltaNet Only (T=0.0)\n(Best Determ. Novel: 45.7%)", "#059669", "P", (-10, 11)),
        ("DeltaReinforce_Pos_0.60",      "DeltaReinforce (+0.6)",    "#94A3B8", "v",  (8, -3)),
        ("DeltaRepel_SinkProt_0.60",     "DeltaRepel-SP (−0.6)",     "#7C3AED", "h",  (8, -3)),
        ("DeltaRepel_SinkProt_0.60_T08", "DeltaRepel-SP T=0.8",      "#8B5CF6", "H",  (8, -11)),
        ("Random_Noise_Matched_0.60",    "Random Norm-Matched Noise\n(Collapsed: 17.1%)", "#991B1B", "X", (8, -6)),
    ]
    for k, lbl, col, mk, offset in points:
        px = s[k]["pass_at_2_pct"]
        py = s[k]["valid_novel_rate_pct"]
        ax.scatter(px, py, color=col, marker=mk, s=115, edgecolors="white", linewidth=0.9, zorder=5)
        ax.annotate(lbl, xy=(px, py), xytext=offset, textcoords="offset points", fontsize=8.0, fontweight="bold" if k in ("Wipe_DeltaNet_Only", "Indep_Sample_Temp08", "Wipe_FullAttn_Only", "Random_Noise_Matched_0.60") else "normal", color=col)

    # Plot theoretical/exact Verifier-Gated Asymmetric Router point (routes R1 pass -> Wipe_DeltaNet_Only, R1 fail -> Indep_Sample_Temp08!)
    ax.scatter(s["Indep_Sample_Temp08"]["pass_at_2_pct"], s["Wipe_DeltaNet_Only"]["valid_novel_rate_pct"],
               color="#10B981", marker="*", s=340, edgecolors="#064E3B", linewidth=1.2, zorder=7)
    ax.annotate("Verifier-Gated AsymHybrid\n(Pass→Wipe DN | Fail→Reset)\nPareto Dominator (51.2%, 45.7%)",
                xy=(51.25, 45.7), xytext=(-140, 12), textcoords="offset points",
                fontsize=8.3, fontweight="bold", color="#065F46",
                arrowprops=dict(arrowstyle="->", color="#059669", lw=1.3),
                bbox=dict(boxstyle="round,pad=0.3", fc="#ECFDF5", ec="#10B981", lw=1.0))

    ax.set_xlabel("Verified Self-Repair / Pass@2 Accuracy (%)  [N = 80 MBPP Tasks]")
    ax.set_ylabel("Verified Novel Algorithm Rate Given R1 Pass (%)")
    ax.set_title("A. Asymmetric Creativity–Repair Tradeoff (880 Verified Programs)")
    ax.set_xlim(42.2, 53.0)
    ax.set_ylim(13.0, 54.0)
    ax.grid(True, linestyle="--", alpha=0.3)

    # Panel B: 3-Scale Hybrid Functional Bifurcation from exp03 Part C
    ax = axes[1]
    scales = [
        ("Qwen/Qwen3.5-0.8B", "Qwen3.5-0.8B\n(18 DN / 6 FA)"),
        ("Qwen/Qwen3.5-2B",   "Qwen3.5-2B\n(18 DN / 6 FA)"),
        ("Qwen/Qwen3.5-4B",   "Qwen3.5-4B\n(24 DN / 8 FA)"),
    ]
    x = np.arange(3)
    w = 0.25
    m_list = [
        ("Standard_Retry_Greedy", "Standard Greedy (Keep Both)", "#64748B"),
        ("Wipe_DeltaNet_Only",    "Wipe DeltaNet (Keep Full-Attn)", "#059669"),
        ("Wipe_FullAttn_Only",    "Wipe Full-Attn (Keep DeltaNet)", "#DC2626"),
    ]
    for mi, (mk, mlbl, col) in enumerate(m_list):
        vals = [e3[mid]["part_c_bifurcation"][mk]["valid_novel_pct"] for mid, _ in scales]
        ax.bar(x + (mi - 1) * w, vals, width=w, color=col, label=mlbl, alpha=0.92)
        for bi, v in enumerate(vals):
            ax.text(x[bi] + (mi - 1) * w, v + 1.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=col)

    ax.annotate("Wiping 25% Full-Attn KV\ncrushes creativity across\nALL 3 scales (−67% at 4B!)",
                xy=(2.25, 29.0), xytext=(1.05, 76.0),
                fontsize=8.3, fontweight="bold", color="#991B1B",
                arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.3),
                bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec="#DC2626", lw=0.9))
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in scales])
    ax.set_ylabel("Verified Novel Python Algorithms (%)  [N = 24 / Scale]")
    ax.set_title("B. Hybrid Functional Bifurcation Across 0.8B → 2B → 4B")
    ax.set_ylim(0, 92)
    ax.grid(True, axis="y", linestyle="--", alpha=0.3)
    ax.legend(loc="upper left", fontsize=8.2, frameon=True, framealpha=0.92)

    fig.suptitle("Hybrid Functional Bifurcation: Full-Attention Drives Creative Contrast, While Failure-Anchored KV Blocks Repair", fontsize=12.3, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = FIG_DIR / "fig3_asymmetric_hybrid_memory_routing_n80.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out}")


def main():
    e2 = json.load(open(RES_DIR / "exp02_qwen35_2b_mbpp_n80.json"))
    e3 = json.load(open(RES_DIR / "exp03_multiscale_sink_transplant_and_bifurcation.json"))
    make_fig1(e3)
    make_fig2(e3)
    make_fig3(e2, e3)


if __name__ == "__main__":
    main()
