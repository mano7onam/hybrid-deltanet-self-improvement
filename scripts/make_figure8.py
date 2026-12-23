# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "matplotlib",
#   "numpy",
# ]
# ///
"""
make_figure8.py — Publication-Grade 300 DPI Figure 8 (Updated with exp10!):
Full 7-Arm R=8 Recursive Online RLVR & 2x2 Causal Component Ablation on ALL 421 Official Tasks
(257 MBPP-test + 164 UNSEEN HumanEval) on Qwen/Qwen3.5-2B (exp08 + exp10).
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

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.2,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 9.2,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})


def main():
    e8 = json.load(open(RES_DIR / "exp08_qwen35-2b_r8_ablation_fullbench.json"))
    e10 = json.load(open(RES_DIR / "exp10_qwen35_2b_asym_fullhybrid_r8.json"))
    b0 = e8["baseline_r0"]
    arms = [
        ("Round0_Baseline",               "Round 0\nBaseline",        "#64748B", b0),
        ("Standard_GRPO_FullHybrid",      "Std GRPO\nFullHybrid",     "#475569", e8["arms"]["Standard_GRPO_FullHybrid"]["final_eval"]),
        ("Standard_GRPO_FullAttnOnly",    "Std GRPO\nFullAttn",       "#059669", e8["arms"]["Standard_GRPO_FullAttnOnly"]["final_eval"]),
        ("FullAttnOnly_StratWeight_Only", "+StratWt\nOnly (FA)",      "#D97706", e8["arms"]["FullAttnOnly_StratWeight_Only"]["final_eval"]),
        ("FullAttnOnly_AsymExplore_Only", "+AsymExp\nOnly (FA)",      "#DC2626", e8["arms"]["FullAttnOnly_AsymExplore_Only"]["final_eval"]),
        ("AsymHybrid_FullAttnOnly_Full",  "AsymHybrid\nFullAttn",     "#2563EB", e8["arms"]["AsymHybrid_FullAttnOnly_Full"]["final_eval"]),
        ("AsymHybrid_FullHybrid_Full",    "AsymHybrid\nFullHybrid*",  "#7C3AED", e10["final_eval"]),
    ]
    x = np.arange(len(arms))
    w = 0.37
    cols = [c for _, _, c, _ in arms]

    fig, axes = plt.subplots(1, 3, figsize=(18.8, 5.6), gridspec_kw={"width_ratios": [1.18, 1.18, 1.05]})

    # Panel A: ALL 257 Official MBPP-test (Pass@1 & Pass@4)
    ax = axes[0]
    p1 = [ev["mbpp257"]["summary"]["p1_pct"] for _, _, _, ev in arms]
    p4 = [ev["mbpp257"]["summary"]["p4_pct"] for _, _, _, ev in arms]
    ax.bar(x - w / 2, p1, width=w, color=cols, alpha=0.92, label="Pass@1 (%)")
    ax.bar(x + w / 2, p4, width=w, color=cols, alpha=0.38, edgecolor=cols, linewidth=1.2, hatch="//", label="Pass@4 (%)")
    for i in range(len(arms)):
        ax.text(x[i] - w / 2, p1[i] + 0.9, f"{p1[i]:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=cols[i])
        ax.text(x[i] + w / 2, p4[i] + 0.9, f"{p4[i]:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=cols[i])
    ax.annotate("#1 MBPP-257 Pass@1 (52.1%):\nAsym+FullHybrid beats Std FullHybrid:\n+4.1 pp P@1 (p=0.0083), +4.7 pp P@4 (p=0.0288)!\nDN Rank-1 Sink: 83.76%→82.69% (EffR 8.70)",
                xy=(6 - w / 2, 56.8), xytext=(0.05, 77.5),
                fontsize=7.3, fontweight="bold", color="#4C1D95",
                arrowprops=dict(arrowstyle="->", color="#7C3AED", lw=1.2),
                bbox=dict(boxstyle="round,pad=0.28", fc="#F5F3FF", ec="#7C3AED", lw=0.95))
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _, _ in arms], fontsize=7.5)
    ax.set_ylabel("Official MBPP-test Accuracy (%)  [ALL N = 257]")
    ax.set_title("A. In-Domain Code Self-Improvement (N = 257)")
    ax.set_ylim(0, 99)
    ax.grid(True, axis="y", linestyle="--", alpha=0.3)
    ax.legend(loc="upper right", fontsize=7.8, frameon=True, framealpha=0.95)

    # Panel B: ALL 164 UNSEEN Official HumanEval (OOD Zero-Shot Transfer + 2x2 Synergy + exp10 Grand Slam!)
    ax = axes[1]
    h1 = [ev["humaneval164"]["summary"]["p1_pct"] for _, _, _, ev in arms]
    h4 = [ev["humaneval164"]["summary"]["p4_pct"] for _, _, _, ev in arms]
    ax.bar(x - w / 2, h1, width=w, color=cols, alpha=0.92, label="OOD Pass@1 (%)")
    ax.bar(x + w / 2, h4, width=w, color=cols, alpha=0.38, edgecolor=cols, linewidth=1.2, hatch="//", label="OOD Pass@4 (%)")
    for i in range(len(arms)):
        ax.text(x[i] - w / 2, h1[i] + 0.6, f"{h1[i]:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=cols[i])
        ax.text(x[i] + w / 2, h4[i] + 0.6, f"{h4[i]:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=cols[i])
    ax.annotate("#1 UNSEEN HumanEval (26.8% / 39.6%):\nAsym+FullHybrid beats Asym+FA (p=0.0034,\nP@4 14-5 p=0.0318) & Std FA (p=0.00021)!\n2×2 Synergy on FA: p=0.0018 & p=0.0003",
                xy=(6 - w / 2, 29.8), xytext=(1.55, 43.0),
                fontsize=7.3, fontweight="bold", color="#4C1D95",
                arrowprops=dict(arrowstyle="->", color="#7C3AED", lw=1.2),
                bbox=dict(boxstyle="round,pad=0.28", fc="#F5F3FF", ec="#7C3AED", lw=0.95))
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _, _ in arms], fontsize=7.5)
    ax.set_ylabel("UNSEEN HumanEval Accuracy (%)  [ALL N = 164]")
    ax.set_title("B. Zero-Shot OOD Transfer & 2×2 Synergy (N = 164)")
    ax.set_ylim(0, 56.5)
    ax.grid(True, axis="y", linestyle="--", alpha=0.3)
    ax.legend(loc="upper left", fontsize=7.8, frameon=True, framealpha=0.95)

    # Panel C: Total Verified Unique AST Algorithms Across ALL 421 Tasks (257 MBPP + 164 HumanEval)
    ax = axes[2]
    ua_mb = [ev["mbpp257"]["summary"]["total_uniq_ast"] for _, _, _, ev in arms]
    ua_he = [ev["humaneval164"]["summary"]["total_uniq_ast"] for _, _, _, ev in arms]
    tot = [a + b for a, b in zip(ua_mb, ua_he)]
    ax.bar(x, ua_mb, width=0.58, color=cols, alpha=0.92, label="MBPP-257 Unique Valid AST Algos")
    ax.bar(x, ua_he, width=0.58, bottom=ua_mb, color=cols, alpha=0.42, edgecolor=cols, linewidth=1.2, hatch="..", label="HumanEval-164 Unique Valid AST Algos")
    for i in range(len(arms)):
        ax.text(x[i], tot[i] + 6, f"{tot[i]}", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=cols[i])
    ax.annotate("#1 ALL 421 Tasks (Asym+FullHybrid):\n42.3% P@1 / 56.5% P@4 / 449 Algos!\nvs Std FullHybrid: P@1 p=0.0022, Algos p=1e-5\nvs Std FA: P@1 p=0.0009, P@4 p=0.0031",
                xy=(6, tot[6] + 28), xytext=(-0.45, 502),
                fontsize=7.2, fontweight="bold", color="#065F46",
                arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2),
                bbox=dict(boxstyle="round,pad=0.26", fc="#ECFDF5", ec="#059669", lw=0.95))
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _, _ in arms], fontsize=7.5)
    ax.set_ylabel("Total Distinct Verified Python AST Algorithms")
    ax.set_title("C. Verified Algorithmic Creativity (ALL 421 Tasks)")
    ax.set_ylim(0, 725)
    ax.grid(True, axis="y", linestyle="--", alpha=0.3)
    ax.legend(loc="upper left", fontsize=7.2, frameon=True, framealpha=0.95)

    fig.suptitle("R = 8 Recursive Online RLVR, 2×2 Causal Ablation & Orthogonality to FullHybrid on ALL 421 Tasks (exp08 + exp10, Qwen3.5-2B)", fontsize=12.4, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = FIG_DIR / "fig8_exp08_r8_2x2_ablation_421tasks.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out}")


if __name__ == "__main__":
    main()
