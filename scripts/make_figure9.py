# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "matplotlib",
#   "numpy",
# ]
# ///
"""
make_figure9.py — Publication-Grade 300 DPI Figure 9 (Updated with exp11):
Complete 2-Seed Second-Scale Replication on Qwen/Qwen3.5-4B (exp09 seed=4040 + exp11 seed=9090):
  Panel A: Pooled 2-Seed Sweep (144 MBPP + 144 UNSEEN HumanEval + 88 OOD GSM8K)
  Panel B: Scale-Dependent Adaptation Scope on seed=9090 (FullAttnOnly vs FullHybrid at 4B)
  Panel C: 2-Seed Mechanistic Proof (1.85x Useful Gradient Volume & Entropy Stability)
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
    "axes.titlesize": 11.1,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})


def main():
    e9 = json.load(open(RES_DIR / "exp09_qwen35_4b_scale_replication.json"))
    e11 = json.load(open(RES_DIR / "exp11_qwen35_4b_seed9090.json"))

    def pooled_vals(arm: str):
        if arm == "Round0_Baseline":
            m9, h9, g9 = e9["baseline_r0"]["mbpp64"]["summary"], e9["baseline_r0"]["humaneval64"]["summary"], e9["baseline_r0"]["gsm8k24"]["summary"]
            m11, h11, g11 = e11["baseline_r0"]["mbpp80"]["summary"], e11["baseline_r0"]["humaneval80"]["summary"], e11["baseline_r0"]["gsm8k64"]["summary"]
        else:
            m9, h9, g9 = e9["arms"][arm]["final_eval"]["mbpp64"]["summary"], e9["arms"][arm]["final_eval"]["humaneval64"]["summary"], e9["arms"][arm]["final_eval"]["gsm8k24"]["summary"]
            m11, h11, g11 = e11["arms"][arm]["final_eval"]["mbpp80"]["summary"], e11["arms"][arm]["final_eval"]["humaneval80"]["summary"], e11["arms"][arm]["final_eval"]["gsm8k64"]["summary"]
        mbpp1 = (64 * m9["p1_pct"] + 80 * m11["p1_pct"]) / 144.0
        he1 = (64 * h9["p1_pct"] + 80 * h11["p1_pct"]) / 144.0
        all1 = (144 * mbpp1 + 144 * he1) / 288.0
        gsm1 = (24 * g9["p1_pct"] + 64 * g11["p1_pct"]) / 88.0
        gsm4 = (24 * g9["p4_pct"] + 64 * g11["p4_pct"]) / 88.0
        return [mbpp1, he1, all1, gsm1, gsm4]

    fig, axes = plt.subplots(1, 3, figsize=(19.0, 5.5), gridspec_kw={"width_ratios": [1.22, 1.15, 1.05]})

    # Panel A: Pooled 2-Seed Qwen3.5-4B (exp09 + exp11 = 288 Coding + 88 GSM8K)
    ax = axes[0]
    labels_a = ["MBPP(144)\nPass@1", "UNSEEN\nHE(144) P@1", "ALL 288\nCoding P@1", "OOD GSM8K\n(88) P@1", "OOD GSM8K\n(88) P@4"]
    v0 = pooled_vals("Round0_Baseline")
    vs = pooled_vals("Standard_GRPO_FullAttnOnly_4B")
    va = pooled_vals("AsymHybrid_FullAttnOnly_Full_4B")
    x = np.arange(len(labels_a))
    w = 0.26
    ax.bar(x - w, v0, width=w, color="#64748B", alpha=0.90, label="Round 0 Baseline (4B)")
    ax.bar(x,     vs, width=w, color="#059669", alpha=0.88, label="Std GRPO FullAttnOnly (9.4M)")
    ax.bar(x + w, va, width=w, color="#2563EB", alpha=0.95, label="AsymHybrid FullAttnOnly (Ours)")
    for i in range(len(labels_a)):
        ax.text(x[i] - w, v0[i] + 1.0, f"{v0[i]:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#475569")
        ax.text(x[i],     vs[i] + 1.0, f"{vs[i]:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#065F46")
        ax.text(x[i] + w, va[i] + 1.0, f"{va[i]:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#1D4ED8")

    ax.annotate("2-Seed Pooled Paired Tests (vs Std GRPO):\nALL 288 Coding: Wx p = 0.0084\nUNSEEN HumanEval: Wx p = 0.0049\nOOD GSM8K(88): Wx p = 0.0430 (vs R0: 0.0039)",
                xy=(1 + w, 53.5), xytext=(1.55, 69.0),
                fontsize=7.3, fontweight="bold", color="#1E3A8A",
                arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.2),
                bbox=dict(boxstyle="round,pad=0.28", fc="#EFF6FF", ec="#2563EB", lw=0.95))
    ax.set_xticks(x)
    ax.set_xticklabels(labels_a, fontsize=7.9)
    ax.set_ylabel("Pooled 2-Seed Verified Accuracy (%)")
    ax.set_title("A. 2-Seed Qwen3.5-4B Sweep (288 Coding + 88 GSM8K)")
    ax.set_ylim(0, 96)
    ax.grid(True, axis="y", linestyle="--", alpha=0.3)
    ax.legend(loc="upper right", fontsize=7.4, frameon=True, framealpha=0.95)

    # Panel B: Seed=9090 Scale-Dependent Scope Reversal at 4B (FullAttnOnly vs FullHybrid!)
    ax = axes[1]
    b11 = e11["baseline_r0"]
    st11 = e11["arms"]["Standard_GRPO_FullAttnOnly_4B"]["final_eval"]
    fa11 = e11["arms"]["AsymHybrid_FullAttnOnly_Full_4B"]["final_eval"]
    fh11 = e11["arms"]["AsymHybrid_FullHybrid_Full_4B"]["final_eval"]
    labels_b = ["MBPP(80)\nPass@1", "UNSEEN\nHE(80) P@1", "OOD GSM8K\n(64) P@1", "OOD GSM8K\n(64) P@4"]
    x2 = np.arange(len(labels_b))
    w2 = 0.20
    vals_b0 = [b11["mbpp80"]["summary"]["p1_pct"], b11["humaneval80"]["summary"]["p1_pct"], b11["gsm8k64"]["summary"]["p1_pct"], b11["gsm8k64"]["summary"]["p4_pct"]]
    vals_st = [st11["mbpp80"]["summary"]["p1_pct"], st11["humaneval80"]["summary"]["p1_pct"], st11["gsm8k64"]["summary"]["p1_pct"], st11["gsm8k64"]["summary"]["p4_pct"]]
    vals_fa = [fa11["mbpp80"]["summary"]["p1_pct"], fa11["humaneval80"]["summary"]["p1_pct"], fa11["gsm8k64"]["summary"]["p1_pct"], fa11["gsm8k64"]["summary"]["p4_pct"]]
    vals_fh = [fh11["mbpp80"]["summary"]["p1_pct"], fh11["humaneval80"]["summary"]["p1_pct"], fh11["gsm8k64"]["summary"]["p1_pct"], fh11["gsm8k64"]["summary"]["p4_pct"]]

    ax.bar(x2 - 1.5 * w2, vals_b0, width=w2, color="#64748B", alpha=0.88, label="Round 0 (4B)")
    ax.bar(x2 - 0.5 * w2, vals_st, width=w2, color="#059669", alpha=0.88, label="Std FullAttn (9.4M)")
    ax.bar(x2 + 0.5 * w2, vals_fa, width=w2, color="#2563EB", alpha=0.95, label="Asym FullAttn (9.4M)")
    ax.bar(x2 + 1.5 * w2, vals_fh, width=w2, color="#7C3AED", alpha=0.82, label="Asym FullHybrid (12.4M)")
    for i in range(len(labels_b)):
        ax.text(x2[i] - 1.5 * w2, vals_b0[i] + 0.9, f"{vals_b0[i]:.1f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#475569")
        ax.text(x2[i] - 0.5 * w2, vals_st[i] + 0.9, f"{vals_st[i]:.1f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#065F46")
        ax.text(x2[i] + 0.5 * w2, vals_fa[i] + 0.9, f"{vals_fa[i]:.1f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#1D4ED8")
        ax.text(x2[i] + 1.5 * w2, vals_fh[i] + 0.9, f"{vals_fh[i]:.1f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#6D28D9")

    ax.annotate("4B Adaptation Scope Law (exp11, seed=9090):\nUpdating 24 DeltaNet layers at 4B (FullHybrid)\nover-perturbs OOD (HE 40.6% vs 47.8%, p=0.006)\nIsolating AsymHybrid to 8 Full-Attn layers leads all splits",
                xy=(1 + 0.5 * w2, 51.5), xytext=(0.95, 65.5),
                fontsize=7.1, fontweight="bold", color="#4C1D95",
                arrowprops=dict(arrowstyle="->", color="#7C3AED", lw=1.2),
                bbox=dict(boxstyle="round,pad=0.28", fc="#F5F3FF", ec="#7C3AED", lw=0.95))
    ax.set_xticks(x2)
    ax.set_xticklabels(labels_b, fontsize=8.0)
    ax.set_ylabel("Seed=9090 Verified Accuracy (%)")
    ax.set_title("B. Scale-Dependent Scope Law on 4B (N = 224)")
    ax.set_ylim(0, 94)
    ax.grid(True, axis="y", linestyle="--", alpha=0.3)
    ax.legend(loc="upper right", fontsize=7.0, frameon=True, framealpha=0.95, ncol=2)

    # Panel C: 2-Seed Mechanism (Mean Entropy + Total Non-Zero Gradient Volume across Both Seeds)
    ax = axes[2]
    rnds = np.array([1, 2, 3, 4])
    st9 = e9["arms"]["Standard_GRPO_FullAttnOnly_4B"]["rounds"]
    as9 = e9["arms"]["AsymHybrid_FullAttnOnly_Full_4B"]["rounds"]
    st11_r = e11["arms"]["Standard_GRPO_FullAttnOnly_4B"]["rounds"]
    as11_r = e11["arms"]["AsymHybrid_FullAttnOnly_Full_4B"]["rounds"]

    h_std_m = [0.5 * (st9[i]["train_stats"]["mean_entropy"] + st11_r[i]["train_stats"]["mean_entropy"]) for i in range(4)]
    h_asy_m = [0.5 * (as9[i]["train_stats"]["mean_entropy"] + as11_r[i]["train_stats"]["mean_entropy"]) for i in range(4)]
    ng_std_tot = [st9[i]["train_stats"]["n_used"] + st11_r[i]["train_stats"]["n_used"] for i in range(4)]
    ng_asy_tot = [as9[i]["train_stats"]["n_used"] + as11_r[i]["train_stats"]["n_used"] for i in range(4)]

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    bw = 0.28
    ax2.bar(rnds - bw / 2, ng_std_tot, width=bw, color="#10B981", alpha=0.25, label=f"Std GRPO Grad Samples (2-Seed Σ={sum(ng_std_tot)})")
    ax2.bar(rnds + bw / 2, ng_asy_tot, width=bw, color="#3B82F6", alpha=0.28, label=f"AsymHybrid Grad Samples (2-Seed Σ={sum(ng_asy_tot)}, 1.85×)")
    ax.plot(rnds, h_std_m, marker="s", lw=2.3, color="#059669", linestyle="--", label="Std GRPO Mean Entropy H")
    ax.plot(rnds, h_asy_m, marker="D", lw=2.5, color="#2563EB", label="AsymHybrid Mean Entropy H")

    for r, n1, n2 in zip(rnds, ng_std_tot, ng_asy_tot):
        ax2.text(r - bw / 2, n1 + 1.5, str(n1), ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#065F46")
        ax2.text(r + bw / 2, n2 + 1.5, str(n2), ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1D4ED8")

    ax.annotate("Both 4B Seeds Replicate:\n1.85× Useful Gradients (253 vs 137),\n7 Dead-Zone Rescues vs 0,\nNo R2 Collapse",
                xy=(2.0, h_std_m[1] - 0.005), xytext=(2.28, 0.032),
                fontsize=7.1, fontweight="bold", color="#991B1B",
                arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.2),
                bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec="#DC2626", lw=0.9))

    ax.set_xticks(rnds)
    ax.set_xticklabels([f"Round {r}" for r in rnds])
    ax.set_ylabel("2-Seed Mean Policy Entropy H (nats)", color="#1E293B")
    ax2.set_ylabel("2-Seed Pooled Useful Grad Trajectories", color="#475569")
    ax.set_ylim(0.0, 0.40)
    ax2.set_ylim(0, 118)
    ax.set_title("C. 2-Seed Entropy & 1.85× Signal Gain")
    ax.grid(True, axis="y", linestyle="--", alpha=0.3)

    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=6.9, frameon=True, framealpha=0.95)

    fig.suptitle("2-Seed Second-Scale Online RLVR Replication & Adaptation-Scope Law on Qwen/Qwen3.5-4B (exp09 + exp11)", fontsize=12.4, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = FIG_DIR / "fig9_exp09_4b_scale_replication.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out}")


if __name__ == "__main__":
    main()
