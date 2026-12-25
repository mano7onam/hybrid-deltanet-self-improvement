# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "matplotlib",
#   "numpy",
# ]
# ///
"""
make_figures_part2.py — Publication-Grade 300 DPI Figure 4 (exp04 5-Arm Live RLVR Crucible)
and Figure 5 (exp05 Seed-777 High-Power Chasm Confirmation & Synthesis, generated once exp05 finishes).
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
    "legend.fontsize": 8.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})


def make_fig4(e4: dict):
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.2), gridspec_kw={"width_ratios": [1.15, 1.2, 1.05]})
    b0 = e4["baseline_r0"]
    rounds = [0, 1, 2, 3, 4]

    arm_styles = [
        ("Standard_GRPO_FullHybrid",    "Standard GRPO — FullHybrid (6.19M)",   "#64748B", "o", "--", 1.8),
        ("Standard_GRPO_DeltaNetOnly",  "Standard GRPO — DeltaNetOnly (4.72M)", "#DC2626", "v", "-",  2.4),
        ("Standard_GRPO_FullAttnOnly",  "Standard GRPO — FullAttnOnly (4.42M)", "#059669", "s", "-",  2.6),
        ("Isothermal_Entropy_GRPO",     "Isothermal Entropy GRPO (2612.34288)", "#D97706", "^", "-.", 2.1),
        ("AsymHybrid_Contrastive_GRPO", "AsymHybrid Contrastive GRPO (Ours)",   "#2563EB", "D", "-",  2.5),
    ]

    # Panel A: In-Domain MBPP Pass@1 Learning Curves (Rounds 0..4)
    ax = axes[0]
    ax.axhline(b0["mbpp_pass_at_1_pct"], color="#94A3B8", linestyle=":", lw=1.2)
    for k, lbl, col, mk, ls, lw in arm_styles:
        ys = [b0["mbpp_pass_at_1_pct"]] + [r["eval"]["mbpp_pass_at_1_pct"] for r in e4["arms"][k]["rounds"]]
        ax.plot(rounds, ys, marker=mk, markersize=6.0, lw=lw, linestyle=ls, color=col, label=lbl)
    ax.annotate("FullAttnOnly (6 FA layers):\n47.7% (+8.2 pp)",
                xy=(4.0, 47.7), xytext=(1.55, 48.2),
                fontsize=8.2, fontweight="bold", color="#065F46",
                arrowprops=dict(arrowstyle="->", color="#059669", lw=1.3),
                bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec="#059669", lw=0.9))
    ax.set_xticks(rounds)
    ax.set_xticklabels([f"R{r}" for r in rounds])
    ax.set_xlabel("Online Verifiable Self-Improvement Round")
    ax.set_ylabel("Held-Out Official MBPP-test Pass@1 (%)")
    ax.set_title("A. In-Domain Code Self-Improvement (Zero Gold Labels)")
    ax.set_ylim(36.5, 51.2)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.94)

    # Panel B: Cross-Domain GSM8K(OOD) Pass@4 — THE 4.0x ARCHITECTURAL CHASM!
    ax = axes[1]
    ax.axhline(b0["gsm8k_pass_at_4_pct"], color="#94A3B8", linestyle=":", lw=1.3, label="Round 0 Baseline (15.6%)")
    for k, lbl, col, mk, ls, lw in arm_styles:
        ys = [b0["gsm8k_pass_at_4_pct"]] + [r["eval"]["gsm8k_pass_at_4_pct"] for r in e4["arms"][k]["rounds"]]
        ax.plot(rounds, ys, marker=mk, markersize=6.0, lw=lw, linestyle=ls, color=col, label=lbl)
    # Shaded chasm at R4 between FullAttnOnly (25.0%) and DeltaNetOnly (6.2%)
    ax.annotate("", xy=(4.08, 25.0), xytext=(4.08, 6.2),
                arrowprops=dict(arrowstyle="<->", color="#1E293B", lw=1.8))
    ax.text(3.96, 15.6, "Single-seed N=32\ngap (variance-audited\non Seed 777, N=64)", ha="right", va="center",
            fontsize=8.4, fontweight="bold", color="#1E293B",
            bbox=dict(boxstyle="round,pad=0.3", fc="#FFFBEB", ec="#D97706", lw=0.9))
    ax.annotate("DeltaNetOnly: 15.6% → 6.2%\n(N = 32 single seed)",
                xy=(4.0, 6.2), xytext=(1.35, 3.3),
                fontsize=8.1, fontweight="bold", color="#991B1B",
                arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.2))
    ax.annotate("FullAttnOnly: 15.6% → 25.0%\n(did not replicate at N=64)",
                xy=(4.0, 25.0), xytext=(0.45, 24.4),
                fontsize=8.1, fontweight="bold", color="#065F46",
                arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2))
    ax.set_xticks(rounds)
    ax.set_xticklabels([f"R{r}" for r in rounds])
    ax.set_xlim(-0.15, 4.35)
    ax.set_ylim(2.0, 28.5)
    ax.set_xlabel("Online Verifiable Self-Improvement Round (Trained ONLY on MBPP)")
    ax.set_ylabel("Unseen Cross-Domain GSM8K-test Pass@4 (%)")
    ax.set_title("B. Unseen GSM8K-test Pass@4 (Single-Seed N = 32)")
    ax.grid(True, linestyle="--", alpha=0.3)

    # Panel C: Internal DeltaNet Rank-1 Sink Shift vs. MBPP Pass@8 at Round 4
    ax = axes[2]
    ax.axvline(0.0, color="#64748B", linestyle="--", lw=1.1)
    ax.axhline(b0["mbpp_pass_at_8_pct"], color="#94A3B8", linestyle=":", lw=1.1)
    offsets = {
        "Standard_GRPO_FullHybrid":    (9, -6),
        "Standard_GRPO_DeltaNetOnly":  (7, -14),
        "Standard_GRPO_FullAttnOnly":  (-58, -22),
        "Isothermal_Entropy_GRPO":     (-122, -22),
        "AsymHybrid_Contrastive_GRPO": (8, -6),
    }
    short_names = {
        "Standard_GRPO_FullHybrid":    "FullHybrid\n(62.5%, +0.06%)",
        "Standard_GRPO_DeltaNetOnly":  "DeltaNetOnly\n(65.6%, +0.01%)",
        "Standard_GRPO_FullAttnOnly":  "FullAttnOnly\n(65.6%, −0.12%)",
        "Isothermal_Entropy_GRPO":     "Isothermal GRPO\n(71.9%, +0.17% Sink)",
        "AsymHybrid_Contrastive_GRPO": "AsymHybrid (Ours)\n(71.9%, −0.19% Sink)",
    }
    for k, _, col, mk, _, _ in arm_styles:
        ef = e4["arms"][k]["rounds"][-1]["eval"]
        dx = 100.0 * (ef["deltanet_top1_energy"] - b0["deltanet_top1_energy"])
        py = ef["mbpp_pass_at_8_pct"]
        ax.scatter(dx, py, color=col, marker=mk, s=145, edgecolors="white", linewidth=1.0, zorder=5)
        ax.annotate(short_names[k], xy=(dx, py), xytext=offsets[k], textcoords="offset points",
                    fontsize=7.9, fontweight="bold" if k in ("AsymHybrid_Contrastive_GRPO", "Isothermal_Entropy_GRPO", "Standard_GRPO_FullAttnOnly") else "normal",
                    color=col)
    ax.axvspan(-0.26, 0.0, color="#ECFDF5", alpha=0.45, zorder=0)
    ax.axvspan(0.0, 0.24, color="#FEF2F2", alpha=0.45, zorder=0)
    ax.text(-0.13, 59.9, "← Decompresses\nRank-1 Sink", ha="center", fontsize=8.0, color="#065F46", fontweight="bold")
    ax.text(0.12, 59.9, "Worsens Sink →\n(Mode Tightening)", ha="center", fontsize=8.0, color="#991B1B", fontweight="bold")
    ax.set_xlabel("Internal DeltaNet Rank-1 Sink Shift ΔTop1 (%) vs R0")
    ax.set_ylabel("Held-Out MBPP-test Unbiased Pass@8 (%)")
    ax.set_title("C. Exploration Ceiling vs. Internal Spectral Drift (R4)")
    ax.set_xlim(-0.25, 0.23)
    ax.set_ylim(58.5, 75.0)
    ax.grid(True, linestyle="--", alpha=0.3)

    fig.suptitle("Live 5-Arm Online Verifiable Self-Improvement (RLVR / GRPO) on Hybrid Qwen3.5-2B (3,200 Rollouts)", fontsize=13.0, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = FIG_DIR / "fig4_hybrid_rlvr_5arm_self_improvement.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out}")


def make_fig5(e5: dict):
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.1), gridspec_kw={"width_ratios": [1.15, 1.05, 1.1]})
    order = [
        ("Round0_Baseline",              "Round 0\nBaseline",           "#64748B", e5["baseline_r0"]["summary"]),
        ("DeltaNetOnly_GRPO_s777",       "DeltaNetOnly\n(18 DN, 4.7M)", "#DC2626", e5["arms"]["DeltaNetOnly_GRPO_s777"]["final_eval"]["summary"]),
        ("FullAttnOnly_GRPO_s777",       "FullAttnOnly\n(6 FA, 4.4M)",  "#059669", e5["arms"]["FullAttnOnly_GRPO_s777"]["final_eval"]["summary"]),
        ("AsymHybrid_FullAttnOnly_GRPO", "AsymHybrid +\nFullAttnOnly",  "#2563EB", e5["arms"]["AsymHybrid_FullAttnOnly_GRPO"]["final_eval"]["summary"]),
    ]
    x = np.arange(len(order))
    w = 0.34
    cols = [c for _, _, c, _ in order]

    # Panel A: Official MBPP-test N=48 (Pass@1 & Pass@8)
    ax = axes[0]
    p1s = [s["mbpp_pass_at_1_pct"] for _, _, _, s in order]
    p8s = [s["mbpp_pass_at_8_pct"] for _, _, _, s in order]
    ax.bar(x - w / 2, p1s, width=w, color=cols, alpha=0.92, label="Pass@1 (%)")
    ax.bar(x + w / 2, p8s, width=w, color=cols, alpha=0.42, edgecolor=cols, linewidth=1.3, hatch="//", label="Pass@8 (%)")
    for i in range(len(order)):
        ax.text(x[i] - w / 2, p1s[i] + 1.1, f"{p1s[i]:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=cols[i])
        ax.text(x[i] + w / 2, p8s[i] + 1.1, f"{p8s[i]:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=cols[i])
    ax.annotate("Synthesis #1 vs Baseline (2-sided):\nP@1 +11.2 pp (Wx p=0.0169)\nP@8 +16.6 pp (McN p=0.0386)",
                xy=(3.15, 86.5), xytext=(1.05, 92.0),
                fontsize=7.9, fontweight="bold", color="#1E3A8A",
                arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.3),
                bbox=dict(boxstyle="round,pad=0.28", fc="#EFF6FF", ec="#2563EB", lw=0.9))
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _, _ in order], fontsize=8.8)
    ax.set_ylabel("Official Held-Out MBPP-test Accuracy (%)  [N = 48]")
    ax.set_title("A. High-Power Self-Improvement (Seed = 777)")
    ax.set_ylim(0, 110)
    ax.grid(True, axis="y", linestyle="--", alpha=0.3)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95)

    # Panel B: Creativity Fueling Self-Improvement (Held-Out Unique Valid AST Algos & Mined Training Algos)
    ax = axes[1]
    u_eval = [s["mbpp_total_uniq_ast"] for _, _, _, s in order]
    u_train = [
        0,
        sum(r["train_uniq_algos"] for r in e5["arms"]["DeltaNetOnly_GRPO_s777"]["rounds"]),
        sum(r["train_uniq_algos"] for r in e5["arms"]["FullAttnOnly_GRPO_s777"]["rounds"]),
        sum(r["train_uniq_algos"] for r in e5["arms"]["AsymHybrid_FullAttnOnly_GRPO"]["rounds"]),
    ]
    ax.bar(x - w / 2, u_eval, width=w, color=cols, alpha=0.92, label="Held-Out MBPP-test Unique AST Algos")
    ax.bar(x[1:] + w / 2, u_train[1:], width=w, color=cols[1:], alpha=0.40, edgecolor=cols[1:], linewidth=1.3, hatch="..", label="Train-Time Unique Algos Mined (80 tasks)")
    for i in range(len(order)):
        ax.text(x[i] - w / 2, u_eval[i] + 2.2, f"{u_eval[i]}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=cols[i])
        if i > 0:
            ax.text(x[i] + w / 2, u_train[i] + 2.2, f"{u_train[i]}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=cols[i])
    ax.annotate("+48.7% Held-Out Algos\n+28.4% Mined During RLVR",
                xy=(3.15, 174), xytext=(0.45, 166),
                fontsize=8.0, fontweight="bold", color="#1E3A8A",
                arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.3),
                bbox=dict(boxstyle="round,pad=0.28", fc="#EFF6FF", ec="#2563EB", lw=0.9))
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _, _ in order], fontsize=8.8)
    ax.set_ylabel("Count of Verified Distinct Python AST Algorithms")
    ax.set_title("B. Algorithmic Creativity: Exploration → Zero-Shot")
    ax.set_ylim(0, 205)
    ax.grid(True, axis="y", linestyle="--", alpha=0.3)
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.93)

    # Panel C: Honest Cross-Domain OOD GSM8K(N=64, Seed 777) Retention
    ax = axes[2]
    g1s = [s["gsm8k_pass_at_1_pct"] for _, _, _, s in order]
    g4s = [s["gsm8k_pass_at_4_pct"] for _, _, _, s in order]
    ax.bar(x - w / 2, g1s, width=w, color=cols, alpha=0.92, label="OOD GSM8K Pass@1 (%)")
    ax.bar(x + w / 2, g4s, width=w, color=cols, alpha=0.42, edgecolor=cols, linewidth=1.3, hatch="//", label="OOD GSM8K Pass@4 (%)")
    for i in range(len(order)):
        ax.text(x[i] - w / 2, g1s[i] + 0.45, f"{g1s[i]:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=cols[i])
        ax.text(x[i] + w / 2, g4s[i] + 0.45, f"{g4s[i]:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=cols[i])
    ax.text(0.5, 0.96,
            "Honest Seed-777 Audit (N = 64 GSM8K):\nSeed-2026's 4.0× OOD gap did NOT replicate on\nStandard FullAttnOnly, proving N=32 variance.\nAsymHybrid+FullAttnOnly leads OOD P@1 & P@4",
            transform=ax.transAxes, ha="center", va="top", fontsize=7.4, fontweight="bold",
            color="#92400E", bbox=dict(boxstyle="round,pad=0.30", fc="#FFFBEB", ec="#D97706", lw=0.9))
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _, _ in order], fontsize=8.8)
    ax.set_ylabel("Unseen Cross-Domain GSM8K-test Accuracy (%)  [N = 64]")
    ax.set_title("C. Honest Multi-Seed OOD Retention Audit")
    ax.set_ylim(0, 34.0)
    ax.grid(True, axis="y", linestyle="--", alpha=0.3)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.78), fontsize=7.8, frameon=True, framealpha=0.95)

    fig.suptitle("Independent Seed (777) High-Power Confirmation & Unified Synthesis (AsymHybrid + FullAttnOnly on Qwen3.5-2B)", fontsize=12.6, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = FIG_DIR / "fig5_exp05_seed777_confirmation_and_synthesis.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out}")


def main():
    e4_p = RES_DIR / "exp04_qwen35-2b_mbpp_rlvr_creativity.json"
    if e4_p.exists():
        make_fig4(json.load(open(e4_p)))
    e5_p = RES_DIR / "exp05_qwen35_2b_chasm_confirmation_seed777.json"
    if e5_p.exists():
        e5 = json.load(open(e5_p))
        if all(k in e5.get("arms", {}) for k in ("DeltaNetOnly_GRPO_s777", "FullAttnOnly_GRPO_s777", "AsymHybrid_FullAttnOnly_GRPO")):
            make_fig5(e5)


if __name__ == "__main__":
    main()
