# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "matplotlib",
#   "numpy",
# ]
# ///
"""
make_figure10.py — Publication-Grade 300 DPI Figure 10:
Token- and Compute-Matched Fairness Audit (exp10b): SelfDiagnose_Then_CleanReset (B=4)
vs. Matched (B=4) and +25% Extra-Rollout Handicapped (B=5) Baselines across BOTH
Qwen3.5-2B (51 failures), Qwen3.5-4B (36 failures), and Pooled N=87 Failures.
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
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 9.2,
    "legend.fontsize": 7.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})


def main():
    d = json.load(open(RES_DIR / "exp10b_token_matched_repair_audit.json"))
    conds = [
        ("Standard_CodePlusError_B4",       "Std\n(B=4)",        "#94A3B8"),
        ("Standard_CodePlusError_B5",       "Std\n(B=5, +25%)",  "#475569"),
        ("Blind_Indep_Resample_B4",         "Blind\n(B=4)",      "#F59E0B"),
        ("Blind_Indep_Resample_B5",         "Blind\n(B=5, +25%)","#D97706"),
        ("SelfDiagnose_Then_CleanReset_B4", "SelfDiag+\nReset (B=4)", "#2563EB"),
    ]
    x = np.arange(len(conds))
    w = 0.37
    cols = [c for _, _, c in conds]

    fig, axes = plt.subplots(1, 3, figsize=(18.4, 5.4), gridspec_kw={"width_ratios": [1.05, 1.05, 1.15]})

    # Panels A & B: Qwen3.5-2B and Qwen3.5-4B Repair@1 & Repair@B
    for ax_idx, (mid, title, ylim_hi, note_txt, note_xy, note_txy) in enumerate([
        (
            "Qwen/Qwen3.5-2B",
            "A. Qwen3.5-2B (51 Verified Failures)",
            44.0,
            "vs Std B=5 (0.85× gen toks):\nRep@1 2.50× (p=0.0069)\nRep@4 vs @5: 29.4% vs 15.7%\n(9-2, McNemar p=0.0654)",
            (4 + w / 2, 31.2),
            (0.02, 32.8),
        ),
        (
            "Qwen/Qwen3.5-4B",
            "B. Qwen3.5-4B (36 Hard Failures)",
            37.0,
            "vs Blind B=5 (0.91× gen toks):\nRep@1 5.0× (p=0.0156)\nRep@4 vs @5: 25.0% vs 8.3%\n(7-1, McNemar p=0.0703)",
            (4 + w / 2, 27.0),
            (1.15, 27.6),
        ),
    ]):
        ax = axes[ax_idx]
        s = d[mid]["summary"]
        r1 = [s[k]["repair_at_1_pct"] for k, _, _ in conds]
        rB = [s[k]["repair_at_B_pct"] for k, _, _ in conds]
        gt = [s[k]["mean_gen_tokens"] for k, _, _ in conds]
        ax.bar(x - w / 2, r1, width=w, color=cols, alpha=0.92, label="Repair@1 (%)")
        ax.bar(x + w / 2, rB, width=w, color=cols, alpha=0.38, edgecolor=cols, linewidth=1.2, hatch="//", label="Repair@B (B=4 or B=5)")
        for i in range(len(conds)):
            ax.text(x[i] - w / 2, r1[i] + 0.6, f"{r1[i]:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=cols[i])
            ax.text(x[i] + w / 2, rB[i] + 0.6, f"{rB[i]:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=cols[i])
        ax.annotate(note_txt, xy=note_xy, xytext=note_txy,
                    fontsize=7.3, fontweight="bold", color="#1E3A8A",
                    arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.2),
                    bbox=dict(boxstyle="round,pad=0.28", fc="#EFF6FF", ec="#2563EB", lw=0.95))
        ax.set_xticks(x)
        ax.set_xticklabels([f"{lbl}\n({gt[i]:.0f} tok)" for i, (_, lbl, _) in enumerate(conds)], fontsize=7.6)
        ax.set_ylabel("Verified Bug Repair Rate (%)")
        ax.set_title(title)
        ax.set_ylim(0, ylim_hi)
        ax.grid(True, axis="y", linestyle="--", alpha=0.3)
        ax.legend(loc="upper right" if ax_idx == 0 else "upper left", fontsize=7.6, frameon=True, framealpha=0.95)

    # Panel C: Pooled N=87 Decode-Token Efficiency Frontier (Mean Generated Tokens vs Pooled Repair@1 and Repair@B)
    ax = axes[2]
    s2 = d["Qwen/Qwen3.5-2B"]["summary"]
    s4 = d["Qwen/Qwen3.5-4B"]["summary"]
    n2, n4 = 51, 36
    pooled_gt, pooled_r1, pooled_rB = [], [], []
    for k, _, _ in conds:
        gt = (n2 * s2[k]["mean_gen_tokens"] + n4 * s4[k]["mean_gen_tokens"]) / (n2 + n4)
        r1 = (n2 * s2[k]["repair_at_1_pct"] + n4 * s4[k]["repair_at_1_pct"]) / (n2 + n4)
        rB = (n2 * s2[k]["repair_at_B_pct"] + n4 * s4[k]["repair_at_B_pct"]) / (n2 + n4)
        pooled_gt.append(gt)
        pooled_r1.append(r1)
        pooled_rB.append(rB)

    # Connect B=4 -> B=5 trajectories for Std and Blind to show diminishing returns
    ax.annotate("", xy=(pooled_gt[1], pooled_rB[1]), xytext=(pooled_gt[0], pooled_rB[0]),
                arrowprops=dict(arrowstyle="->", color="#475569", lw=1.6, ls="--"))
    ax.annotate("", xy=(pooled_gt[3], pooled_rB[3]), xytext=(pooled_gt[2], pooled_rB[2]),
                arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.6, ls="--"))

    markers = ["o", "s", "^", "D", "*"]
    sizes = [110, 115, 115, 115, 300]
    short_names = ["Std B=4", "Std B=5 (+25%)", "Blind B=4", "Blind B=5 (+25%)", "SelfDiag+Reset (B=4)"]
    offsets_rB = [(-16, -28), (-46, -28), (-16, 12), (-38, 12), (12, -14)]
    for i in range(len(conds)):
        ax.scatter(pooled_gt[i], pooled_rB[i], s=sizes[i], c=cols[i], marker=markers[i], edgecolors="black", linewidths=0.9, zorder=5)
        ax.annotate(f"{short_names[i]}\n({pooled_gt[i]:.0f} tok, {pooled_rB[i]:.1f}%)",
                    xy=(pooled_gt[i], pooled_rB[i]), xytext=offsets_rB[i], textcoords="offset points",
                    fontsize=7.4, fontweight="bold" if i == 4 else "normal", color=cols[i] if i == 4 else "#1E293B")

    # Vertical reference line at SelfDiagnose gen tokens
    ax.axvline(pooled_gt[4], color="#2563EB", linestyle=":", linewidth=1.3, alpha=0.75)
    ax.annotate("Decode-Token Efficiency (Pooled N = 87, 2-sided):\nSelfDiag+Reset (B=4) uses 12.3% fewer\ngenerated tokens than Std B=5 (565 vs 644)\nyet improves Rep@1 (16.1% vs 9.2%, p=0.0193)\n& Rep@B (27.6% vs 18.4%, 12-4 p=0.0768)",
                xy=(pooled_gt[4], pooled_rB[4] + 0.5), xytext=(486, 31.8),
                fontsize=7.3, fontweight="bold", color="#065F46",
                arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2),
                bbox=dict(boxstyle="round,pad=0.28", fc="#ECFDF5", ec="#059669", lw=0.95))

    ax.set_xlabel("Mean Autoregressive Generated Tokens / Failure (incl. Diagnosis)")
    ax.set_ylabel("Pooled Repair@B Rate (%)  [N = 87 Failures]")
    ax.set_title("C. Decode-Token Pareto Frontier (Pooled 2B + 4B)")
    ax.set_xlim(478, 682)
    ax.set_ylim(12.0, 41.0)
    ax.grid(True, linestyle="--", alpha=0.3)

    fig.suptitle("Exact Token- & Compute-Matched Fairness Audit: SelfDiagnose+CleanReset (B=4) vs +25% Extra-Rollout (B=5) Baselines", fontsize=12.4, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = FIG_DIR / "fig10_exp10b_token_matched_repair_audit.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out}")


if __name__ == "__main__":
    main()
