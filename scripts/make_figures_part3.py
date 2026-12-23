# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "matplotlib",
#   "numpy",
# ]
# ///
"""
make_figures_part3.py — Publication-Grade 300 DPI Figures 6 (exp06) & 7 (exp07)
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
    "font.size": 10.5,
    "axes.titlesize": 11.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.2,
    "xtick.labelsize": 9.3,
    "ytick.labelsize": 9.3,
    "legend.fontsize": 8.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

PAL = {"0.8B": "#2563EB", "2B": "#D97706", "4B": "#DC2626"}


def make_fig6(e6: dict):
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2), gridspec_kw={"width_ratios": [1.1, 1.0, 1.25]})
    scales = [("Qwen/Qwen3.5-0.8B", "0.8B"), ("Qwen/Qwen3.5-2B", "2B"), ("Qwen/Qwen3.5-4B", "4B")]

    # Panel A: Zero-BOS 8 Unique First Tokens vs Chat-Templated (t = 1..64)
    ax = axes[0]
    ts = [1, 2, 4, 8, 16, 32, 64]
    for mid, key in scales:
        raw_v = [e6[mid]["part_a_raw_zero_bos"]["by_length"][str(t)]["l0_cos_v1"] for t in ts]
        raw_e = [e6[mid]["part_a_raw_zero_bos"]["by_length"][str(t)]["mean_top1_energy"] for t in ts]
        ax.plot(ts, raw_v, marker="o", lw=2.2, color=PAL[key], label=f"{key} RAW L0 |cos(v₁)| (8 diff words)")
        ax.plot(ts, raw_e, marker="s", lw=1.6, linestyle="--", alpha=0.75, color=PAL[key], label=f"{key} RAW Mean E₁ (no BOS)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ts)
    ax.set_xticklabels([str(t) for t in ts])
    ax.annotate("Even at t=1 with 8/8 DIFFERENT words\n('def', 'Theorem', 'Autumn', '17', ...):\n4B L0 |cos(v₁)| = 0.965!",
                xy=(1, 0.965), xytext=(1.15, 0.785),
                fontsize=7.8, fontweight="bold", color="#991B1B",
                arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.2),
                bbox=dict(boxstyle="round,pad=0.26", fc="#FEF2F2", ec="#DC2626", lw=0.9))
    ax.set_xlabel("Sequence Prefix Length t (Zero BOS, Zero Chat Template)")
    ax.set_ylabel("Alignment |cos(v₁)|  /  Top-1 Energy E₁")
    ax.set_title("A. Zero-BOS Origin: Intrinsic Weight Attractor")
    ax.set_ylim(0.62, 1.03)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="lower right", fontsize=7.2, frameon=True, framealpha=0.95)

    # Panel B: Write-Gate β₀ Impulse (1.8× spike at t=0) & Long-Context Lock-in to L=2048
    ax = axes[1]
    x = np.arange(3)
    w = 0.25
    b0 = [e6[mid]["part_a_gates_raw"]["mean_beta_t0"] for mid, _ in scales]
    br = [e6[mid]["part_a_gates_raw"]["mean_beta_rest"] for mid, _ in scales]
    e2048 = [e6[mid]["part_b1_long_context"]["2048"]["top1_energy"] for mid, _ in scales]
    ax.bar(x - w, b0, width=w, color="#DC2626", label="Write Gate β at t=0 (1.8× Impulse)")
    ax.bar(x,     br, width=w, color="#94A3B8", label="Write Gate β at t>0 (Mean)")
    ax.bar(x + w, e2048, width=w, color="#0D9488", label="Top-1 Energy E₁ at L=2,048 Tokens")
    for i in range(3):
        ax.text(x[i] - w, b0[i] + 0.015, f"{b0[i]:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#991B1B")
        ax.text(x[i],     br[i] + 0.015, f"{br[i]:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#475569")
        ax.text(x[i] + w, e2048[i] + 0.015, f"{100*e2048[i]:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0F766E")
    ax.set_xticks(x)
    ax.set_xticklabels(["Qwen3.5\n0.8B", "Qwen3.5\n2B", "Qwen3.5\n4B"])
    ax.set_ylabel("Gate Magnitude / Energy Fraction")
    ax.set_title("B. β₀ Conv1d Impulse & L=2,048 Permanent Lock-In")
    ax.set_ylim(0, 1.08)
    ax.grid(True, axis="y", linestyle="--", alpha=0.3)
    ax.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.94)

    # Panel C: Sliding-Window KV Eviction (W=12) Unmasks Universal Double Dissociation!
    ax = axes[2]
    conds = [("Zero_Rank1_Sink", "Zero Sink\n(−85% E)"), ("Transplant_Haiku_Rank1_Sink", "Haiku Sink\nTransplant"), ("Transplant_Haiku_Semantic", "Haiku Sem\n(<15% E)")]
    xc = np.arange(len(conds))
    w = 0.25
    ax.axhline(0, color="#1E293B", lw=1.0)
    for si, (mid, key) in enumerate(scales):
        sw = e6[mid]["part_b2_sliding_window_bypass"]["Sliding_Window_KV_W12"]
        p0 = sw["Intact"]["ppl"]
        vals = [100.0 * (sw[c]["ppl"] - p0) / p0 for c, _ in conds]
        ax.bar(xc + (si - 1) * w, vals, width=w, color=PAL[key], label=f"{key} (W=12 Base PPL={p0:.2f})", alpha=0.92)
        for bi, v in enumerate(vals):
            ax.text(xc[bi] + (si - 1) * w, v + 1.5, f"{v:+.1f}%", ha="center", va="bottom", fontsize=7.7, fontweight="bold", color=PAL[key])
    ax.annotate("Under KV Eviction (W=12):\nHaiku Sink heals 92–95% of the\n+55–82% ZeroSink explosion;\n4B bypass flips to +9.3–10.2%!",
                xy=(1.0, 6.0), xytext=(0.72, 54.0),
                fontsize=7.9, fontweight="bold", color="#1E293B",
                arrowprops=dict(arrowstyle="->", color="#475569", lw=1.2),
                bbox=dict(boxstyle="round,pad=0.3", fc="#FFFBEB", ec="#D97706", lw=0.9))
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl in conds])
    ax.set_ylabel("GSM8K PPL Surge Under KV Eviction (%)")
    ax.set_title("C. Sliding-Window KV Eviction Unmasks DeltaNet")
    ax.set_ylim(0, 96)
    ax.grid(True, axis="y", linestyle="--", alpha=0.3)
    ax.legend(loc="upper right", fontsize=7.7, frameon=True, framealpha=0.94)

    fig.suptitle("Mechanistic Origin of the Gated DeltaNet Rank-1 Sink & Long-Horizon KV-Eviction Phase Transition (exp06)", fontsize=12.8, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = FIG_DIR / "fig6_exp06_sink_origin_and_sliding_window.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out}")


def make_fig7(e7: dict):
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2), gridspec_kw={"width_ratios": [1.15, 1.15, 1.0]})
    conds = [
        ("CodeOnly_NoError",                "Code Only\n(No Error)",       "#94A3B8"),
        ("Standard_CodePlusError",          "Standard Retry\n(Code+Error)", "#DC2626"),
        ("Blind_Indep_Resample",            "Blind Indep\nResample",        "#D97706"),
        ("CodeFree_ErrorOnly",              "Code-Free\nError Only",        "#0EA5E9"),
        ("Wipe_FullAttn_Keep_DN_And_Error", "Wipe FA KV\nKeep DN+Err",      "#059669"),
        ("SelfDiagnose_Then_CleanReset",    "SelfDiagnose\n+ CleanReset",   "#2563EB"),
    ]
    x = np.arange(len(conds))
    w = 0.36

    for pi, (mid, title_str) in enumerate([
        ("Qwen/Qwen3.5-2B", "A. Qwen3.5-2B (51 Verified Failures)"),
        ("Qwen/Qwen3.5-4B", "B. Qwen3.5-4B (36 Hard Failures)"),
    ]):
        ax = axes[pi]
        s = e7[mid]["summary"]
        r1 = [s[c]["repair_at_1_pct"] for c, _, _ in conds]
        r4 = [s[c]["repair_at_4_pct"] for c, _, _ in conds]
        cols = [col for _, _, col in conds]
        ax.bar(x - w / 2, r1, width=w, color=cols, alpha=0.92, label="Repair@1 (%)")
        ax.bar(x + w / 2, r4, width=w, color=cols, alpha=0.38, edgecolor=cols, linewidth=1.2, hatch="//", label="Repair@4 (%)")
        for i in range(len(conds)):
            ax.text(x[i] - w / 2, r1[i] + 0.6, f"{r1[i]:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=cols[i])
            ax.text(x[i] + w / 2, r4[i] + 0.6, f"{r4[i]:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=cols[i])
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl, _ in conds], fontsize=7.6)
        ax.set_ylabel("Verified Unit-Test Repair Rate (%)")
        ax.set_title(title_str)
        ax.set_ylim(0, 44 if pi == 0 else 35)
        ax.grid(True, axis="y", linestyle="--", alpha=0.3)
        ax.legend(loc="upper left", fontsize=8.0, frameon=True, framealpha=0.94)

        if pi == 0:
            ax.annotate("2.45× Rep@1 vs Std (Wx p=0.0042!)\nWipe FA: 2.3× Rep@4 (McN p=0.0059!)",
                        xy=(5 - w / 2, 18.2), xytext=(1.55, 36.8),
                        fontsize=7.6, fontweight="bold", color="#1E3A8A",
                        arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.2),
                        bbox=dict(boxstyle="round,pad=0.26", fc="#EFF6FF", ec="#2563EB", lw=0.9))
        else:
            ax.annotate("ONLY method winning on 4B:\n4.0× Blind Rep@1 (p=0.0205)\n3.0× Blind Rep@4 (p=0.0352)\n+5.6 pp over Standard!",
                        xy=(5 - w / 2, 18.6), xytext=(1.55, 25.5),
                        fontsize=7.6, fontweight="bold", color="#1E3A8A",
                        arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.2),
                        bbox=dict(boxstyle="round,pad=0.26", fc="#EFF6FF", ec="#2563EB", lw=0.9))

    # Panel C: Mechanistic Cause — AST Escape Distance from Broken Code (2B & 4B)
    ax = axes[2]
    esc2 = [e7["Qwen/Qwen3.5-2B"]["summary"][c]["mean_ast_escape_from_broken"] for c, _, _ in conds]
    esc4 = [e7["Qwen/Qwen3.5-4B"]["summary"][c]["mean_ast_escape_from_broken"] for c, _, _ in conds]
    ax.bar(x - w / 2, esc2, width=w, color="#D97706", alpha=0.9, label="Qwen3.5-2B AST Escape")
    ax.bar(x + w / 2, esc4, width=w, color="#DC2626", alpha=0.9, label="Qwen3.5-4B AST Escape")
    for i in range(len(conds)):
        ax.text(x[i] - w / 2, esc2[i] + 0.0025, f"{esc2[i]:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#B45309", rotation=0)
        ax.text(x[i] + w / 2, esc4[i] + 0.0025, f"{esc4[i]:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#991B1B", rotation=0)
    ax.annotate("Standard Retry Copy-Trap:\nAST Escape = 0.020–0.023\n(98% locked to broken code!)",
                xy=(1.0, 0.028), xytext=(0.45, 0.115),
                fontsize=7.8, fontweight="bold", color="#991B1B",
                arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.2),
                bbox=dict(boxstyle="round,pad=0.28", fc="#FEF2F2", ec="#DC2626", lw=0.9))
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in conds], fontsize=7.4)
    ax.set_ylabel("Mean AST Distance from Broken Attempt")
    ax.set_title("C. Why Standard Retry Fails: 98% Copy-Trap")
    ax.set_ylim(0, 0.145)
    ax.grid(True, axis="y", linestyle="--", alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.94)

    fig.suptitle("Dissecting the Failure-Anchor Trap & Teacher-Free Self-Repair Across 2B & 4B (2,088 Verified Executions, exp07)", fontsize=12.8, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = FIG_DIR / "fig7_exp07_failure_anchor_trap_2b_4b.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out}")


def main():
    make_fig6(json.load(open(RES_DIR / "exp06_rank1_sink_origin_and_long_context.json")))
    make_fig7(json.load(open(RES_DIR / "exp07_failure_anchor_trap_dissection.json")))


if __name__ == "__main__":
    main()
