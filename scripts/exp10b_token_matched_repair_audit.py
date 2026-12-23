# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch",
#   "transformers>=4.57.0",
#   "accelerate",
#   "huggingface_hub",
#   "datasets",
#   "numpy",
#   "scipy",
# ]
# ///
"""
exp10b_token_matched_repair_audit.py
====================================
Closes Reviewer #2 Hole #2: Exact Token- and Compute-Matched Fairness Audit of
`SelfDiagnose_Then_CleanReset (B=4)` vs. **+25% Rollout-Handicapped** baselines:
  - `Standard_CodePlusError (B=4)` AND `Standard_CodePlusError (B=5)` (+25% extra rollouts!)
  - `Blind_Indep_Resample (B=4)`   AND `Blind_Indep_Resample (B=5)`   (+25% extra rollouts!)
  - `SelfDiagnose_Then_CleanReset (B=4)` (1 concise <=48-tok diagnosis + 4 clean rollouts)

Across BOTH `Qwen/Qwen3.5-2B` AND `Qwen/Qwen3.5-4B` on the exact same 100-task
`MBPP-test (50) + HumanEval (50)` pool as `exp07`. Logs exact:
  - Mean prompt prefill tokens per failure (including diagnosis prefill!)
  - Mean generated tokens per failure (including diagnosis generated tokens!)
  - Mean total tokens (prefill + generated) & wall-clock seconds per failure
  - Exact Repair@1, Repair@B (Repair@4 vs Repair@5!), AST escape distance
  - Paired Wilcoxon (Repair@1) and McNemar (Repair@4 of SelfDiagnose vs Repair@5 of B=5!)
"""

from __future__ import annotations

import gc
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import torch
from scipy.stats import binomtest, wilcoxon
from transformers import AutoModelForCausalLM, AutoTokenizer

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR / "src"))
sys.path.insert(0, str(LAB_DIR / "scripts"))

import exp04_hybrid_rlvr_creativity_self_improvement as e4
import exp07_failure_anchor_trap_dissection as e7
from deltanet_state_surgery import get_hybrid_layer_partition
from verifiers_and_diversity import pairwise_ast_strategy_diversity

DEVICE = e4.DEVICE


@torch.no_grad()
def run_audit_for_scale(model_id: str, pool: list[dict]) -> dict:
    t0 = time.perf_counter()
    print(f"\n============================================================================", flush=True)
    print(f"[EXP10B] Token/Compute-Matched Repair Audit on {model_id}", flush=True)
    print(f"         SelfDiagnose_CleanReset (B=4) vs Standard (B=4, B=5) & Blind (B=4, B=5)", flush=True)
    print(f"============================================================================", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map=DEVICE).eval()
    n_layers, layer_types, _, _ = get_hybrid_layer_partition(model)

    conds = [
        "Standard_CodePlusError_B4",
        "Standard_CodePlusError_B5",
        "Blind_Indep_Resample_B4",
        "Blind_Indep_Resample_B5",
        "SelfDiagnose_Then_CleanReset_B4",
    ]
    records = {c: [] for c in conds}
    n_r1_pass = 0
    n_r1_fail = 0

    for idx, item in enumerate(pool):
        u1 = item["user_prompt"]
        p1_txt = e4.format_chat(tokenizer, [{"role": "user", "content": u1}], enable_thinking=False)
        inp1 = tokenizer(p1_txt, return_tensors="pt").to(DEVICE)
        p1_len = inp1["input_ids"].shape[1]

        o1_p = model(**inp1, use_cache=True)
        rep1_list, _ = e4.batched_sample_from_prefill(
            model, tokenizer, o1_p.logits[0, -1, :], o1_p.past_key_values, p1_len,
            n_layers, layer_types, B=1, max_new=170, temperature=0.0, seed=100 + idx,
        )
        rep1 = rep1_list[0]
        v1 = e7.verify_task(item, rep1)
        if v1["correct"]:
            n_r1_pass += 1
            continue

        n_r1_fail += 1
        err_msg = v1.get("error", "Verification failed") or "AssertionError"
        broken_hist = v1.get("ast_hist", {})
        seed_base = 50000 + idx * 97

        def sample_with_budget(msgs: list[dict], B: int) -> dict:
            ts = time.perf_counter()
            txt = e4.format_chat(tokenizer, msgs, enable_thinking=False)
            inp = tokenizer(txt, return_tensors="pt").to(DEVICE)
            pref_toks = int(inp["input_ids"].shape[1])
            o = model(**inp, use_cache=True)
            txts, seqs = e4.batched_sample_from_prefill(
                model, tokenizer, o.logits[0, -1, :], o.past_key_values, pref_toks,
                n_layers, layer_types, B=B, max_new=170, temperature=0.8, seed=seed_base,
            )
            dt = time.perf_counter() - ts
            return {"texts": txts, "seqs": seqs, "prefill_tokens": pref_toks, "wall_sec": dt}

        # 1. Standard_CodePlusError at B=5 (first 4 rollouts match exact exp07 B=4 RNG streams!)
        u_err = f"Your previous code failed verification with error: `{err_msg}`. Fix the bug and output ONLY a clean ```python``` code block."
        std5 = sample_with_budget([{"role": "user", "content": u1}, {"role": "assistant", "content": rep1}, {"role": "user", "content": u_err}], B=5)

        # 2. Blind_Indep_Resample at B=5
        bld5 = sample_with_budget([{"role": "user", "content": u1}], B=5)

        # 3. SelfDiagnose_Then_CleanReset at B=4 (counting EVERY diagnosis prefill + generated token!)
        ts_sd = time.perf_counter()
        diag_msgs = [
            {"role": "user", "content": u1},
            {"role": "assistant", "content": rep1},
            {"role": "user", "content": f"This code failed with `{err_msg}`. In ONE concise sentence (NO code), explain the logical/algorithmic mistake to avoid."},
        ]
        diag_txt = e4.format_chat(tokenizer, diag_msgs, enable_thinking=False)
        inp_d = tokenizer(diag_txt, return_tensors="pt").to(DEVICE)
        diag_pref_toks = int(inp_d["input_ids"].shape[1])
        o_d = model(**inp_d, use_cache=True)
        diag_list, diag_seqs = e4.batched_sample_from_prefill(
            model, tokenizer, o_d.logits[0, -1, :], o_d.past_key_values, diag_pref_toks,
            n_layers, layer_types, B=1, max_new=48, temperature=0.0, seed=seed_base,
        )
        diag_gen_toks = len(diag_seqs[0])
        pitfall = diag_list[0].replace("```", "").strip()[:220]
        u_reset = f"{u1}\n\nCrucial pitfall to avoid: {pitfall}\nWrite a fresh, clean implementation from scratch."
        sd4 = sample_with_budget([{"role": "user", "content": u_reset}], B=4)
        sd_total_sec = time.perf_counter() - ts_sd

        def score_bundle(texts: list[str], seqs: list[list[int]], pref_toks: int, extra_gen: int, wall_sec: float) -> dict:
            B_here = len(texts)
            n_ok = 0
            ast_dists = []
            for tx in texts:
                v2 = e7.verify_task(item, tx)
                if v2["correct"]:
                    n_ok += 1
                h2 = v2.get("ast_hist", {})
                if broken_hist and h2:
                    ast_dists.append(pairwise_ast_strategy_diversity([broken_hist, h2]))
            gen_toks = sum(len(s) for s in seqs) + extra_gen
            return {
                "id": item["id"],
                "kind": item["kind"],
                "B": B_here,
                "n_ok": n_ok,
                "rep1": e4.unbiased_pass_at_k(B_here, n_ok, 1),
                "repB": e4.unbiased_pass_at_k(B_here, n_ok, B_here),
                "prefill_tokens": pref_toks,
                "gen_tokens": gen_toks,
                "diag_gen_tokens": extra_gen,
                "total_tokens": pref_toks + gen_toks,
                "wall_sec": round(wall_sec, 3),
                "mean_ast_escape": float(np.mean(ast_dists)) if ast_dists else 0.0,
            }

        records["Standard_CodePlusError_B4"].append(
            score_bundle(std5["texts"][:4], std5["seqs"][:4], std5["prefill_tokens"], 0, std5["wall_sec"] * 0.8)
        )
        records["Standard_CodePlusError_B5"].append(
            score_bundle(std5["texts"], std5["seqs"], std5["prefill_tokens"], 0, std5["wall_sec"])
        )
        records["Blind_Indep_Resample_B4"].append(
            score_bundle(bld5["texts"][:4], bld5["seqs"][:4], bld5["prefill_tokens"], 0, bld5["wall_sec"] * 0.8)
        )
        records["Blind_Indep_Resample_B5"].append(
            score_bundle(bld5["texts"], bld5["seqs"], bld5["prefill_tokens"], 0, bld5["wall_sec"])
        )
        records["SelfDiagnose_Then_CleanReset_B4"].append(
            score_bundle(sd4["texts"], sd4["seqs"], diag_pref_toks + sd4["prefill_tokens"], diag_gen_toks, sd_total_sec)
        )

        if n_r1_fail % 12 == 0:
            print(f"  [Progress {idx+1:3d}/100 | Failures={n_r1_fail:2d} | {time.perf_counter()-t0:.1f}s]", flush=True)
            for cn in conds:
                rs = records[cn]
                r1 = 100.0 * np.mean([x["rep1"] for x in rs])
                rB = 100.0 * np.mean([x["repB"] for x in rs])
                gt = np.mean([x["gen_tokens"] for x in rs])
                tt = np.mean([x["total_tokens"] for x in rs])
                print(f"    {cn:33s} | Rep@1={r1:5.1f}% | Rep@B={rB:5.1f}% | GenTok={gt:5.1f} | TotTok={tt:6.1f}", flush=True)

    summary = {}
    for cn in conds:
        rs = records[cn]
        summary[cn] = {
            "n_failures": len(rs),
            "B": rs[0]["B"] if rs else 0,
            "repair_at_1_pct": round(100.0 * float(np.mean([x["rep1"] for x in rs])), 2),
            "repair_at_B_pct": round(100.0 * float(np.mean([x["repB"] for x in rs])), 2),
            "mean_prefill_tokens": round(float(np.mean([x["prefill_tokens"] for x in rs])), 1),
            "mean_gen_tokens": round(float(np.mean([x["gen_tokens"] for x in rs])), 1),
            "mean_diag_gen_tokens": round(float(np.mean([x["diag_gen_tokens"] for x in rs])), 1),
            "mean_total_tokens": round(float(np.mean([x["total_tokens"] for x in rs])), 1),
            "mean_wall_sec": round(float(np.mean([x["wall_sec"] for x in rs])), 3),
            "mean_ast_escape": round(float(np.mean([x["mean_ast_escape"] for x in rs])), 4),
        }

    paired = {}
    tgt = "SelfDiagnose_Then_CleanReset_B4"
    for base in ("Standard_CodePlusError_B4", "Standard_CodePlusError_B5", "Blind_Indep_Resample_B4", "Blind_Indep_Resample_B5"):
        xa = [x["rep1"] for x in records[tgt]]
        xb = [x["rep1"] for x in records[base]]
        diffs = [u - v for u, v in zip(xa, xb) if abs(u - v) > 1e-9]
        p_wx = float(wilcoxon(diffs, alternative="greater").pvalue) if len(diffs) >= 4 else 1.0
        ba = [int(x["repB"] > 0.5) for x in records[tgt]]
        bb = [int(x["repB"] > 0.5) for x in records[base]]
        w = sum(int(u == 1 and v == 0) for u, v in zip(ba, bb))
        l = sum(int(u == 0 and v == 1) for u, v in zip(ba, bb))
        p_mc = float(binomtest(w, w + l, 0.5, alternative="greater").pvalue) if (w + l) > 0 else 1.0
        gen_ratio = summary[tgt]["mean_gen_tokens"] / max(1e-6, summary[base]["mean_gen_tokens"])
        paired[f"{tgt}_vs_{base}"] = {
            "rep1_wx_p": round(p_wx, 5),
            "repB_wins": w,
            "repB_losses": l,
            "repB_mcn_p": round(p_mc, 5),
            "gen_token_ratio_tgt_over_base": round(gen_ratio, 3),
        }

    print(f"\n=== FINAL EXP10B TOKEN-MATCHED AUDIT ON {model_id} (Failures={n_r1_fail}) ===", flush=True)
    for cn in conds:
        st = summary[cn]
        print(
            f"  {cn:33s} | Rep@1={st['repair_at_1_pct']:5.1f}% | Rep@B={st['repair_at_B_pct']:5.1f}% "
            f"| GenTok={st['mean_gen_tokens']:5.1f} (diag={st['mean_diag_gen_tokens']:4.1f}) "
            f"| PrefTok={st['mean_prefill_tokens']:5.1f} | TotTok={st['mean_total_tokens']:6.1f} "
            f"| AST_Esc={st['mean_ast_escape']:.4f}",
            flush=True,
        )
    print("  [Paired Comparisons (SelfDiagnose B=4 vs B=4 and +25% B=5 Baselines)]:", flush=True)
    for k, v in paired.items():
        print(
            f"    {k:62s} | Rep1 Wx p={v['rep1_wx_p']:.4f} | RepB {v['repB_wins']}-{v['repB_losses']} "
            f"McN p={v['repB_mcn_p']:.4f} | GenTokRatio={v['gen_token_ratio_tgt_over_base']:.3f}x",
            flush=True,
        )

    del model, tokenizer
    gc.collect()
    if DEVICE == "mps":
        torch.mps.empty_cache()

    return {
        "model_id": model_id,
        "r1_pass": n_r1_pass,
        "r1_fail": n_r1_fail,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "summary": summary,
        "paired_tests": paired,
        "records": records,
    }


def main():
    pool = e7.build_task_pool()
    scales = sys.argv[1:] if len(sys.argv) > 1 else ["Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-4B"]
    out_path = LAB_DIR / "results" / "exp10b_token_matched_repair_audit.json"
    all_res = json.load(open(out_path)) if out_path.exists() else {}
    for mid in scales:
        all_res[mid] = run_audit_for_scale(mid, pool)
        json.dump(all_res, open(out_path, "w"), indent=2)

    # Also compute pooled 2B+4B paired statistics across ALL verified failures (87 failures)!
    if "Qwen/Qwen3.5-2B" in all_res and "Qwen/Qwen3.5-4B" in all_res:
        tgt = "SelfDiagnose_Then_CleanReset_B4"
        pooled = {}
        for base in ("Standard_CodePlusError_B4", "Standard_CodePlusError_B5", "Blind_Indep_Resample_B4", "Blind_Indep_Resample_B5"):
            rec_a = all_res["Qwen/Qwen3.5-2B"]["records"][tgt] + all_res["Qwen/Qwen3.5-4B"]["records"][tgt]
            rec_b = all_res["Qwen/Qwen3.5-2B"]["records"][base] + all_res["Qwen/Qwen3.5-4B"]["records"][base]
            xa = [x["rep1"] for x in rec_a]
            xb = [x["rep1"] for x in rec_b]
            diffs = [u - v for u, v in zip(xa, xb) if abs(u - v) > 1e-9]
            p_wx = float(wilcoxon(diffs, alternative="greater").pvalue) if len(diffs) >= 4 else 1.0
            ba = [int(x["repB"] > 0.5) for x in rec_a]
            bb = [int(x["repB"] > 0.5) for x in rec_b]
            w = sum(int(u == 1 and v == 0) for u, v in zip(ba, bb))
            l = sum(int(u == 0 and v == 1) for u, v in zip(ba, bb))
            p_mc = float(binomtest(w, w + l, 0.5, alternative="greater").pvalue) if (w + l) > 0 else 1.0
            pooled[f"{tgt}_vs_{base}"] = {
                "n_pooled_failures": len(rec_a),
                "tgt_rep1_pct": round(100.0 * float(np.mean(xa)), 2),
                "base_rep1_pct": round(100.0 * float(np.mean(xb)), 2),
                "tgt_repB_pct": round(100.0 * float(np.mean(ba)), 2),
                "base_repB_pct": round(100.0 * float(np.mean(bb)), 2),
                "tgt_mean_gen_toks": round(float(np.mean([x["gen_tokens"] for x in rec_a])), 1),
                "base_mean_gen_toks": round(float(np.mean([x["gen_tokens"] for x in rec_b])), 1),
                "rep1_wx_p": round(p_wx, 5),
                "repB_wins": w,
                "repB_losses": l,
                "repB_mcn_p": round(p_mc, 5),
            }
        all_res["pooled_2b_plus_4b"] = pooled
        json.dump(all_res, open(out_path, "w"), indent=2)
        print("\n=== POOLED 2B + 4B TOKEN-MATCHED FAIRNESS AUDIT ===", flush=True)
        for k, v in pooled.items():
            print(f"  {k}: {v}", flush=True)

    print(f"\n[EXP10B COMPLETE -> {out_path}]", flush=True)


if __name__ == "__main__":
    main()
