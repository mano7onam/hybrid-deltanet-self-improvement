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
exp07_failure_anchor_trap_dissection.py
=======================================
Causal Dissection of the `Full-Attention` Failure-Anchor Trap & Teacher-Free Escape from the
All-Fail Dead Zone across BOTH `Qwen/Qwen3.5-2B` and `Qwen/Qwen3.5-4B` on Official
`MBPP-test` (50 tasks) + Official `HumanEval` (50 tasks) = 100 Executable Python Tasks!

On EVERY verified Round-1 failure, compares 6 exact repair conditions (each with matched
`B = 4` parallel repair rollouts at `T = 0.8` and paired per-task RNG streams):
  1. `Standard_CodePlusError`          (prompt + broken_code + exact_traceback, both caches intact)
  2. `CodeOnly_NoError`                (prompt + broken_code + generic retry, no error message)
  3. `Blind_Indep_Resample`            (prompt ONLY, no broken_code, no error — blind baseline)
  4. `Wipe_FullAttn_Keep_DN_And_Error` (keep DeltaNet gist + traceback, wipe Full-Attn KV of broken_code)
  5. `CodeFree_ErrorOnly`              (prompt + exact verifier error ONLY — verbatim broken_code excised!)
  6. `SelfDiagnose_Then_CleanReset`    (1-sentence teacher-free bug diagnosis -> HARD wipe of broken_code!)

Measures exact `Repair@1`, `Repair@4`, code edit similarity (`1 - AST_dist` to broken code:
proving whether broken code traps the model into syntactic copying!), and paired Wilcoxon/McNemar tests!
"""

from __future__ import annotations

import copy
import gc
import json
import math
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import torch
from datasets import load_dataset
from scipy.stats import binomtest, wilcoxon
from transformers import AutoModelForCausalLM, AutoTokenizer

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR / "src"))
sys.path.insert(0, str(LAB_DIR / "scripts"))

import exp04_hybrid_rlvr_creativity_self_improvement as e4
from deltanet_state_surgery import get_hybrid_layer_partition, snapshot_hybrid_cache
from humaneval_verifier import verify_humaneval_code
from verifiers_and_diversity import pairwise_ast_strategy_diversity, verify_mbpp_code

DEVICE = e4.DEVICE


def build_task_pool() -> list[dict]:
    mbpp = list(load_dataset("google-research-datasets/mbpp", "sanitized", split="test"))[80:130]  # fresh 50 MBPP tasks!
    he = list(load_dataset("openai/openai_humaneval", split="test"))[:50]
    pool = []
    for pr in mbpp:
        u = f"Write a concise Python function to solve the following task. Output ONLY a ```python``` code block.\n\nTask: {pr['prompt']}\nExample test: {pr['test_list'][0]}"
        pool.append({"kind": "mbpp", "id": f"mbpp_{pr['task_id']}", "user_prompt": u, "raw": pr})
    for pr in he:
        u = f"Complete the following Python function accurately. Output ONLY a ```python``` code block containing the complete function.\n\n```python\n{pr['prompt']}\n```"
        pool.append({"kind": "humaneval", "id": pr["task_id"], "user_prompt": u, "raw": pr})
    return pool


def verify_task(item: dict, text: str) -> dict:
    if item["kind"] == "mbpp":
        pr = item["raw"]
        return verify_mbpp_code(text, pr["test_imports"], pr["test_list"])
    pr = item["raw"]
    return verify_humaneval_code(text, pr["prompt"], pr["test"], pr["entry_point"])


@torch.no_grad()
def run_for_scale(model_id: str, pool: list[dict]) -> dict:
    t0 = time.perf_counter()
    print(f"\n============================================================================", flush=True)
    print(f"[EXP07] Failure-Anchor Trap Dissection on {model_id} (100 MBPP+HumanEval tasks)", flush=True)
    print(f"============================================================================", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map=DEVICE).eval()
    n_layers, layer_types, lin_layers, att_layers = get_hybrid_layer_partition(model)

    cond_names = [
        "Standard_CodePlusError",
        "CodeOnly_NoError",
        "Blind_Indep_Resample",
        "Wipe_FullAttn_Keep_DN_And_Error",
        "CodeFree_ErrorOnly",
        "SelfDiagnose_Then_CleanReset",
    ]
    records = {c: [] for c in cond_names}
    n_r1_pass = 0
    n_r1_fail = 0

    for idx, item in enumerate(pool):
        u1 = item["user_prompt"]
        p1_txt = e4.format_chat(tokenizer, [{"role": "user", "content": u1}], enable_thinking=False)
        inp1 = tokenizer(p1_txt, return_tensors="pt").to(DEVICE)
        p1_len = inp1["input_ids"].shape[1]

        o1_p = model(**inp1, use_cache=True)
        snap_p = snapshot_hybrid_cache(o1_p.past_key_values, n_layers, layer_types)
        rep1_list, _ = e4.batched_sample_from_prefill(
            model, tokenizer, o1_p.logits[0, -1, :], o1_p.past_key_values, p1_len,
            n_layers, layer_types, B=1, max_new=170, temperature=0.0, seed=100 + idx,
        )
        rep1 = rep1_list[0]
        v1 = verify_task(item, rep1)
        if v1["correct"]:
            n_r1_pass += 1
            continue

        n_r1_fail += 1
        err_msg = v1.get("error", "Verification failed") or "AssertionError"
        broken_hist = v1.get("ast_hist", {})
        seed_base = 50000 + idx * 97

        # Helper to sample B=4 from a single prompt string
        def sample_prompt(msgs: list[dict]) -> list[str]:
            txt = e4.format_chat(tokenizer, msgs, enable_thinking=False)
            inp = tokenizer(txt, return_tensors="pt").to(DEVICE)
            o = model(**inp, use_cache=True)
            txts, _ = e4.batched_sample_from_prefill(
                model, tokenizer, o.logits[0, -1, :], o.past_key_values, inp["input_ids"].shape[1],
                n_layers, layer_types, B=4, max_new=170, temperature=0.8, seed=seed_base,
            )
            return txts

        outs = {}
        # 1. Standard_CodePlusError
        u_err = f"Your previous code failed verification with error: `{err_msg}`. Fix the bug and output ONLY a clean ```python``` code block."
        outs["Standard_CodePlusError"] = sample_prompt([{"role": "user", "content": u1}, {"role": "assistant", "content": rep1}, {"role": "user", "content": u_err}])

        # 2. CodeOnly_NoError
        u_noerr = "Your previous solution is incorrect. Write a corrected implementation and output ONLY a ```python``` code block."
        outs["CodeOnly_NoError"] = sample_prompt([{"role": "user", "content": u1}, {"role": "assistant", "content": rep1}, {"role": "user", "content": u_noerr}])

        # 3. Blind_Indep_Resample
        outs["Blind_Indep_Resample"] = sample_prompt([{"role": "user", "content": u1}])

        # 4. Wipe_FullAttn_Keep_DN_And_Error (keep DeltaNet gist of broken code + error text, wipe Full-Attn KV of broken code!)
        fb_msgs = [{"role": "user", "content": u1}, {"role": "assistant", "content": rep1}, {"role": "user", "content": u_err}]
        full_t2 = e4.format_chat(tokenizer, fb_msgs, enable_thinking=False)
        pref_t1 = p1_txt + rep1
        suf_ids = tokenizer.encode(full_t2[len(pref_t1):], add_special_tokens=False)
        r1_full_ids = tokenizer(pref_t1, return_tensors="pt").to(DEVICE)["input_ids"]
        r1_len = r1_full_ids.shape[1]
        o_r1 = model(input_ids=r1_full_ids, use_cache=True)
        pkv_wf = o_r1.past_key_values
        for li in att_layers:
            k_p, v_p = snap_p["kv"][li]
            pkv_wf.layers[li].keys = k_p.clone()
            pkv_wf.layers[li].values = v_p.clone()
        suf_t = torch.tensor([suf_ids], dtype=torch.long, device=DEVICE)
        pos_s = torch.arange(r1_len, r1_len + len(suf_ids), dtype=torch.long, device=DEVICE).unsqueeze(0)
        o_fb = model(input_ids=suf_t, past_key_values=pkv_wf, position_ids=pos_s, use_cache=True)
        outs["Wipe_FullAttn_Keep_DN_And_Error"], _ = e4.batched_sample_from_prefill(
            model, tokenizer, o_fb.logits[0, -1, :], o_fb.past_key_values, r1_len + len(suf_ids),
            n_layers, layer_types, B=4, max_new=170, temperature=0.8, seed=seed_base,
        )

        # 5. CodeFree_ErrorOnly (ZERO broken code tokens in context, 100% verifier diagnostic!)
        u_cf = f"{u1}\n\nImportant diagnostic warning: a prior implementation failed unit testing with `{err_msg}`. Carefully handle edge cases and avoid this exact failure mode."
        outs["CodeFree_ErrorOnly"] = sample_prompt([{"role": "user", "content": u_cf}])

        # 6. SelfDiagnose_Then_CleanReset (1-sentence abstract bug diagnosis, then HARD wipe of broken code!)
        diag_msgs = [
            {"role": "user", "content": u1},
            {"role": "assistant", "content": rep1},
            {"role": "user", "content": f"This code failed with `{err_msg}`. In ONE concise sentence (NO code), explain the logical/algorithmic mistake to avoid."},
        ]
        diag_txt = e4.format_chat(tokenizer, diag_msgs, enable_thinking=False)
        inp_d = tokenizer(diag_txt, return_tensors="pt").to(DEVICE)
        o_d = model(**inp_d, use_cache=True)
        diag_list, _ = e4.batched_sample_from_prefill(
            model, tokenizer, o_d.logits[0, -1, :], o_d.past_key_values, inp_d["input_ids"].shape[1],
            n_layers, layer_types, B=1, max_new=48, temperature=0.0, seed=seed_base,
        )
        pitfall = diag_list[0].replace("```", "").strip()[:220]
        u_reset = f"{u1}\n\nCrucial pitfall to avoid: {pitfall}\nWrite a fresh, clean implementation from scratch."
        outs["SelfDiagnose_Then_CleanReset"] = sample_prompt([{"role": "user", "content": u_reset}])

        for cn in cond_names:
            n_ok = 0
            ast_dists = []
            for txt in outs[cn]:
                v2 = verify_task(item, txt)
                if v2["correct"]:
                    n_ok += 1
                h2 = v2.get("ast_hist", {})
                if broken_hist and h2:
                    ast_dists.append(pairwise_ast_strategy_diversity([broken_hist, h2]))
            records[cn].append({
                "id": item["id"],
                "kind": item["kind"],
                "n_ok": n_ok,
                "rep1": e4.unbiased_pass_at_k(4, n_ok, 1),
                "rep4": e4.unbiased_pass_at_k(4, n_ok, 4),
                "mean_ast_escape_from_broken": float(np.mean(ast_dists)) if ast_dists else 0.0,
            })

        if n_r1_fail % 10 == 0:
            print(f"  [Progress {idx+1:3d}/100 | Failures={n_r1_fail:2d} | {time.perf_counter()-t0:.1f}s]", flush=True)
            for cn in cond_names:
                rs = records[cn]
                r1 = 100.0 * np.mean([x["rep1"] for x in rs])
                r4 = 100.0 * np.mean([x["rep4"] for x in rs])
                esc = np.mean([x["mean_ast_escape_from_broken"] for x in rs])
                print(f"    {cn:32s} | Repair@1={r1:5.1f}% | Repair@4={r4:5.1f}% | AST_Escape={esc:.4f}", flush=True)

    summary = {}
    for cn in cond_names:
        rs = records[cn]
        summary[cn] = {
            "n_failures": len(rs),
            "repair_at_1_pct": round(100.0 * float(np.mean([x["rep1"] for x in rs])), 2),
            "repair_at_4_pct": round(100.0 * float(np.mean([x["rep4"] for x in rs])), 2),
            "mean_ast_escape_from_broken": round(float(np.mean([x["mean_ast_escape_from_broken"] for x in rs])), 4),
        }

    tests = {}
    for tgt in ("CodeFree_ErrorOnly", "SelfDiagnose_Then_CleanReset", "Wipe_FullAttn_Keep_DN_And_Error", "Blind_Indep_Resample"):
        for base in ("Standard_CodePlusError", "Blind_Indep_Resample"):
            if tgt == base:
                continue
            xa = [x["rep1"] for x in records[tgt]]
            xb = [x["rep1"] for x in records[base]]
            diffs = [u - v for u, v in zip(xa, xb) if abs(u - v) > 1e-9]
            p_wx = float(wilcoxon(diffs, alternative="greater").pvalue) if len(diffs) >= 4 else 1.0
            ba = [int(x["rep4"] > 0.5) for x in records[tgt]]
            bb = [int(x["rep4"] > 0.5) for x in records[base]]
            w = sum(int(u == 1 and v == 0) for u, v in zip(ba, bb))
            l = sum(int(u == 0 and v == 1) for u, v in zip(ba, bb))
            p_mc = float(binomtest(w, w + l, 0.5, alternative="greater").pvalue) if (w + l) > 0 else 1.0
            tests[f"{tgt}_vs_{base}"] = {"rep1_wx_p": round(p_wx, 5), "rep4_wins": w, "rep4_losses": l, "rep4_mcn_p": round(p_mc, 5)}

    print(f"\n=== FINAL EXP07 RESULTS ON {model_id} (R1 Pass={n_r1_pass}, Verified R1 Failures={n_r1_fail}) ===", flush=True)
    for cn in cond_names:
        st = summary[cn]
        print(f"  {cn:32s} | Repair@1={st['repair_at_1_pct']:5.1f}% | Repair@4={st['repair_at_4_pct']:5.1f}% | AST_Escape={st['mean_ast_escape_from_broken']:.4f}", flush=True)
    print("  [Paired Tests]:", flush=True)
    for k, v in tests.items():
        if v["rep1_wx_p"] < 0.15 or v["rep4_mcn_p"] < 0.15:
            print(f"    {k:58s} | Rep1 Wx p={v['rep1_wx_p']:.4f} | Rep4 {v['rep4_wins']}-{v['rep4_losses']} McN p={v['rep4_mcn_p']:.4f}", flush=True)

    del model, tokenizer
    gc.collect()
    if DEVICE == "mps":
        torch.mps.empty_cache()

    return {"model_id": model_id, "r1_pass": n_r1_pass, "r1_fail": n_r1_fail, "elapsed_sec": round(time.perf_counter() - t0, 1), "summary": summary, "paired_tests": tests, "records": records}


def main():
    pool = build_task_pool()
    scales = sys.argv[1:] if len(sys.argv) > 1 else ["Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-4B"]
    out_path = LAB_DIR / "results" / "exp07_failure_anchor_trap_dissection.json"
    all_res = json.load(open(out_path)) if out_path.exists() else {}
    for mid in scales:
        all_res[mid] = run_for_scale(mid, pool)
        json.dump(all_res, open(out_path, "w"), indent=2)
    print(f"\n[EXP07 COMPLETE -> {out_path}]", flush=True)


if __name__ == "__main__":
    main()
