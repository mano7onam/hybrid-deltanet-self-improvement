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
exp09_qwen35_4b_scale_replication.py
====================================
Second-Scale Replication of Online Verifiable Self-Improvement (`RLVR / GRPO`) on
2026 Hybrid `Qwen/Qwen3.5-4B` (32 layers = 24 `Gated DeltaNet` + 8 `Full Attention`)!

Tests 3 core arms over `R = 4` online rounds (`16` official `MBPP-train` tasks/round x `G = 8` =
`512` live Python executions/arm, zero gold labels):
  1. `Standard_GRPO_DeltaNetOnly`    (r=16 on 24 DeltaNet layers only)
  2. `Standard_GRPO_FullAttnOnly`    (r=48 on 8 Full-Attention layers only — param-matched!)
  3. `AsymHybrid_FullAttnOnly_Full`  (r=48 on 8 Full-Attn layers + Wave-2 WipeDN / SelfDiagnose_CleanReset + 1/sqrt(n_c))

Evaluates Round-0 Baseline & Final Round-4 checkpoint on:
  - Official `MBPP-test` (`N = 100`, `G = 4`: Pass@1, Pass@4, Unique Valid AST Algos, DN Spectral)
  - Official UNSEEN `HumanEval` (`N = 100`, `G = 4`: OOD Zero-Shot Code Transfer!)
  - Official `GSM8K-test` (`N = 48`, `G = 4`: OOD Math Retention!)
"""

from __future__ import annotations

import gc
import json
import math
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR / "src"))
sys.path.insert(0, str(LAB_DIR / "scripts"))

import exp04_hybrid_rlvr_creativity_self_improvement as e4
import exp08_r8_ablation_humaneval_mbpp257 as e8
from deltanet_state_surgery import get_hybrid_layer_partition
from verifiers_and_diversity import verify_mbpp_code

DEVICE = e4.DEVICE


def main():
    model_id = "Qwen/Qwen3.5-4B"
    n_rounds = 4
    tasks_per_round = 12
    seed = 4040

    torch.manual_seed(seed)
    np.random.seed(seed)

    print(f"\n============================================================================", flush=True)
    print(f"[EXP09] Second-Scale Replication on {model_id} (24 DN + 8 FA layers)", flush=True)
    print(f"        Eval: 64 MBPP-test + 64 UNSEEN HumanEval (128 paired tasks, G=4)", flush=True)
    print(f"============================================================================", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    base_model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map=DEVICE).eval()
    n_layers, layer_types, lin_layers, att_layers = get_hybrid_layer_partition(base_model)

    mbpp_train = list(load_dataset("google-research-datasets/mbpp", "sanitized", split="train"))
    mbpp_eval = list(load_dataset("google-research-datasets/mbpp", "sanitized", split="test"))[:64]
    he_eval = list(load_dataset("openai/openai_humaneval", split="test"))[:64]
    gsm_eval = list(load_dataset("openai/gsm8k", "main", split="test"))[:24]

    rng_ord = np.random.default_rng(seed)
    train_order = [mbpp_train[i] for i in rng_ord.permutation(len(mbpp_train))]

    out_path = LAB_DIR / "results" / "exp09_qwen35_4b_scale_replication.json"
    if out_path.exists():
        results = json.load(open(out_path))
    else:
        t0 = time.perf_counter()
        b_mbpp = e8.eval_mbpp_split(base_model, tokenizer, n_layers, layer_types, lin_layers, mbpp_eval, G=4, seed=4040)
        b_he = e8.eval_humaneval_split(base_model, tokenizer, n_layers, layer_types, he_eval, G=4, seed=8080)
        b_gsm = e8.eval_gsm8k_split(base_model, tokenizer, n_layers, layer_types, gsm_eval, G=4, seed=4444)
        results = {"model_id": model_id, "baseline_r0": {"mbpp64": b_mbpp, "humaneval64": b_he, "gsm8k24": b_gsm}, "arms": {}}
        json.dump(results, open(out_path, "w"), indent=2)
        sm, sh, sg = b_mbpp["summary"], b_he["summary"], b_gsm["summary"]
        print(
            f"  [R0 BASELINE 4B ({time.perf_counter()-t0:.1f}s)]\n"
            f"     MBPP(64)     : P@1={sm['p1_pct']:5.1f}% P@4={sm['p4_pct']:5.1f}% Algos={sm['total_uniq_ast']:3d} DN_Top1={100*sm['dn_top1']:.2f}%\n"
            f"     HumanEval(64): P@1={sh['p1_pct']:5.1f}% P@4={sh['p4_pct']:5.1f}% Algos={sh['total_uniq_ast']:3d}\n"
            f"     GSM8K(24)    : P@1={sg['p1_pct']:5.1f}% P@4={sg['p4_pct']:5.1f}%",
            flush=True,
        )

    arms = [
        ("Standard_GRPO_FullAttnOnly_4B",   "fullattn_only", 48, False, False),
        ("AsymHybrid_FullAttnOnly_Full_4B", "fullattn_only", 48, True,  True),
    ]

    for arm_name, scope, rank, use_asym, use_sw in arms:
        if arm_name in results["arms"] and "final_eval" in results["arms"][arm_name]:
            print(f"  [SKIP] {arm_name} already completed.", flush=True)
            continue

        t_arm = time.perf_counter()
        print(f"\n----------------------------------------------------------------------------", flush=True)
        print(f"  [ARM 4B] {arm_name} | scope={scope} r={rank} asym={use_asym} sw={use_sw}", flush=True)
        print(f"----------------------------------------------------------------------------", flush=True)

        e4.restore_base_from_lora(base_model)
        torch.manual_seed(seed)
        trainable = e4.inject_hybrid_lora(base_model, scope=scope, r=rank, alpha=float(2 * rank))
        optimizer = torch.optim.AdamW(trainable, lr=8.0e-5, weight_decay=0.01)

        round_logs = []
        base_ent = None
        for rnd in range(1, n_rounds + 1):
            t_r = time.perf_counter()
            start_idx = ((rnd - 1) * tasks_per_round) % len(train_order)
            round_tasks = [train_order[(start_idx + k) % len(train_order)] for k in range(tasks_per_round)]
            step_batch = []
            r_solved, r_uniq, r_rescued = 0, 0, 0

            for ti, task in enumerate(round_tasks):
                u = f"Write a concise Python function to solve the following task. Output ONLY a ```python``` code block.\n\nTask: {task['prompt']}\nExample test: {task['test_list'][0]}"
                p_ids, texts, seqs, tel = e8.generate_mbpp_rollouts_v2(
                    base_model, tokenizer, u, task, n_layers, layer_types, lin_layers,
                    G=8, max_new=150, temperature=0.85, use_asym_explore=use_asym,
                    failure_escape_mode="self_diagnose_clean_reset", seed=seed * 1000 + 10000 * rnd + ti * 37,
                )
                r_rescued += tel["w2_rescued_deadzone"]
                rewards, strat_keys = [], []
                for txt in texts:
                    v = verify_mbpp_code(txt, task["test_imports"], task["test_list"])
                    rewards.append(1.0 if v["correct"] else 0.0)
                    strat_keys.append(e4.canonical_ast_signature(v["ast_hist"]) if v["correct"] else "FAIL")
                n_ok = int(sum(rewards))
                if n_ok > 0:
                    r_solved += 1
                    r_uniq += len({sk for sk, rv in zip(strat_keys, rewards) if rv > 0.5})
                if 0 < n_ok < len(rewards):
                    r_arr = np.array(rewards, dtype=np.float64)
                    advs = (r_arr - r_arr.mean()) / (r_arr.std() + 1e-6)
                    if use_sw:
                        pos_counts = Counter(sk for sk, rv in zip(strat_keys, rewards) if rv > 0.5)
                        pos_ws = [1.0 / math.sqrt(pos_counts[sk]) for sk, rv in zip(strat_keys, rewards) if rv > 0.5]
                        mean_w = float(np.mean(pos_ws)) if pos_ws else 1.0
                        for gi in range(len(rewards)):
                            if rewards[gi] > 0.5:
                                advs[gi] *= (1.0 / math.sqrt(pos_counts[strat_keys[gi]])) / mean_w
                    pos_idx = sorted([i for i in range(len(rewards)) if rewards[i] > 0.5], key=lambda i: -advs[i])[:2]
                    neg_idx = [i for i in range(len(rewards)) if rewards[i] <= 0.5][:2]
                    for gi in pos_idx + neg_idx:
                        if len(seqs[gi]) >= 2:
                            step_batch.append({"prompt_ids": p_ids, "gen_ids": seqs[gi], "advantage": float(advs[gi])})

            train_stats = {"loss": 0.0, "mean_entropy": 0.0, "n_used": 0}
            if step_batch:
                n_chunks = min(3, max(1, len(step_batch) // 8))
                chunk_sz = math.ceil(len(step_batch) / n_chunks)
                losses, ents = [], []
                upd_mode = "asym_contrastive" if (use_asym and use_sw) else "standard"
                for ci in range(0, len(step_batch), chunk_sz):
                    st = e4.run_grpo_update_step(base_model, optimizer, trainable, step_batch[ci : ci + chunk_sz], mode=upd_mode, target_entropy=base_ent)
                    if base_ent is None and st["mean_entropy"] > 0:
                        base_ent = st["mean_entropy"]
                    losses.append(st["loss"])
                    ents.append(st["mean_entropy"])
                train_stats = {"loss": round(float(np.mean(losses)), 4), "mean_entropy": round(float(np.mean(ents)), 4), "n_used": len(step_batch)}
            print(f"    [R{rnd}/{n_rounds} | {time.perf_counter()-t_r:5.1f}s] Solved={r_solved:2d}/{tasks_per_round} UniqAlgos={r_uniq:2d} Rescued={r_rescued:2d} nGrad={train_stats['n_used']:2d} H={train_stats['mean_entropy']:.3f}", flush=True)
            round_logs.append({"round": rnd, "train_solved": r_solved, "train_uniq_algos": r_uniq, "w2_rescued_deadzone": r_rescued, "train_stats": train_stats})

        f_mbpp = e8.eval_mbpp_split(base_model, tokenizer, n_layers, layer_types, lin_layers, mbpp_eval, G=4, seed=4040)
        f_he = e8.eval_humaneval_split(base_model, tokenizer, n_layers, layer_types, he_eval, G=4, seed=8080)
        f_gsm = e8.eval_gsm8k_split(base_model, tokenizer, n_layers, layer_types, gsm_eval, G=4, seed=4444)
        sm, sh, sg = f_mbpp["summary"], f_he["summary"], f_gsm["summary"]
        print(
            f"  [FINAL 4B {arm_name} ({time.perf_counter()-t_arm:.1f}s)]\n"
            f"     MBPP(64)     : P@1={sm['p1_pct']:5.1f}% P@4={sm['p4_pct']:5.1f}% Algos={sm['total_uniq_ast']:3d} DN_Top1={100*sm['dn_top1']:.2f}%\n"
            f"     HumanEval(64): P@1={sh['p1_pct']:5.1f}% P@4={sh['p4_pct']:5.1f}% Algos={sh['total_uniq_ast']:3d}\n"
            f"     GSM8K(24)    : P@1={sg['p1_pct']:5.1f}% P@4={sg['p4_pct']:5.1f}%",
            flush=True,
        )
        results["arms"][arm_name] = {
            "scope": scope, "rank": rank, "use_asym": use_asym, "use_sw": use_sw,
            "trainable_params": sum(p.numel() for p in trainable),
            "rounds": round_logs, "final_eval": {"mbpp64": f_mbpp, "humaneval64": f_he, "gsm8k24": f_gsm},
        }
        json.dump(results, open(out_path, "w"), indent=2)
        del optimizer, trainable
        gc.collect()
        if DEVICE == "mps":
            torch.mps.empty_cache()

    e4.restore_base_from_lora(base_model)
    b0 = results["baseline_r0"]
    paired = {}
    for tgt in ("AsymHybrid_FullAttnOnly_Full_4B", "Standard_GRPO_FullAttnOnly_4B"):
        for base in ("Round0_Baseline", "Standard_GRPO_FullAttnOnly_4B"):
            if tgt == base:
                continue
            ev_t = results["arms"][tgt]["final_eval"]
            ev_b = b0 if base == "Round0_Baseline" else results["arms"][base]["final_eval"]
            paired[f"{tgt}_vs_{base}"] = {
                "mbpp64": e8.paired_compare(ev_t["mbpp64"]["items"], ev_b["mbpp64"]["items"], "p4"),
                "humaneval64": e8.paired_compare(ev_t["humaneval64"]["items"], ev_b["humaneval64"]["items"], "p4"),
                "combined128": e8.paired_compare(ev_t["mbpp64"]["items"] + ev_t["humaneval64"]["items"], ev_b["mbpp64"]["items"] + ev_b["humaneval64"]["items"], "p4"),
                "gsm8k24": e8.paired_compare(ev_t["gsm8k24"]["items"], ev_b["gsm8k24"]["items"], "p4"),
            }
    results["paired_stats"] = paired
    json.dump(results, open(out_path, "w"), indent=2)
    print("\n[EXP09 4B SCALE REPLICATION COMPLETE]", flush=True)
    for k, v in paired.items():
        print(f"  {k}: ALL128={v['combined128']} | HE64={v['humaneval64']}", flush=True)


if __name__ == "__main__":
    main()
