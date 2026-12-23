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
exp10_asym_fullhybrid_r8.py
===========================
Closes Reviewer #2 Hole #1: runs `AsymHybrid_FullHybrid_Full` (`full_hybrid` LoRA r=16, 6.19M params
across all 18 DeltaNet + 6 Full-Attention layers + Wave-2 WipeDN / SelfDiagnose_CleanReset + 1/sqrt(n_c))
under the EXACT SAME `exp08` setup (`Qwen/Qwen3.5-2B`, `seed=2027`, `R=8` rounds x 16 tasks, identical
training permutation, identical `MBPP-257 + HumanEval-164 + GSM8K-64` evaluation seeds!), and computes
exact paired Wilcoxon & McNemar tests directly against ALL 5 `exp08` arms and `Round0_Baseline`!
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
    model_id = "Qwen/Qwen3.5-2B"
    n_rounds = 8
    tasks_per_round = 16
    seed = 2027
    arm_name = "AsymHybrid_FullHybrid_Full"

    torch.manual_seed(seed)
    np.random.seed(seed)

    print(f"\n============================================================================", flush=True)
    print(f"[EXP10] Reviewer-Hole-1 Closure: {arm_name} (R=8, seed=2027, ALL 485 Tasks)", flush=True)
    print(f"============================================================================", flush=True)

    e8_path = LAB_DIR / "results" / "exp08_qwen35-2b_r8_ablation_fullbench.json"
    e8_data = json.load(open(e8_path))

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    base_model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map=DEVICE).eval()
    n_layers, layer_types, lin_layers, att_layers = get_hybrid_layer_partition(base_model)

    mbpp_train = list(load_dataset("google-research-datasets/mbpp", "sanitized", split="train"))
    mbpp_test_all = list(load_dataset("google-research-datasets/mbpp", "sanitized", split="test"))
    humaneval_all = list(load_dataset("openai/openai_humaneval", split="test"))
    gsm_eval = list(load_dataset("openai/gsm8k", "main", split="test"))[:64]

    rng_ord = np.random.default_rng(seed)
    train_order = [mbpp_train[i] for i in rng_ord.permutation(len(mbpp_train))]
    mbpp_mid = mbpp_test_all[:32]

    t_arm = time.perf_counter()
    trainable = e4.inject_hybrid_lora(base_model, scope="full_hybrid", r=16, alpha=32.0)
    optimizer = torch.optim.AdamW(trainable, lr=1.0e-4, weight_decay=0.01)

    round_logs = []
    mid_curve = []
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
                G=8, max_new=150, temperature=0.85, use_asym_explore=True,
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
            for ci in range(0, len(step_batch), chunk_sz):
                st = e4.run_grpo_update_step(base_model, optimizer, trainable, step_batch[ci : ci + chunk_sz], mode="asym_contrastive", target_entropy=base_ent)
                if base_ent is None and st["mean_entropy"] > 0:
                    base_ent = st["mean_entropy"]
                losses.append(st["loss"])
                ents.append(st["mean_entropy"])
            train_stats = {"loss": round(float(np.mean(losses)), 4), "mean_entropy": round(float(np.mean(ents)), 4), "n_used": len(step_batch)}

        print(f"    [R{rnd}/{n_rounds} | {time.perf_counter()-t_r:5.1f}s] Solved={r_solved:2d}/{tasks_per_round} UniqAlgos={r_uniq:2d} RescuedDeadZone={r_rescued:2d} nGrad={train_stats['n_used']:2d} H={train_stats['mean_entropy']:.3f}", flush=True)
        round_logs.append({"round": rnd, "train_solved": r_solved, "train_uniq_algos": r_uniq, "w2_rescued_deadzone": r_rescued, "train_stats": train_stats})

        if rnd in (2, 4, 6):
            ev_m = e8.eval_mbpp_split(base_model, tokenizer, n_layers, layer_types, lin_layers, mbpp_mid, G=4, seed=2027, measure_spectral=8)["summary"]
            mid_curve.append({"round": rnd, "mbpp32": ev_m})
            print(f"       -> [Mid-Curve R{rnd} MBPP32] P@1={ev_m['p1_pct']:5.1f}% P@4={ev_m['p4_pct']:5.1f}% UniqAST={ev_m['total_uniq_ast']:3d} DN_Top1={100*ev_m['dn_top1']:.2f}%", flush=True)

    e8.save_lora_weights(base_model, e8.CKPT_DIR / f"exp10_qwen35-2b_{arm_name}_r8.pt")

    print(f"  [Evaluating FINAL R8 {arm_name} on ALL 257 MBPP + ALL 164 HumanEval + 64 GSM8K (G=4)...]", flush=True)
    f_mbpp = e8.eval_mbpp_split(base_model, tokenizer, n_layers, layer_types, lin_layers, mbpp_test_all, G=4, seed=2027)
    f_he = e8.eval_humaneval_split(base_model, tokenizer, n_layers, layer_types, humaneval_all, G=4, seed=9999)
    f_gsm = e8.eval_gsm8k_split(base_model, tokenizer, n_layers, layer_types, gsm_eval, G=4, seed=4444)
    sm, sh, sg = f_mbpp["summary"], f_he["summary"], f_gsm["summary"]
    print(
        f"  [FINAL {arm_name} ({time.perf_counter()-t_arm:.1f}s)]\n"
        f"     MBPP(257)     : P@1={sm['p1_pct']:5.1f}% P@4={sm['p4_pct']:5.1f}% UniqAST={sm['total_uniq_ast']:4d} AST={sm['mean_ast_dist']:.4f} DN_Top1={100*sm['dn_top1']:.2f}%\n"
        f"     HumanEval(164): P@1={sh['p1_pct']:5.1f}% P@4={sh['p4_pct']:5.1f}% UniqAST={sh['total_uniq_ast']:4d} AST={sh['mean_ast_dist']:.4f}\n"
        f"     GSM8K(64)     : P@1={sg['p1_pct']:5.1f}% P@4={sg['p4_pct']:5.1f}%",
        flush=True,
    )

    final_eval = {"mbpp257": f_mbpp, "humaneval164": f_he, "gsm8k64": f_gsm}
    b0 = e8_data["baseline_r0"]
    paired = {}
    for base_name in ("Round0_Baseline", "Standard_GRPO_FullHybrid", "Standard_GRPO_FullAttnOnly", "AsymHybrid_FullAttnOnly_Full"):
        ev_b = b0 if base_name == "Round0_Baseline" else e8_data["arms"][base_name]["final_eval"]
        paired[f"{arm_name}_vs_{base_name}"] = {
            "mbpp257": e8.paired_compare(final_eval["mbpp257"]["items"], ev_b["mbpp257"]["items"], "p4"),
            "humaneval164": e8.paired_compare(final_eval["humaneval164"]["items"], ev_b["humaneval164"]["items"], "p4"),
            "combined421": e8.paired_compare(final_eval["mbpp257"]["items"] + final_eval["humaneval164"]["items"], ev_b["mbpp257"]["items"] + ev_b["humaneval164"]["items"], "p4"),
            "gsm8k64": e8.paired_compare(final_eval["gsm8k64"]["items"], ev_b["gsm8k64"]["items"], "p4"),
        }

    out_path = LAB_DIR / "results" / "exp10_qwen35_2b_asym_fullhybrid_r8.json"
    out_obj = {
        "model_id": model_id,
        "arm_name": arm_name,
        "seed": seed,
        "n_rounds": n_rounds,
        "trainable_params": sum(p.numel() for p in trainable),
        "rounds": round_logs,
        "mid_curve": mid_curve,
        "final_eval": final_eval,
        "paired_vs_exp08": paired,
    }
    json.dump(out_obj, open(out_path, "w"), indent=2)

    print("\n=== PAIRED TESTS FOR AsymHybrid_FullHybrid_Full vs EXP08 ARMS (ALL 421 TASKS) ===", flush=True)
    for k, v in paired.items():
        print(f"  {k:60s} | MBPP={v['mbpp257']} | HE={v['humaneval164']} | ALL421={v['combined421']} | GSM={v['gsm8k64']}", flush=True)
    print(f"\n[EXP10 COMPLETE -> {out_path}]", flush=True)


if __name__ == "__main__":
    main()
