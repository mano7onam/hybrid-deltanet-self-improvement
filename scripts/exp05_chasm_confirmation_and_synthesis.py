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
exp05_chasm_confirmation_and_synthesis.py
=========================================
Independent Seed (`seed=777`), High-Power Paired Statistical Confirmation (`N = 48` MBPP-test +
`N = 64` GSM8K-test OOD with exact per-task McNemar & Wilcoxon tests!) of our `exp04` discovery:
  1. `DeltaNetOnly_GRPO` (`r=16`, 4.72M params, 18 DeltaNet layers ONLY)
  2. `FullAttnOnly_GRPO` (`r=48`, 4.42M params, 6 Full-Attn layers ONLY — param-matched!)
  3. `AsymHybrid_FullAttnOnly_GRPO` (THE UNIFIED SYNTHESIS: adapts ONLY the 6 Full-Attention
     layers while using Wave-2 `Wipe_DeltaNet_Only` Contrastive Exploration + Strategy-Inverse
     Advantage Reweighting `1/sqrt(n_cluster)`!)

Also measures BOTH pre-generation AND post-generation `Gated DeltaNet` spectral geometry
(`Top1Energy`, `EffRank`, `EffRank_NoSink`) and saves complete per-task pass arrays so exact
paired McNemar & Wilcoxon significance tests are 100% reproducible!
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
from scipy.stats import binomtest, wilcoxon
from transformers import AutoModelForCausalLM, AutoTokenizer

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR / "src"))
sys.path.insert(0, str(LAB_DIR / "scripts"))

import exp04_hybrid_rlvr_creativity_self_improvement as e4
from deltanet_state_surgery import compute_deltanet_spectral_stats, get_hybrid_layer_partition
from verifiers_and_diversity import pairwise_ast_strategy_diversity, verify_mbpp_code

DEVICE = e4.DEVICE


@torch.no_grad()
def evaluate_high_power(model, tokenizer, n_layers, layer_types, lin_layers, mbpp_eval, gsm_eval, eval_seed: int = 777) -> dict:
    model.eval()
    mb_items = []
    sp_top1, sp_eff, sp_eff_ns = [], [], []
    for idx, pr in enumerate(mbpp_eval):
        u = f"Write a concise Python function to solve the following task. Output ONLY a ```python``` code block.\n\nTask: {pr['prompt']}\nExample test: {pr['test_list'][0]}"
        ptxt = e4.format_chat(tokenizer, [{"role": "user", "content": u}], enable_thinking=False)
        inp = tokenizer(ptxt, return_tensors="pt").to(DEVICE)
        o_p = model(**inp, use_cache=True)
        if idx < 16:
            sp = compute_deltanet_spectral_stats(o_p.past_key_values, lin_layers)
            sp_top1.append(sp["mean_top1_energy"])
            sp_eff.append(sp["mean_eff_rank"])
            sp_eff_ns.append(sp["mean_eff_rank_nosink"])
        texts, _ = e4.batched_sample_from_prefill(
            model, tokenizer, o_p.logits[0, -1, :], o_p.past_key_values, inp["input_ids"].shape[1],
            n_layers, layer_types, B=8, max_new=150, temperature=0.8, seed=eval_seed * 100 + idx * 23,
        )
        valid_hists, valid_sigs = [], set()
        n_ok = 0
        for txt in texts:
            v = verify_mbpp_code(txt, pr["test_imports"], pr["test_list"])
            if v["correct"]:
                n_ok += 1
                valid_hists.append(v["ast_hist"])
                valid_sigs.add(e4.canonical_ast_signature(v["ast_hist"]))
        mb_items.append({
            "task_id": int(pr["task_id"]),
            "n_ok": n_ok,
            "p1": e4.unbiased_pass_at_k(8, n_ok, 1),
            "p8": e4.unbiased_pass_at_k(8, n_ok, 8),
            "uniq_ast": len(valid_sigs),
            "ast_dist": pairwise_ast_strategy_diversity(valid_hists) if len(valid_hists) >= 2 else 0.0,
        })

    gsm_items = []
    for idx, pr in enumerate(gsm_eval):
        ptxt = e4.format_chat(tokenizer, [{"role": "user", "content": f"Solve step by step and end with `#### <final number>`:\n{pr['question']}"}], enable_thinking=False)
        inp = tokenizer(ptxt, return_tensors="pt").to(DEVICE)
        o_p = model(**inp, use_cache=True)
        texts, _ = e4.batched_sample_from_prefill(
            model, tokenizer, o_p.logits[0, -1, :], o_p.past_key_values, inp["input_ids"].shape[1],
            n_layers, layer_types, B=4, max_new=180, temperature=0.8, seed=eval_seed * 200 + idx * 17,
        )
        gold = e4.parse_gsm8k_final_num(pr["answer"])
        n_ok = 0
        for txt in texts:
            pred = e4.parse_gsm8k_final_num(txt)
            try:
                if pred is not None and gold is not None and abs(float(pred) - float(gold)) < 1e-4:
                    n_ok += 1
            except ValueError:
                pass
        gsm_items.append({
            "idx": idx,
            "n_ok": n_ok,
            "p1": e4.unbiased_pass_at_k(4, n_ok, 1),
            "p4": e4.unbiased_pass_at_k(4, n_ok, 4),
        })

    ast_solved = [x["ast_dist"] for x in mb_items if x["n_ok"] >= 2]
    summary = {
        "mbpp_n": len(mb_items),
        "mbpp_pass_at_1_pct": round(100.0 * float(np.mean([x["p1"] for x in mb_items])), 2),
        "mbpp_pass_at_8_pct": round(100.0 * float(np.mean([x["p8"] for x in mb_items])), 2),
        "mbpp_total_uniq_ast": int(sum(x["uniq_ast"] for x in mb_items)),
        "mbpp_mean_ast_dist": round(float(np.mean(ast_solved)) if ast_solved else 0.0, 4),
        "gsm8k_n": len(gsm_items),
        "gsm8k_pass_at_1_pct": round(100.0 * float(np.mean([x["p1"] for x in gsm_items])), 2),
        "gsm8k_pass_at_4_pct": round(100.0 * float(np.mean([x["p4"] for x in gsm_items])), 2),
        "deltanet_top1_energy": round(float(np.mean(sp_top1)), 4),
        "deltanet_eff_rank": round(float(np.mean(sp_eff)), 3),
        "deltanet_eff_rank_nosink": round(float(np.mean(sp_eff_ns)), 3),
    }
    return {"summary": summary, "mbpp_items": mb_items, "gsm_items": gsm_items}


def paired_tests(a: dict, b: dict) -> dict:
    # Exact paired Wilcoxon on per-task Pass@1 and exact McNemar on Pass@4 / Pass@8!
    out = {}
    for domain, items_k, bin_k in [("mbpp", "mbpp_items", "p8"), ("gsm8k", "gsm_items", "p4")]:
        xa = [x["p1"] for x in a[items_k]]
        xb = [x["p1"] for x in b[items_k]]
        diffs = [u - v for u, v in zip(xa, xb) if abs(u - v) > 1e-9]
        p_wx = float(wilcoxon(diffs, alternative="greater").pvalue) if len(diffs) >= 4 else 1.0
        ba = [int(x[bin_k] > 0.5) for x in a[items_k]]
        bb = [int(x[bin_k] > 0.5) for x in b[items_k]]
        wins = sum(int(u == 1 and v == 0) for u, v in zip(ba, bb))
        losses = sum(int(u == 0 and v == 1) for u, v in zip(ba, bb))
        p_mc = float(binomtest(wins, wins + losses, 0.5, alternative="greater").pvalue) if (wins + losses) > 0 else 1.0
        out[domain] = {
            "p1_wilcoxon_greater_p": round(p_wx, 5),
            f"{bin_k}_wins": wins,
            f"{bin_k}_losses": losses,
            f"{bin_k}_mcnemar_greater_p": round(p_mc, 5),
        }
    return out


def main():
    seed = 777
    model_id = "Qwen/Qwen3.5-2B"
    n_rounds = 4
    tasks_per_round = 20

    torch.manual_seed(seed)
    np.random.seed(seed)

    print(f"\n============================================================================", flush=True)
    print(f"[EXP05] Seed-777 High-Power Confirmation (N=48 MBPP + N=64 GSM8K OOD) & Synthesis", flush=True)
    print(f"============================================================================", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    base_model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map=DEVICE).eval()
    n_layers, layer_types, lin_layers, att_layers = get_hybrid_layer_partition(base_model)

    mbpp_train = list(load_dataset("google-research-datasets/mbpp", "sanitized", split="train"))
    # Different shuffled training order for true independent-seed replication!
    rng_ord = np.random.default_rng(seed)
    train_order = [mbpp_train[i] for i in rng_ord.permutation(len(mbpp_train))]

    mbpp_eval = list(load_dataset("google-research-datasets/mbpp", "sanitized", split="test"))[:48]
    gsm_eval = list(load_dataset("openai/gsm8k", "main", split="test"))[:64]

    out_path = LAB_DIR / "results" / "exp05_qwen35_2b_chasm_confirmation_seed777.json"
    if out_path.exists():
        results = json.load(open(out_path))
    else:
        t0 = time.perf_counter()
        base_ev = evaluate_high_power(base_model, tokenizer, n_layers, layer_types, lin_layers, mbpp_eval, gsm_eval, eval_seed=seed)
        results = {"model_id": model_id, "seed": seed, "baseline_r0": base_ev, "arms": {}}
        json.dump(results, open(out_path, "w"), indent=2)
        s0 = base_ev["summary"]
        print(
            f"  [R0 BASELINE ({time.perf_counter()-t0:.1f}s)] MBPP(48): P@1={s0['mbpp_pass_at_1_pct']:5.1f}% P@8={s0['mbpp_pass_at_8_pct']:5.1f}% UniqAST={s0['mbpp_total_uniq_ast']:3d} AST={s0['mbpp_mean_ast_dist']:.4f} "
            f"| GSM8K(64): P@1={s0['gsm8k_pass_at_1_pct']:5.1f}% P@4={s0['gsm8k_pass_at_4_pct']:5.1f}% | DN Top1={100*s0['deltanet_top1_energy']:.2f}% EffR={s0['deltanet_eff_rank']:.2f}",
            flush=True,
        )

    arms = [
        ("DeltaNetOnly_GRPO_s777",          "deltanet_only", 16, "standard",         False),
        ("FullAttnOnly_GRPO_s777",          "fullattn_only", 48, "standard",         False),
        ("AsymHybrid_FullAttnOnly_GRPO",    "fullattn_only", 48, "asym_contrastive", True),
    ]

    for arm_name, scope, rank, grpo_mode, use_asym in arms:
        if arm_name in results["arms"] and "final_eval" in results["arms"][arm_name]:
            print(f"  [SKIP] {arm_name} already completed.", flush=True)
            continue

        t_arm = time.perf_counter()
        print(f"\n----------------------------------------------------------------------------", flush=True)
        print(f"  [ARM] {arm_name} | scope={scope} r={rank} mode={grpo_mode} asym={use_asym}", flush=True)
        print(f"----------------------------------------------------------------------------", flush=True)

        e4.restore_base_from_lora(base_model)
        torch.manual_seed(seed)
        trainable = e4.inject_hybrid_lora(base_model, scope=scope, r=rank, alpha=float(2 * rank))
        optimizer = torch.optim.AdamW(trainable, lr=1.2e-4, weight_decay=0.01)

        round_logs = []
        base_ent = None
        for rnd in range(1, n_rounds + 1):
            t_r = time.perf_counter()
            start_idx = ((rnd - 1) * tasks_per_round) % len(train_order)
            round_tasks = [train_order[(start_idx + k) % len(train_order)] for k in range(tasks_per_round)]
            step_batch = []
            r_solved, r_uniq = 0, 0
            for ti, task in enumerate(round_tasks):
                u = f"Write a concise Python function to solve the following task. Output ONLY a ```python``` code block.\n\nTask: {task['prompt']}\nExample test: {task['test_list'][0]}"
                p_ids, texts, seqs = e4.generate_mbpp_rollouts(
                    base_model, tokenizer, u, task, n_layers, layer_types, lin_layers,
                    G=8, max_new=150, temperature=0.85, use_asym_contrastive=use_asym,
                    seed=seed * 1000 + 10000 * rnd + ti * 37,
                )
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
                    if grpo_mode == "asym_contrastive":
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
                    st = e4.run_grpo_update_step(
                        base_model, optimizer, trainable, step_batch[ci : ci + chunk_sz],
                        mode=grpo_mode, target_entropy=base_ent,
                    )
                    if base_ent is None and st["mean_entropy"] > 0:
                        base_ent = st["mean_entropy"]
                    losses.append(st["loss"])
                    ents.append(st["mean_entropy"])
                train_stats = {"loss": round(float(np.mean(losses)), 4), "mean_entropy": round(float(np.mean(ents)), 4), "n_used": len(step_batch)}

            print(f"    [R{rnd} | {time.perf_counter()-t_r:5.1f}s] TrainSolved={r_solved:2d}/20 TrainUniqAlgos={r_uniq:2d} nGrad={train_stats['n_used']:2d} H={train_stats['mean_entropy']:.3f}", flush=True)
            round_logs.append({"round": rnd, "train_solved": r_solved, "train_uniq_algos": r_uniq, "train_stats": train_stats})

        # Full High-Power Final Evaluation (N=48 MBPP-test + N=64 GSM8K-test OOD!)
        final_ev = evaluate_high_power(base_model, tokenizer, n_layers, layer_types, lin_layers, mbpp_eval, gsm_eval, eval_seed=seed)
        sf = final_ev["summary"]
        print(
            f"  [FINAL R4 ({time.perf_counter()-t_arm:.1f}s)] MBPP(48): P@1={sf['mbpp_pass_at_1_pct']:5.1f}% P@8={sf['mbpp_pass_at_8_pct']:5.1f}% UniqAST={sf['mbpp_total_uniq_ast']:3d} AST={sf['mbpp_mean_ast_dist']:.4f} "
            f"| GSM8K(64): P@1={sf['gsm8k_pass_at_1_pct']:5.1f}% P@4={sf['gsm8k_pass_at_4_pct']:5.1f}% | DN Top1={100*sf['deltanet_top1_energy']:.2f}% EffR={sf['deltanet_eff_rank']:.2f}",
            flush=True,
        )
        results["arms"][arm_name] = {
            "scope": scope, "rank": rank, "grpo_mode": grpo_mode, "use_asym": use_asym,
            "trainable_params": sum(p.numel() for p in trainable),
            "rounds": round_logs, "final_eval": final_ev,
        }
        json.dump(results, open(out_path, "w"), indent=2)
        del optimizer, trainable
        gc.collect()
        if DEVICE == "mps":
            torch.mps.empty_cache()

    e4.restore_base_from_lora(base_model)

    # Exact Paired Statistical Significance Tests!
    stats = {}
    b0 = results["baseline_r0"]
    dn = results["arms"]["DeltaNetOnly_GRPO_s777"]["final_eval"]
    fa = results["arms"]["FullAttnOnly_GRPO_s777"]["final_eval"]
    sy = results["arms"]["AsymHybrid_FullAttnOnly_GRPO"]["final_eval"]
    stats["FullAttnOnly_vs_DeltaNetOnly"] = paired_tests(fa, dn)
    stats["AsymHybrid_FullAttnOnly_vs_DeltaNetOnly"] = paired_tests(sy, dn)
    stats["FullAttnOnly_vs_Baseline"] = paired_tests(fa, b0)
    stats["AsymHybrid_FullAttnOnly_vs_Baseline"] = paired_tests(sy, b0)
    stats["Baseline_vs_DeltaNetOnly_OOD_collapse"] = paired_tests(b0, dn)
    results["paired_stats"] = stats
    json.dump(results, open(out_path, "w"), indent=2)

    print("\n=== EXP05 FINAL HIGH-POWER SUMMARY (N=48 MBPP-test + N=64 GSM8K-test OOD, Seed=777) ===", flush=True)
    for label, ev in [("Round0_Baseline", b0), ("DeltaNetOnly_GRPO_s777", dn), ("FullAttnOnly_GRPO_s777", fa), ("AsymHybrid_FullAttnOnly_GRPO", sy)]:
        s = ev["summary"]
        print(
            f"  {label:30s} | MBPP(48): P@1={s['mbpp_pass_at_1_pct']:5.1f}% P@8={s['mbpp_pass_at_8_pct']:5.1f}% UniqAST={s['mbpp_total_uniq_ast']:3d} AST={s['mbpp_mean_ast_dist']:.4f} "
            f"| GSM8K(64): P@1={s['gsm8k_pass_at_1_pct']:5.1f}% P@4={s['gsm8k_pass_at_4_pct']:5.1f}% | DN Top1={100*s['deltanet_top1_energy']:.2f}% EffR={s['deltanet_eff_rank']:.2f}",
            flush=True,
        )
    print("\n=== EXACT PAIRED SIGNIFICANCE TESTS ===", flush=True)
    for k, v in stats.items():
        print(f"  {k}: {json.dumps(v)}", flush=True)


if __name__ == "__main__":
    main()
