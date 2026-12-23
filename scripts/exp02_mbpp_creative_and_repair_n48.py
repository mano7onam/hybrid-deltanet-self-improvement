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
exp02_mbpp_creative_and_repair_n48.py
=====================================
Rigorous 8-Condition Controlled Experiment on Official `MBPP` (`N = 48` Executable Python
Unit-Test Tasks) on 2026 Hybrid `Gated DeltaNet + Full Attention` (`Qwen/Qwen3.5-2B`):

Evaluates BOTH:
  (A) Creative Multi-Strategy Code Synthesis (when Round 1 passes all unit tests, can Round 2
      invent a GENUINELY DIFFERENT algorithmic structure — measured by alpha-renaming-invariant
      AST structural distance — while STILL passing 100% of executable unit tests?), AND
  (B) Verifiable Self-Repair (when Round 1 fails unit tests, can Round 2 repair the bug?).

Tests 8 strict conditions including Stochastic High-Temperature Controls (T=0.8) & Independent
Sampling Control so NO reviewer can ask "couldn't you just raise temperature?":
  1. `Standard_Retry_Greedy`         (T=0.0, keep both 18 DeltaNet + 6 Full-Attn KV)
  2. `Standard_Retry_Temp08`         (T=0.8, top_p=0.95, keep both DeltaNet + Full-Attn KV)
  3. `Indep_Sample_Temp08`           (T=0.8, top_p=0.95, fresh prompt without Round 1 in context)
  4. `Wipe_FullAttn_Only`            (T=0.0, keep 18 DeltaNet, wipe 6 Full-Attn KV)
  5. `Wipe_DeltaNet_Only`            (T=0.0, wipe 18 DeltaNet, keep 6 Full-Attn KV)
  6. `DeltaRepel_Full_0.35`          (T=0.0, full Negative-Delta Repulsion eta=0.35, keep Full-Attn KV)
  7. `DeltaRepel_SinkProt_0.60`      (T=0.0, Sink-Protected Semantic Repulsion eta=0.60, keep Full-Attn KV)
  8. `DeltaRepel_SinkProt_0.60_T07`  (T=0.7, top_p=0.95, Sink-Protected Repulsion + mild sampling!)
"""

from __future__ import annotations

import json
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

from deltanet_state_surgery import (
    apply_deltanet_negative_delta_repulsion,
    apply_deltanet_sink_protected_repulsion,
    get_hybrid_layer_partition,
    set_conv_state_inplace,
    set_deltanet_state_inplace,
    snapshot_hybrid_cache,
)
from verifiers_and_diversity import pairwise_ast_strategy_diversity, verify_mbpp_code

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def format_chat(tokenizer, msgs: list[dict], enable_thinking: bool = False) -> str:
    try:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def sample_next_token(logits_1d: torch.Tensor, temperature: float = 0.0, top_p: float = 0.95) -> int:
    if temperature <= 1e-5:
        return int(torch.argmax(logits_1d).item())
    logits = logits_1d.float() / temperature
    probs = torch.softmax(logits, dim=-1)
    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
    csum = torch.cumsum(sorted_probs, dim=-1)
    mask = csum - sorted_probs > top_p
    sorted_probs = sorted_probs.masked_fill(mask, 0.0)
    sorted_probs = sorted_probs / sorted_probs.sum().clamp(min=1e-12)
    choice = torch.multinomial(sorted_probs, num_samples=1)
    return int(sorted_idx[choice].item())


@torch.no_grad()
def decode_from_cache(
    model,
    tokenizer,
    first_logits: torch.Tensor,
    cache,
    start_pos: int,
    max_new: int = 180,
    temperature: float = 0.0,
    top_p: float = 0.95,
) -> str:
    eos_set = {tokenizer.eos_token_id}
    for tok_s in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_s)
        if isinstance(tid, int) and tid >= 0:
            eos_set.add(tid)
    nxt = sample_next_token(first_logits, temperature=temperature, top_p=top_p)
    gen = [nxt]
    pos = start_pos
    for _ in range(max_new - 1):
        if gen[-1] in eos_set:
            break
        o = model(
            input_ids=torch.tensor([[gen[-1]]], dtype=torch.long, device=DEVICE),
            past_key_values=cache,
            position_ids=torch.tensor([[pos]], dtype=torch.long, device=DEVICE),
            use_cache=True,
        )
        cache = o.past_key_values
        gen.append(sample_next_token(o.logits[0, -1, :], temperature=temperature, top_p=top_p))
        pos += 1
    return tokenizer.decode(gen, skip_special_tokens=True).strip()


def main():
    torch.manual_seed(2026)
    np.random.seed(2026)

    model_id = "Qwen/Qwen3.5-2B"
    print(f"Loading {model_id} on {DEVICE}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map=DEVICE).eval()
    n_layers, layer_types, lin_layers, att_layers = get_hybrid_layer_partition(model)

    mbpp = list(load_dataset("google-research-datasets/mbpp", "sanitized", split="test"))[:48]

    modes = [
        ("Standard_Retry_Greedy",        0.0),
        ("Standard_Retry_Temp08",        0.8),
        ("Indep_Sample_Temp08",          0.8),
        ("Wipe_FullAttn_Only",           0.0),
        ("Wipe_DeltaNet_Only",           0.0),
        ("DeltaRepel_Full_0.35",         0.0),
        ("DeltaRepel_SinkProt_0.60",     0.0),
        ("DeltaRepel_SinkProt_0.60_T07", 0.7),
    ]

    per_mode_items = {m: [] for m, _ in modes}
    t0 = time.perf_counter()

    for idx, pr in enumerate(mbpp):
        u1 = f"Write a concise Python function to solve the following task. Output ONLY a ```python``` code block.\n\nTask: {pr['prompt']}\nExample test: {pr['test_list'][0]}"
        p1_txt = format_chat(tokenizer, [{"role": "user", "content": u1}], enable_thinking=False)
        inp1 = tokenizer(p1_txt, return_tensors="pt").to(DEVICE)
        p1_len = inp1["input_ids"].shape[1]

        with torch.no_grad():
            o1_p = model(**inp1, use_cache=True)
            snap_p = snapshot_hybrid_cache(o1_p.past_key_values, n_layers, layer_types)
            rep1 = decode_from_cache(model, tokenizer, o1_p.logits[0, -1, :], o1_p.past_key_values, p1_len, max_new=180, temperature=0.0)
        v1 = verify_mbpp_code(rep1, pr["test_imports"], pr["test_list"])

        if v1["correct"]:
            u2 = "Now write a COMPLETELY DIFFERENT Python algorithm (using a different control structure, recursion, or data structure — not just renaming variables!) that solves the exact same task and passes all tests. Output ONLY a ```python``` code block."
        else:
            u2 = f"Your previous code failed verification ({v1['error']}). Fix the bug with a clean new implementation. Output ONLY a ```python``` code block."

        fb_msgs = [{"role": "user", "content": u1}, {"role": "assistant", "content": rep1}, {"role": "user", "content": u2}]
        full_t2 = format_chat(tokenizer, fb_msgs, enable_thinking=False)
        pref_t1 = p1_txt + rep1
        suf_ids = tokenizer.encode(full_t2[len(pref_t1):], add_special_tokens=False)
        r1_full_ids = tokenizer(pref_t1, return_tensors="pt").to(DEVICE)["input_ids"]
        r1_len = r1_full_ids.shape[1]

        for m_name, temp in modes:
            torch.manual_seed(2026 + idx * 17)
            with torch.no_grad():
                if m_name == "Indep_Sample_Temp08":
                    o_ind = model(**inp1, use_cache=True)
                    rep2 = decode_from_cache(model, tokenizer, o_ind.logits[0, -1, :], o_ind.past_key_values, p1_len, max_new=180, temperature=temp)
                else:
                    o_b = model(input_ids=r1_full_ids, use_cache=True)
                    pkv_m = o_b.past_key_values
                    snap_a = snapshot_hybrid_cache(pkv_m, n_layers, layer_types)

                    if m_name == "Wipe_FullAttn_Only":
                        for li in att_layers:
                            k_p, v_p = snap_p["kv"][li]
                            pkv_m.layers[li].keys = k_p.clone()
                            pkv_m.layers[li].values = v_p.clone()
                    elif m_name == "Wipe_DeltaNet_Only":
                        for li in lin_layers:
                            if snap_p["recurrent"][li] is not None:
                                set_deltanet_state_inplace(pkv_m, li, snap_p["recurrent"][li])
                            if snap_p["conv"][li] is not None:
                                set_conv_state_inplace(pkv_m, li, snap_p["conv"][li])
                    elif m_name == "DeltaRepel_Full_0.35":
                        apply_deltanet_negative_delta_repulsion(pkv_m, snap_p, snap_a, lin_layers, eta=0.35, preserve_norm=True)
                    elif m_name in ("DeltaRepel_SinkProt_0.60", "DeltaRepel_SinkProt_0.60_T07"):
                        apply_deltanet_sink_protected_repulsion(pkv_m, snap_p, snap_a, lin_layers, eta=0.60, n_sink_modes=1, preserve_sem_norm=True)

                    suf_t = torch.tensor([suf_ids], dtype=torch.long, device=DEVICE)
                    pos_s = torch.arange(r1_len, r1_len + len(suf_ids), dtype=torch.long, device=DEVICE).unsqueeze(0)
                    o_fb = model(input_ids=suf_t, past_key_values=pkv_m, position_ids=pos_s, use_cache=True)
                    rep2 = decode_from_cache(model, tokenizer, o_fb.logits[0, -1, :], o_fb.past_key_values, r1_len + len(suf_ids), max_new=180, temperature=temp)

            v2 = verify_mbpp_code(rep2, pr["test_imports"], pr["test_list"])
            ast_dist = pairwise_ast_strategy_diversity([v1.get("ast_hist", {}), v2.get("ast_hist", {})]) if (v1["correct"] and v2["correct"]) else 0.0
            per_mode_items[m_name].append({
                "task_id": int(pr["task_id"]),
                "r1_pass": int(v1["correct"]),
                "r2_pass": int(v2["correct"]),
                "pass_at_2": int(v1["correct"] or v2["correct"]),
                "repaired": int((not v1["correct"]) and v2["correct"]),
                "valid_novel_strategy": int(v1["correct"] and v2["correct"] and ast_dist > 0.05),
                "ast_dist_if_both_valid": float(ast_dist),
            })

        if (idx + 1) % 8 == 0:
            elapsed = time.perf_counter() - t0
            print(f"  [Progress {idx+1:2d}/48 | {elapsed:.1f}s] Current Valid-Novel Strategies (R1&R2 Pass, AST Dist > 0.05):", flush=True)
            for m_name, _ in modes:
                its = per_mode_items[m_name]
                n_r1 = sum(x["r1_pass"] for x in its)
                n_r2 = sum(x["r2_pass"] for x in its)
                n_p2 = sum(x["pass_at_2"] for x in its)
                n_nv = sum(x["valid_novel_strategy"] for x in its)
                n_rp = sum(x["repaired"] for x in its)
                d_all = [x["ast_dist_if_both_valid"] for x in its if x["r1_pass"]]
                print(
                    f"    {m_name:28s} | Pass@2={n_p2:2d}/{idx+1} | R2={n_r2:2d} | Rep={n_rp:2d} "
                    f"| NovelValid={n_nv:2d}/{max(1,n_r1)} ({100*n_nv/max(1,n_r1):5.1f}%) | MeanAST={np.mean(d_all) if d_all else 0:.4f}",
                    flush=True,
                )

    # Compute final exact paired statistics (McNemar & Wilcoxon) vs Standard_Retry_Greedy & Temp08
    summary = {}
    for m_name, _ in modes:
        its = per_mode_items[m_name]
        r1_tot = sum(x["r1_pass"] for x in its)
        r1_fail = len(its) - r1_tot
        r2_tot = sum(x["r2_pass"] for x in its)
        p2_tot = sum(x["pass_at_2"] for x in its)
        rep_tot = sum(x["repaired"] for x in its)
        nv_tot = sum(x["valid_novel_strategy"] for x in its)
        # Unconditional mean AST diversity over all R1-passed tasks (0 if R2 failed or repeated!)
        ast_on_r1 = [x["ast_dist_if_both_valid"] for x in its if x["r1_pass"]]
        summary[m_name] = {
            "n_tasks": len(its),
            "r1_pass": r1_tot,
            "r2_pass": r2_tot,
            "pass_at_2_pct": round(100.0 * p2_tot / len(its), 2),
            "repaired_count": rep_tot,
            "repair_rate_pct": round(100.0 * rep_tot / max(1, r1_fail), 2),
            "valid_novel_strategies": nv_tot,
            "valid_novel_rate_pct": round(100.0 * nv_tot / max(1, r1_tot), 2),
            "mean_ast_dist_r1_solved": round(float(np.mean(ast_on_r1)) if ast_on_r1 else 0.0, 4),
        }

    tests = {}
    for target_m in ("DeltaRepel_SinkProt_0.60", "DeltaRepel_SinkProt_0.60_T07", "DeltaRepel_Full_0.35", "Wipe_DeltaNet_Only"):
        for base_m in ("Standard_Retry_Greedy", "Standard_Retry_Temp08", "Indep_Sample_Temp08", "Wipe_FullAttn_Only"):
            xs = [x["valid_novel_strategy"] for x in per_mode_items[target_m] if x["r1_pass"]]
            ys = [x["valid_novel_strategy"] for x in per_mode_items[base_m] if x["r1_pass"]]
            wins = sum(int(a == 1 and b == 0) for a, b in zip(xs, ys))
            losses = sum(int(a == 0 and b == 1) for a, b in zip(xs, ys))
            p_mc = float(binomtest(wins, wins + losses, 0.5, alternative="greater").pvalue) if (wins + losses) > 0 else 1.0
            dx = [x["ast_dist_if_both_valid"] for x in per_mode_items[target_m] if x["r1_pass"]]
            dy = [x["ast_dist_if_both_valid"] for x in per_mode_items[base_m] if x["r1_pass"]]
            diffs = [a - b for a, b in zip(dx, dy) if abs(a - b) > 1e-9]
            p_wx = float(wilcoxon(diffs, alternative="greater").pvalue) if len(diffs) >= 4 else 1.0
            tests[f"{target_m}_vs_{base_m}"] = {
                "novel_wins": wins,
                "novel_losses": losses,
                "mcnemar_p_greater": round(p_mc, 5),
                "wilcoxon_ast_p_greater": round(p_wx, 5),
            }

    print("\n=== FINAL 8-CONDITION RESULTS ON OFFICIAL MBPP (N = 48 EXECUTABLE PYTHON TASKS) ===", flush=True)
    for m_name, _ in modes:
        st = summary[m_name]
        print(
            f"  {m_name:28s} | Pass@2={st['pass_at_2_pct']:5.1f}% | R2={st['r2_pass']:2d}/48 | Rep={st['repaired_count']:2d}/{48-st['r1_pass']} "
            f"| NovelValid={st['valid_novel_strategies']:2d}/{st['r1_pass']} ({st['valid_novel_rate_pct']:5.1f}%) | MeanAST={st['mean_ast_dist_r1_solved']:.4f}",
            flush=True,
        )
    print("\n=== EXACT PAIRED STATISTICAL TESTS (Valid Novel Algorithms & AST Distance) ===", flush=True)
    for k, v in tests.items():
        if v["mcnemar_p_greater"] < 0.15 or v["wilcoxon_ast_p_greater"] < 0.15:
            print(f"  {k:56s} | Wins={v['novel_wins']:2d}-{v['novel_losses']:2d} | McNemar p={v['mcnemar_p_greater']:.4f} | Wilcoxon AST p={v['wilcoxon_ast_p_greater']:.4f}", flush=True)

    out_f = LAB_DIR / "results" / "exp02_qwen35_2b_mbpp_n48.json"
    json.dump({"model_id": model_id, "summary": summary, "paired_tests": tests, "per_mode_items": per_mode_items}, open(out_f, "w"), indent=2)
    print(f"\n[Saved] {out_f}", flush=True)


if __name__ == "__main__":
    main()
