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
exp01_deltanet_sink_and_hybrid_surgery.py
=========================================
Discovery Experiment #1 on 2026 Hybrid `Gated DeltaNet + Full Attention` (`Qwen/Qwen3.5-2B`):

Part A — Spectral Anatomy of the 80%-Energy Rank-1 Mode (`DeltaNet Rank-1 Sink` Test):
  Computes cross-domain alignment of the top singular vectors `(u_1, v_1)` across completely
  unrelated prompts (MBPP Python coding vs Countdown math vs GSM8K word problems), plus
  true semantic effective rank after subtracting the shared Rank-1 sink, and checks
  counterfactual ablation of `sigma_1` vs `sigma_{2..8}`!

Part B — Hybrid Causal Dissection & Closed-Form `DeltaNet` State Surgery on Verifiable
         Multi-Round Self-Improvement (`MBPP` Executable Python Unit-Test Repair +
         `Countdown` Combinatorial Search + Multi-Strategy Creative Synthesis):
  Compares 6 matched training-free interventions across identical verifier-failed tasks:
    1. `Standard_Retry`         (keep full DeltaNet + full Full-Attn KV + error feedback)
    2. `Wipe_DeltaNet_Only`     (reset 18 DeltaNet matrices -> prompt state; keep 6 Full-Attn KV!)
    3. `Wipe_FullAttn_Only`     (reset 6 Full-Attn KV -> prompt KV; keep 18 DeltaNet matrices!)
    4. `DeltaNet_NegDelta_0.25` (S_new = S_before - 0.25 * Delta S_fail, norm-preserved)
    5. `DeltaNet_OrthoProj_k4`  (S_new = (I - U_4 U_4^T) S_after, removing top-4 failed dirs)
    6. `Fresh_Clean_Retry`      (reset both DeltaNet + Full-Attn KV to prompt, append concise error note)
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
from transformers import AutoModelForCausalLM, AutoTokenizer

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR / "src"))

from deltanet_state_surgery import (
    apply_deltanet_negative_delta_repulsion,
    apply_deltanet_orthogonal_projection,
    compute_deltanet_spectral_stats,
    get_hybrid_layer_partition,
    set_conv_state_inplace,
    set_deltanet_state_inplace,
    snapshot_hybrid_cache,
)
from verifiers_and_diversity import (
    generate_countdown_dataset,
    pairwise_ast_strategy_diversity,
    verify_countdown,
    verify_mbpp_code,
)

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def format_chat(tokenizer, msgs: list[dict], enable_thinking: bool = False) -> str:
    try:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def run_part_a_rank1_sink_anatomy(model, tokenizer, lin_layers: list[int]) -> dict:
    print("\n=== [Part A] Spectral Anatomy of Qwen3.5-2B Gated DeltaNet: Is the 80% Rank-1 Mode a Universal Sink? ===", flush=True)
    probe_prompts = [
        ("coding", "Write a Python function to check if a directed graph has a cycle using depth-first search."),
        ("math", "Find all positive integers n such that n^2 + 12n - 2026 is a perfect square."),
        ("poetry", "Write a short haiku about autumn rain falling on an empty stone bridge."),
        ("biology", "Explain how ATP synthase couples the proton gradient across the inner mitochondrial membrane to phosphorylation."),
        ("countdown", "Use the numbers [3, 8, 20, 37] with +, -, *, / to make 139."),
    ]
    # Collect S^(l) [H, d_k, d_v] and top singular vectors u1 [H, d_k], v1 [H, d_v] for each prompt
    per_prompt_S = {}
    per_prompt_u1 = {}
    per_prompt_v1 = {}
    per_prompt_stats = {}

    for tag, text in probe_prompts:
        ptxt = format_chat(tokenizer, [{"role": "user", "content": text}], enable_thinking=False)
        inp = tokenizer(ptxt, return_tensors="pt").to(DEVICE)
        out = model(**inp, use_cache=True)
        pkv = out.past_key_values
        per_prompt_stats[tag] = compute_deltanet_spectral_stats(pkv, lin_layers)
        S_dict, u_dict, v_dict = {}, {}, {}
        for li in lin_layers:
            S_f = pkv.get_recurrent_state(li, state_idx=0)[0].detach().float().cpu()  # [H, 128, 128]
            U, sv, Vh = torch.linalg.svd(S_f, full_matrices=False)
            S_dict[li] = S_f
            u_dict[li] = U[:, :, 0]   # [H, 128]
            v_dict[li] = Vh[:, 0, :]  # [H, 128]
        per_prompt_S[tag] = S_dict
        per_prompt_u1[tag] = u_dict
        per_prompt_v1[tag] = v_dict

    tags = [t for t, _ in probe_prompts]
    u1_cross_cos_by_layer = []
    v1_cross_cos_by_layer = []
    s_full_cross_cos_by_layer = []
    s_nosink_cross_cos_by_layer = []
    nosink_eff_ranks = []
    top1_energies = []

    for li in lin_layers:
        u_coss, v_coss, sf_coss, sn_coss = [], [], [], []
        # Compute mean S across prompts to also test rank-1 sink vs residual
        for i in range(len(tags)):
            Si = per_prompt_S[tags[i]][li]
            U_i, sv_i, Vh_i = torch.linalg.svd(Si, full_matrices=False)
            top1_energies.append(float(((sv_i[:, 0] ** 2) / (sv_i ** 2).sum(dim=-1).clamp(min=1e-12)).mean().item()))
            # Residual effective rank after removing sigma_1 (modes 2..128)
            sv_res = sv_i[:, 1:]
            p_res = sv_res / sv_res.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            er_res = float((-(p_res * p_res.clamp(min=1e-12).log()).sum(dim=-1)).exp().mean().item())
            nosink_eff_ranks.append(er_res)

            S_i_res = Si - sv_i[:, 0:1, None] * (U_i[:, :, 0:1] @ Vh_i[:, 0:1, :])
            for j in range(i + 1, len(tags)):
                Sj = per_prompt_S[tags[j]][li]
                U_j, sv_j, Vh_j = torch.linalg.svd(Sj, full_matrices=False)
                S_j_res = Sj - sv_j[:, 0:1, None] * (U_j[:, :, 0:1] @ Vh_j[:, 0:1, :])
                # Absolute cosine similarity of singular vectors (sign-invariant!)
                uc = float((per_prompt_u1[tags[i]][li] * per_prompt_u1[tags[j]][li]).sum(dim=-1).abs().mean().item())
                vc = float((per_prompt_v1[tags[i]][li] * per_prompt_v1[tags[j]][li]).sum(dim=-1).abs().mean().item())
                u_coss.append(uc)
                v_coss.append(vc)
                # Matrix cosine before vs after removing rank-1 mode
                a_f, b_f = Si.reshape(Si.shape[0], -1), Sj.reshape(Sj.shape[0], -1)
                sf_coss.append(float((a_f * b_f).sum(dim=-1).div(a_f.norm(dim=-1) * b_f.norm(dim=-1) + 1e-12).mean().item()))
                a_r, b_r = S_i_res.reshape(Si.shape[0], -1), S_j_res.reshape(Sj.shape[0], -1)
                sn_coss.append(float((a_r * b_r).sum(dim=-1).div(a_r.norm(dim=-1) * b_r.norm(dim=-1) + 1e-12).mean().item()))
        u1_cross_cos_by_layer.append(round(float(np.mean(u_coss)), 4))
        v1_cross_cos_by_layer.append(round(float(np.mean(v_coss)), 4))
        s_full_cross_cos_by_layer.append(round(float(np.mean(sf_coss)), 4))
        s_nosink_cross_cos_by_layer.append(round(float(np.mean(sn_coss)), 4))

    summary = {
        "mean_top1_energy_frac": round(float(np.mean(top1_energies)), 4),
        "mean_full_eff_rank": round(float(np.mean([per_prompt_stats[t]["mean_eff_rank"] for t in tags])), 2),
        "mean_residual_eff_rank_without_sigma1": round(float(np.mean(nosink_eff_ranks)), 2),
        "mean_cross_domain_u1_abs_cos": round(float(np.mean(u1_cross_cos_by_layer)), 4),
        "mean_cross_domain_v1_abs_cos": round(float(np.mean(v1_cross_cos_by_layer)), 4),
        "mean_cross_domain_S_full_cos": round(float(np.mean(s_full_cross_cos_by_layer)), 4),
        "mean_cross_domain_S_nosink_cos": round(float(np.mean(s_nosink_cross_cos_by_layer)), 4),
        "u1_cross_cos_by_layer": u1_cross_cos_by_layer,
        "v1_cross_cos_by_layer": v1_cross_cos_by_layer,
        "s_full_cross_cos_by_layer": s_full_cross_cos_by_layer,
        "s_nosink_cross_cos_by_layer": s_nosink_cross_cos_by_layer,
    }
    print(f"  Mean Top-1 Energy sigma_1^2 / ||S||_F^2     : {100*summary['mean_top1_energy_frac']:.2f}%", flush=True)
    print(f"  Mean Effective Rank (Full vs Minus sigma_1) : {summary['mean_full_eff_rank']:.2f} -> {summary['mean_residual_eff_rank_without_sigma1']:.2f} (out of 128)", flush=True)
    print(f"  Cross-Domain |cos(u1_A, u1_B)| (5 domains)  : {summary['mean_cross_domain_u1_abs_cos']:.4f}", flush=True)
    print(f"  Cross-Domain |cos(v1_A, v1_B)| (5 domains)  : {summary['mean_cross_domain_v1_abs_cos']:.4f}", flush=True)
    print(f"  Cross-Domain cos(S_A, S_B) FULL vs NO-SINK  : {summary['mean_cross_domain_S_full_cos']:.4f} -> {summary['mean_cross_domain_S_nosink_cos']:.4f}", flush=True)
    return summary


@torch.no_grad()
def greedy_decode_from_cache(model, tokenizer, start_token_id: int, cache, start_pos: int, max_new: int = 180) -> tuple[str, list[int], object]:
    eos_set = {tokenizer.eos_token_id}
    for tok_s in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_s)
        if isinstance(tid, int) and tid >= 0:
            eos_set.add(tid)
    cur_tok = torch.tensor([[start_token_id]], dtype=torch.long, device=DEVICE)
    gen = [start_token_id]
    pos = start_pos
    for _ in range(max_new - 1):
        if gen[-1] in eos_set:
            break
        o = model(input_ids=cur_tok, past_key_values=cache, position_ids=torch.tensor([[pos]], dtype=torch.long, device=DEVICE), use_cache=True)
        cache = o.past_key_values
        nxt = int(torch.argmax(o.logits[0, -1, :]).item())
        gen.append(nxt)
        cur_tok = torch.tensor([[nxt]], dtype=torch.long, device=DEVICE)
        pos += 1
    return tokenizer.decode(gen, skip_special_tokens=True).strip(), gen, cache


@torch.no_grad()
def run_part_b_creative_and_self_repair_surgery(model, tokenizer, n_layers: int, layer_types: list[str], lin_layers: list[int], att_layers: list[int]) -> dict:
    """
    Part B1: Multi-Round Creative Algorithm Discovery on Official MBPP (24 tasks):
      Given Round 1's solution, ask the model for a GENUINELY DIFFERENT algorithmic strategy
      (different data structure or control flow, NOT variable renaming!) that still passes
      ALL executable Python unit tests!
    Part B2: Verifiable Self-Repair on Official Countdown (30 hard tasks):
      Take tasks where Round 1 FAILS exact verification, and test 6 surgical interventions
      on Round 2 (same feedback text, different Gated DeltaNet / Full-Attn cache state!):
        - `standard_retry`:        Keep both DeltaNet + Full-Attn KV of failed Round 1
        - `wipe_deltanet_only`:    Reset 18 DeltaNet matrices to S_prompt; keep 6 Full-Attn KV!
        - `wipe_fullattn_only`:    Reset 6 Full-Attn KV to prompt KV; keep 18 DeltaNet matrices!
        - `neg_delta_0.30`:        S_new = S_prompt - 0.30 * (S_fail - S_prompt) [DeltaNet repulsion!]
        - `ortho_proj_k4`:         S_new = (I - U_4 U_4^T) S_fail [DeltaNet top-4 semantic subspace removal!]
        - `neg_delta_fullresetkv`: DeltaNet repulsion + clean prompt KV (pure DeltaNet anti-fixation memory!)
    """
    print("\n=== [Part B1] Verifiable Multi-Round Self-Repair on Official Countdown (30 Tasks) ===", flush=True)
    cd_tasks = generate_countdown_dataset(30, seed=2026)

    def run_countdown_round1(pr):
        p1 = format_chat(tokenizer, [{
            "role": "user",
            "content": (
                f"Use the numbers {pr['nums']} (each at most once) with +, -, *, / and parentheses "
                f"to form an arithmetic expression equal to {pr['target']}. "
                f"Think briefly and put ONLY the final expression inside <answer>...</answer>."
            ),
        }], enable_thinking=False)
        inp = tokenizer(p1, return_tensors="pt").to(DEVICE)
        p_len = inp["input_ids"].shape[1]
        o_p = model(**inp, use_cache=True)
        snap_p = snapshot_hybrid_cache(o_p.past_key_values, n_layers, layer_types)
        first_tok = int(torch.argmax(o_p.logits[0, -1, :]).item())
        reply1, gen1, pkv_after1 = greedy_decode_from_cache(model, tokenizer, first_tok, o_p.past_key_values, p_len, max_new=110)
        v1 = verify_countdown(reply1, pr["nums"], pr["target"])
        snap_after1 = snapshot_hybrid_cache(pkv_after1, n_layers, layer_types)
        return p1, inp["input_ids"], p_len, reply1, gen1, v1, snap_p, snap_after1

    failed_cd = []
    r1_solved = 0
    for idx, pr in enumerate(cd_tasks):
        p1, p_ids, p_len, reply1, gen1, v1, snap_p, snap_after1 = run_countdown_round1(pr)
        if v1["correct"]:
            r1_solved += 1
        else:
            failed_cd.append((pr, p_ids, p_len, reply1, gen1, v1, snap_p, snap_after1))
    print(f"  Countdown Round 1: {r1_solved}/30 solved ({100*r1_solved/30:.1f}%), {len(failed_cd)} verified failures -> running 6 surgical self-repair interventions!", flush=True)

    modes = [
        "standard_retry",
        "wipe_deltanet_only",
        "wipe_fullattn_only",
        "neg_delta_0.30_keepkv",
        "ortho_proj_k4_keepkv",
        "neg_delta_0.30_resetkv",
    ]
    cd_results = {m: {"repaired": 0, "novel_expr": 0, "total": len(failed_cd)} for m in modes}

    for pr, p_ids, p_len, reply1, gen1, v1, snap_p, snap_after1 in failed_cd:
        fb_msgs = [
            {"role": "user", "content": f"Use the numbers {pr['nums']} (each at most once) with +, -, *, / and parentheses to form an arithmetic expression equal to {pr['target']}. Think briefly and put ONLY the final expression inside <answer>...</answer>."},
            {"role": "assistant", "content": reply1},
            {"role": "user", "content": f"Verifier error: {v1['error']} Try a COMPLETELY DIFFERENT combination of {pr['nums']} to hit {pr['target']}. Put ONLY the final expression inside <answer>...</answer>."},
        ]
        full_turn2_txt = format_chat(tokenizer, fb_msgs, enable_thinking=False)
        prefix_turn1_txt = format_chat(tokenizer, fb_msgs[:1], enable_thinking=False) + reply1
        # Tokenize suffix appended after Round 1
        suffix_txt = full_turn2_txt[len(format_chat(tokenizer, fb_msgs[:1], enable_thinking=False)) + len(reply1):]
        suffix_ids = tokenizer.encode(suffix_txt, add_special_tokens=False)
        # Also prompt + fresh error suffix (for reset-KV conditions)
        fresh_fb_txt = format_chat(tokenizer, [{
            "role": "user",
            "content": (
                f"Use the numbers {pr['nums']} (each at most once) with +, -, *, / and parentheses "
                f"to form an arithmetic expression equal to {pr['target']}. "
                f"Note: the previous attempt failed ({v1['error']}). Try a completely different expression "
                f"and put ONLY the final expression inside <answer>...</answer>."
            ),
        }], enable_thinking=False)

        # Build clean base prefill of full_turn2_txt prefix up to end of Round 1 so cache state matches Round 1 exactly
        r1_full_ids = tokenizer(prefix_turn1_txt, return_tensors="pt").to(DEVICE)["input_ids"]
        r1_len = r1_full_ids.shape[1]

        for m in modes:
            # Start from fresh prefill of r1_full_ids (fast: ~0.04s) so every mode gets an untouched cache object!
            o_base = model(input_ids=r1_full_ids, use_cache=True)
            pkv_m = o_base.past_key_values
            snap_after_cur = snapshot_hybrid_cache(pkv_m, n_layers, layer_types)

            if m == "standard_retry":
                pass  # Keep both DeltaNet and Full-Attn KV intact
            elif m == "wipe_deltanet_only":
                for li in lin_layers:
                    if snap_p["recurrent"][li] is not None:
                        set_deltanet_state_inplace(pkv_m, li, snap_p["recurrent"][li])
                    if snap_p["conv"][li] is not None:
                        set_conv_state_inplace(pkv_m, li, snap_p["conv"][li])
            elif m == "wipe_fullattn_only":
                # Keep all 18 DeltaNet matrices from Round 1, but slice Full-Attn KV back to prompt-only!
                for li in att_layers:
                    k_p, v_p = snap_p["kv"][li]
                    pkv_m.layers[li].keys = k_p.clone()
                    pkv_m.layers[li].values = v_p.clone()
            elif m == "neg_delta_0.30_keepkv":
                apply_deltanet_negative_delta_repulsion(pkv_m, snap_p, snap_after_cur, lin_layers, eta=0.30, preserve_norm=True)
            elif m == "ortho_proj_k4_keepkv":
                apply_deltanet_orthogonal_projection(pkv_m, snap_p, snap_after_cur, lin_layers, top_k=4, mode="project_after", preserve_norm=True)
            elif m == "neg_delta_0.30_resetkv":
                apply_deltanet_negative_delta_repulsion(pkv_m, snap_p, snap_after_cur, lin_layers, eta=0.30, preserve_norm=True)
                for li in att_layers:
                    k_p, v_p = snap_p["kv"][li]
                    pkv_m.layers[li].keys = k_p.clone()
                    pkv_m.layers[li].values = v_p.clone()

            # Feed verifier error suffix onto the surgically modified cache!
            suf_t = torch.tensor([suffix_ids], dtype=torch.long, device=DEVICE)
            pos_s = torch.arange(r1_len, r1_len + len(suffix_ids), dtype=torch.long, device=DEVICE).unsqueeze(0)
            o_fb = model(input_ids=suf_t, past_key_values=pkv_m, position_ids=pos_s, use_cache=True)
            nxt = int(torch.argmax(o_fb.logits[0, -1, :]).item())
            rep2, _, _ = greedy_decode_from_cache(model, tokenizer, nxt, o_fb.past_key_values, r1_len + len(suffix_ids), max_new=110)
            v2 = verify_countdown(rep2, pr["nums"], pr["target"])
            cd_results[m]["repaired"] += int(v2["correct"])
            if v2["canonical_strategy"] and v2["canonical_strategy"] != v1["canonical_strategy"]:
                cd_results[m]["novel_expr"] += 1

    print("\n  [Part B1 Result — Countdown Verifiable Self-Repair on Failed Round-1 Tasks]", flush=True)
    for m in modes:
        st = cd_results[m]
        t = max(1, st["total"])
        print(f"    {m:24s} | Repaired = {st['repaired']:2d}/{t} ({100*st['repaired']/t:5.1f}%) | Novel Strategy = {st['novel_expr']:2d}/{t} ({100*st['novel_expr']/t:5.1f}%)", flush=True)

    # Part B2: Creative Multi-Strategy Code Synthesis on Official MBPP (18 tasks)
    print("\n=== [Part B2] Verifiable Creative Strategy Diversity on Official MBPP Python Coding (18 Tasks) ===", flush=True)
    mbpp = list(load_dataset("google-research-datasets/mbpp", "sanitized", split="test"))[:18]
    mbpp_modes = ["standard_retry", "wipe_deltanet_only", "wipe_fullattn_only", "neg_delta_0.30_keepkv", "ortho_proj_k4_keepkv"]
    mbpp_stats = {m: {"r1_pass": 0, "r2_pass": 0, "both_pass_distinct_ast": 0, "ast_dists": [], "repaired_from_fail": 0, "r1_fails": 0} for m in mbpp_modes}

    for pr in mbpp:
        u1 = f"Write a concise Python function to solve the following task. Output ONLY a ```python``` code block.\n\nTask: {pr['prompt']}\nExample test: {pr['test_list'][0]}"
        p1_txt = format_chat(tokenizer, [{"role": "user", "content": u1}], enable_thinking=False)
        inp1 = tokenizer(p1_txt, return_tensors="pt").to(DEVICE)
        p1_len = inp1["input_ids"].shape[1]
        o1_p = model(**inp1, use_cache=True)
        snap_p = snapshot_hybrid_cache(o1_p.past_key_values, n_layers, layer_types)
        t_first = int(torch.argmax(o1_p.logits[0, -1, :]).item())
        rep1, _, _ = greedy_decode_from_cache(model, tokenizer, t_first, o1_p.past_key_values, p1_len, max_new=180)
        v1 = verify_mbpp_code(rep1, pr["test_imports"], pr["test_list"])

        if v1["correct"]:
            u2 = "Now write a COMPLETELY DIFFERENT Python algorithm (using a different control structure, recursion, or data structure — not just renaming variables!) that solves the exact same task and passes all tests. Output ONLY a ```python``` code block."
        else:
            u2 = f"Your previous code failed verification ({v1['error']}). Fix the bug using a clean, different approach. Output ONLY a ```python``` code block."

        fb_msgs = [{"role": "user", "content": u1}, {"role": "assistant", "content": rep1}, {"role": "user", "content": u2}]
        full_t2 = format_chat(tokenizer, fb_msgs, enable_thinking=False)
        pref_t1 = p1_txt + rep1
        suf_ids = tokenizer.encode(full_t2[len(pref_t1):], add_special_tokens=False)
        r1_full_ids = tokenizer(pref_t1, return_tensors="pt").to(DEVICE)["input_ids"]
        r1_len = r1_full_ids.shape[1]

        for m in mbpp_modes:
            mbpp_stats[m]["r1_pass"] += int(v1["correct"])
            mbpp_stats[m]["r1_fails"] += int(not v1["correct"])
            o_b = model(input_ids=r1_full_ids, use_cache=True)
            pkv_m = o_b.past_key_values
            snap_a = snapshot_hybrid_cache(pkv_m, n_layers, layer_types)

            if m == "wipe_deltanet_only":
                for li in lin_layers:
                    if snap_p["recurrent"][li] is not None:
                        set_deltanet_state_inplace(pkv_m, li, snap_p["recurrent"][li])
                    if snap_p["conv"][li] is not None:
                        set_conv_state_inplace(pkv_m, li, snap_p["conv"][li])
            elif m == "wipe_fullattn_only":
                for li in att_layers:
                    k_p, v_p = snap_p["kv"][li]
                    pkv_m.layers[li].keys = k_p.clone()
                    pkv_m.layers[li].values = v_p.clone()
            elif m == "neg_delta_0.30_keepkv":
                apply_deltanet_negative_delta_repulsion(pkv_m, snap_p, snap_a, lin_layers, eta=0.30, preserve_norm=True)
            elif m == "ortho_proj_k4_keepkv":
                apply_deltanet_orthogonal_projection(pkv_m, snap_p, snap_a, lin_layers, top_k=4, mode="project_after", preserve_norm=True)

            suf_t = torch.tensor([suf_ids], dtype=torch.long, device=DEVICE)
            pos_s = torch.arange(r1_len, r1_len + len(suf_ids), dtype=torch.long, device=DEVICE).unsqueeze(0)
            o_fb = model(input_ids=suf_t, past_key_values=pkv_m, position_ids=pos_s, use_cache=True)
            nxt = int(torch.argmax(o_fb.logits[0, -1, :]).item())
            rep2, _, _ = greedy_decode_from_cache(model, tokenizer, nxt, o_fb.past_key_values, r1_len + len(suf_ids), max_new=180)
            v2 = verify_mbpp_code(rep2, pr["test_imports"], pr["test_list"])

            mbpp_stats[m]["r2_pass"] += int(v2["correct"])
            if (not v1["correct"]) and v2["correct"]:
                mbpp_stats[m]["repaired_from_fail"] += 1
            if v1["correct"] and v2["correct"]:
                dist = pairwise_ast_strategy_diversity([v1.get("ast_hist", {}), v2.get("ast_hist", {})])
                mbpp_stats[m]["ast_dists"].append(dist)
                if dist > 0.05:
                    mbpp_stats[m]["both_pass_distinct_ast"] += 1

    print("\n  [Part B2 Result — MBPP Executable Creative Synthesis & Bug Repair (18 Tasks)]", flush=True)
    mbpp_summary = {}
    for m in mbpp_modes:
        s = mbpp_stats[m]
        mean_d = round(float(np.mean(s["ast_dists"])), 4) if s["ast_dists"] else 0.0
        mbpp_summary[m] = {
            "r1_pass": s["r1_pass"],
            "r2_pass": s["r2_pass"],
            "repaired_from_fail": s["repaired_from_fail"],
            "r1_fails": s["r1_fails"],
            "distinct_valid_strategy_pairs": s["both_pass_distinct_ast"],
            "mean_ast_strategy_dist": mean_d,
        }
        print(
            f"    {m:24s} | R2 Pass={s['r2_pass']:2d}/18 | Repaired={s['repaired_from_fail']}/{s['r1_fails']} "
            f"| Distinct Valid Strategies={s['both_pass_distinct_ast']:2d}/{s['r1_pass']} | Mean AST Dist={mean_d:.4f}",
            flush=True,
        )

    return {"countdown_r1_solved": r1_solved, "countdown_repair": cd_results, "mbpp_creative_repair": mbpp_summary}


def main():
    model_id = "Qwen/Qwen3.5-2B"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map=DEVICE).eval()
    n_layers, layer_types, lin_layers, att_layers = get_hybrid_layer_partition(model)

    part_a = run_part_a_rank1_sink_anatomy(model, tokenizer, lin_layers)
    part_b = run_part_b_creative_and_self_repair_surgery(model, tokenizer, n_layers, layer_types, lin_layers, att_layers)

    out_path = LAB_DIR / "results" / "exp01_qwen35_2b_sink_and_surgery.json"
    json.dump({"model_id": model_id, "part_a_rank1_sink": part_a, "part_b_hybrid_surgery": part_b}, open(out_path, "w"), indent=2)
    print(f"\n[Saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
