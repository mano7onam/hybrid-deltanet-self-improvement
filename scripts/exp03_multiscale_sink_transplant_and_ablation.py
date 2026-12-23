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
exp03_multiscale_sink_transplant_and_ablation.py
================================================
Multi-Scale Mechanistic Proof of the `Gated DeltaNet Rank-1 Sink` & `Hybrid Functional Bifurcation`
Across THREE 2026 Hybrid `Qwen3.5` Scales (`Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3.5-2B`, `Qwen/Qwen3.5-4B`):

  Part A — Universal Cross-Domain Spectral Anatomy (8 completely unrelated domains):
    Measures per-layer `Top1Energy`, `Top2Energy`, `EffRank(S)` vs `EffRank(S - S_sink)`,
    and cross-domain singular vector alignment `|cos(u_k(A), u_k(B))|` and `|cos(v_k(A), v_k(B))|`
    for modes `k = 1, 2, 3, 4` — revealing a razor-sharp phase boundary between Mode 1 (the
    domain-invariant ~85%-energy Structural Sink) and Modes 2..128 (the task-specific Semantic Subspace).

  Part B — Causal Double Dissociation via Cross-Domain Rank-1 Sink Transplant & Spectral Ablation:
    On official `MBPP` (`N = 20` executable Python tasks per scale) AND next-token teacher-forced NLL
    on official `GSM8K` gold continuations (`N = 24` per scale), compares 6 exact interventions on all
    `Gated DeltaNet` states `S_t^(l)` right after prompt prefill:
      1. `Intact`                        (baseline untouched `S`)
      2. `Zero_Rank1_Sink`               (`S - sigma_1 u_1 v_1^T`: deletes ~85% energy, 1 mode)
      3. `Zero_Modes_2_to_8`             (`S - sum_{i=2..8} sigma_i u_i v_i^T`: deletes ~10% energy, 7 semantic modes)
      4. `Zero_Tail_9_to_128`            (`S - sum_{i>=9} sigma_i u_i v_i^T`: deletes ~5% energy, 120 tail modes)
      5. `Transplant_Haiku_Rank1_Sink`   (REPLACES coding/math prompt's `S_sink` with an unrelated Autumn Haiku's `S_sink`!)
      6. `Transplant_Haiku_Semantic`     (KEEPS coding/math prompt's `S_sink`, REPLACES its semantic complement `S_sem` with Haiku's `S_sem`!)
    Proves causally whether the 85%-energy Rank-1 mode is a domain-invariant structural sink (deletable ->
    catastrophic collapse; transplantable from poetry -> intact coding/math!) while the <15%-energy
    complement carries task semantics!

  Part C — Multi-Scale Replication of `Hybrid Functional Bifurcation` & `DeltaRepel` on `MBPP` (`N = 24` per scale):
    Tests `Standard_Retry_Greedy`, `Standard_Retry_Temp08`, `Wipe_FullAttn_Only`, `Wipe_DeltaNet_Only`,
    `DeltaReinforce_Pos_0.60`, and `DeltaRepel_SinkProt_0.60` across `0.8B`, `2B`, and `4B`!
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
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR / "src"))

from deltanet_state_surgery import (
    compute_deltanet_sink_protected_state_tensor,
    get_hybrid_layer_partition,
    snapshot_hybrid_cache,
)
from verifiers_and_diversity import pairwise_ast_strategy_diversity, verify_mbpp_code

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def format_chat(tokenizer, msgs: list[dict], enable_thinking: bool = False) -> str:
    try:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def get_eos_set(tokenizer) -> set[int]:
    eos_set = {tokenizer.eos_token_id}
    for tok_s in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_s)
        if isinstance(tid, int) and tid >= 0:
            eos_set.add(tid)
    return eos_set


def sample_next_token(logits_1d: torch.Tensor, temperature: float = 0.0, top_p: float = 0.95, gen: torch.Generator | None = None) -> int:
    if temperature <= 1e-5:
        return int(torch.argmax(logits_1d).item())
    logits = logits_1d.float() / temperature
    probs = torch.softmax(logits, dim=-1)
    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
    csum = torch.cumsum(sorted_probs, dim=-1)
    mask = csum - sorted_probs > top_p
    sorted_probs = sorted_probs.masked_fill(mask, 0.0)
    sorted_probs = sorted_probs / sorted_probs.sum().clamp(min=1e-12)
    choice = torch.multinomial(sorted_probs.cpu(), num_samples=1, generator=gen)
    return int(sorted_idx.cpu()[choice].item())


def expand_hybrid_cache_for_batch(cache_b1, batch_size: int, n_layers: int, layer_types: list[str]):
    batched = copy.deepcopy(cache_b1)
    for li in range(n_layers):
        ly = batched.layers[li]
        if layer_types[li] == "linear_attention":
            rs = batched.get_recurrent_state(li, state_idx=0)
            cs = batched.get_conv_state(li)
            if rs is not None:
                ly.recurrent_states[0] = rs.repeat(batch_size, 1, 1, 1).contiguous()
            if cs is not None:
                ly.conv_states[0] = cs.repeat(batch_size, 1, 1).contiguous()
        else:
            if getattr(ly, "keys", None) is not None:
                ly.keys = ly.keys.repeat(batch_size, 1, 1, 1).contiguous()
            if getattr(ly, "values", None) is not None:
                ly.values = ly.values.repeat(batch_size, 1, 1, 1).contiguous()
    return batched


@torch.no_grad()
def decode_single(model, tokenizer, first_logits, cache, start_pos: int, max_new: int = 160, temperature: float = 0.0, seed: int = 2026) -> str:
    eos_set = get_eos_set(tokenizer)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    gen = [sample_next_token(first_logits, temperature=temperature, gen=rng)]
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
        gen.append(sample_next_token(o.logits[0, -1, :], temperature=temperature, gen=rng))
        pos += 1
    return tokenizer.decode(gen, skip_special_tokens=True).strip()


@torch.no_grad()
def decode_batch(model, tokenizer, first_logits, cache, start_pos: int, temps: list[float], max_new: int = 160, base_seed: int = 2026) -> list[str]:
    B = len(temps)
    eos_set = get_eos_set(tokenizer)
    eos_id = tokenizer.eos_token_id
    rngs = [torch.Generator(device="cpu").manual_seed(base_seed + i * 31) for i in range(B)]
    seqs = [[] for _ in range(B)]
    finished = [False] * B
    cur = []
    for i in range(B):
        t = sample_next_token(first_logits[i], temperature=temps[i], gen=rngs[i])
        seqs[i].append(t)
        if t in eos_set:
            finished[i] = True
        cur.append(t)
    pos = start_pos
    for _ in range(max_new - 1):
        if all(finished):
            break
        inp_t = torch.tensor([[t] for t in cur], dtype=torch.long, device=DEVICE)
        pos_t = torch.full((B, 1), pos, dtype=torch.long, device=DEVICE)
        o = model(input_ids=inp_t, past_key_values=cache, position_ids=pos_t, use_cache=True)
        cache = o.past_key_values
        nxt = []
        for i in range(B):
            if finished[i]:
                nxt.append(eos_id)
            else:
                t = sample_next_token(o.logits[i, -1, :], temperature=temps[i], gen=rngs[i])
                seqs[i].append(t)
                if t in eos_set:
                    finished[i] = True
                nxt.append(t)
        cur = nxt
        pos += 1
    return [tokenizer.decode(s, skip_special_tokens=True).strip() for s in seqs]


def svd_decompose(S: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # S: [1, H, D, D] -> float32 CPU SVD
    return torch.linalg.svd(S.float().cpu(), full_matrices=False)


def reconstruct_modes(U: torch.Tensor, sv: torch.Tensor, Vh: torch.Tensor, start: int, end: int) -> torch.Tensor:
    return torch.matmul(U[..., start:end] * sv[..., start:end].unsqueeze(-2), Vh[..., start:end, :])


@torch.no_grad()
def run_part_a_spectral_anatomy(model, tokenizer, lin_layers: list[int]) -> tuple[dict, dict]:
    domains = {
        "python_dfs": "Write a Python function using iterative depth-first search to detect cycles in a directed graph with adjacency lists.",
        "diophantine": "Prove whether the Diophantine equation x^2 - 3y^2 = 2 admits any integer solutions using modular arithmetic.",
        "autumn_haiku": "Compose three delicate traditional Japanese haiku poems about cold autumn rain falling on cedar roofs at dusk.",
        "biochemistry": "Explain the rotary catalytic mechanism of mitochondrial F1Fo ATP synthase driven by the proton motive force.",
        "countdown": "Using numbers [25, 100, 7, 3, 6, 9] with +, -, *, /, construct an arithmetic expression equal to 742.",
        "roman_history": "Summarize the economic and fiscal causes of the Third Century Crisis in the Roman Empire following Severus Alexander.",
        "quantum_chem": "Describe how Hartree-Fock self-consistent field theory approximates electron correlation in closed-shell molecules.",
        "chess_endgame": "Explain the Philidor position defense technique in rook-and-pawn versus rook chess endgames.",
    }
    svds_by_dom = {}
    raw_by_dom = {}
    for dname, prompt in domains.items():
        txt = format_chat(tokenizer, [{"role": "user", "content": prompt}], enable_thinking=False)
        inp = tokenizer(txt, return_tensors="pt").to(DEVICE)
        out = model(**inp, use_cache=True)
        pkv = out.past_key_values
        svds_by_dom[dname] = {}
        raw_by_dom[dname] = {}
        for li in lin_layers:
            rs = pkv.get_recurrent_state(li, state_idx=0).detach().float().cpu()  # [1, H, D, D]
            U, sv, Vh = torch.linalg.svd(rs, full_matrices=False)
            svds_by_dom[dname][li] = (U[0], sv[0], Vh[0])  # [H, D, D], [H, D], [H, D, D]
            raw_by_dom[dname][li] = rs[0]

    # Compute per-layer & global spectral profile + cross-domain alignment for modes k=1,2,3,4
    dnames = list(domains.keys())
    per_layer_stats = []
    mode_cos_u = {k: [] for k in (1, 2, 3, 4)}
    mode_cos_v = {k: [] for k in (1, 2, 3, 4)}
    full_cos_list = []
    sem_cos_list = []

    for li in lin_layers:
        e1s, e2s, e3s, r_full, r_nosink = [], [], [], [], []
        for dn in dnames:
            _, sv, _ = svds_by_dom[dn][li]  # [H, D]
            e2 = sv ** 2
            tot = e2.sum(dim=-1).clamp(min=1e-12)
            e1s.append(float((e2[:, 0] / tot).mean().item()))
            e2s.append(float((e2[:, 1] / tot).mean().item()))
            e3s.append(float((e2[:, 2] / tot).mean().item()))
            p_full = sv / sv.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            r_full.append(float((-(p_full * p_full.clamp(min=1e-12).log()).sum(dim=-1)).exp().mean().item()))
            sv_sem = sv[:, 1:]
            p_sem = sv_sem / sv_sem.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            r_nosink.append(float((-(p_sem * p_sem.clamp(min=1e-12).log()).sum(dim=-1)).exp().mean().item()))

        layer_u1 = []
        layer_v1 = []
        layer_u2 = []
        layer_v2 = []
        for i in range(len(dnames)):
            for j in range(i + 1, len(dnames)):
                Ua, sva, Vha = svds_by_dom[dnames[i]][li]
                Ub, svb, Vhb = svds_by_dom[dnames[j]][li]
                for k in (1, 2, 3, 4):
                    cu = float((Ua[:, :, k - 1] * Ub[:, :, k - 1]).sum(dim=-1).abs().mean().item())
                    cv = float((Vha[:, k - 1, :] * Vhb[:, k - 1, :]).sum(dim=-1).abs().mean().item())
                    mode_cos_u[k].append(cu)
                    mode_cos_v[k].append(cv)
                    if k == 1:
                        layer_u1.append(cu)
                        layer_v1.append(cv)
                    elif k == 2:
                        layer_u2.append(cu)
                        layer_v2.append(cv)
                Sa = raw_by_dom[dnames[i]][li]
                Sb = raw_by_dom[dnames[j]][li]
                full_cos_list.append(float(F.cosine_similarity(Sa.flatten(1), Sb.flatten(1), dim=-1).mean().item()))
                # Semantic-only cross-domain cosine (after removing each domain's Rank-1 Sink)
                S_sink_a = torch.matmul(Ua[:, :, :1] * sva[:, :1].unsqueeze(-2), Vha[:, :1, :])
                S_sink_b = torch.matmul(Ub[:, :, :1] * svb[:, :1].unsqueeze(-2), Vhb[:, :1, :])
                sem_cos_list.append(float(F.cosine_similarity((Sa - S_sink_a).flatten(1), (Sb - S_sink_b).flatten(1), dim=-1).mean().item()))

        per_layer_stats.append({
            "layer": li,
            "top1_energy": round(float(np.mean(e1s)), 4),
            "top2_energy": round(float(np.mean(e2s)), 4),
            "top3_energy": round(float(np.mean(e3s)), 4),
            "eff_rank_full": round(float(np.mean(r_full)), 3),
            "eff_rank_nosink": round(float(np.mean(r_nosink)), 3),
            "cos_u1": round(float(np.mean(layer_u1)), 4),
            "cos_v1": round(float(np.mean(layer_v1)), 4),
            "cos_u2": round(float(np.mean(layer_u2)), 4),
            "cos_v2": round(float(np.mean(layer_v2)), 4),
        })

    # Return haiku donor states (both `S_sink` and `S_sem`) for Part B Cross-Domain Sink Transplant!
    haiku_donor = {}
    for li in lin_layers:
        Uh, svh, Vhh = svds_by_dom["autumn_haiku"][li]
        S_sink_h = torch.matmul(Uh[:, :, :1] * svh[:, :1].unsqueeze(-2), Vhh[:, :1, :]).unsqueeze(0)  # [1, H, D, D]
        S_sem_h = raw_by_dom["autumn_haiku"][li].unsqueeze(0) - S_sink_h
        haiku_donor[li] = (S_sink_h, S_sem_h)

    summary_a = {
        "n_domains": len(domains),
        "n_deltanet_layers": len(lin_layers),
        "mean_top1_energy": round(float(np.mean([x["top1_energy"] for x in per_layer_stats])), 4),
        "mean_top2_energy": round(float(np.mean([x["top2_energy"] for x in per_layer_stats])), 4),
        "mean_top3_energy": round(float(np.mean([x["top3_energy"] for x in per_layer_stats])), 4),
        "mean_eff_rank_full": round(float(np.mean([x["eff_rank_full"] for x in per_layer_stats])), 3),
        "mean_eff_rank_nosink": round(float(np.mean([x["eff_rank_nosink"] for x in per_layer_stats])), 3),
        "cross_domain_full_mat_cos": round(float(np.mean(full_cos_list)), 4),
        "cross_domain_sem_mat_cos": round(float(np.mean(sem_cos_list)), 4),
        "mode_alignment_u": {f"mode_{k}": round(float(np.mean(mode_cos_u[k])), 4) for k in (1, 2, 3, 4)},
        "mode_alignment_v": {f"mode_{k}": round(float(np.mean(mode_cos_v[k])), 4) for k in (1, 2, 3, 4)},
        "per_layer": per_layer_stats,
    }
    return summary_a, haiku_donor


@torch.no_grad()
def build_six_ablation_states(S_orig: torch.Tensor, haiku_sink: torch.Tensor, haiku_sem: torch.Tensor) -> torch.Tensor:
    """
    Returns [6, H, D, D] tensor corresponding to:
      0: Intact
      1: Zero_Rank1_Sink             (S - S_sink)
      2: Zero_Modes_2_to_8           (S - S_{2..8})
      3: Zero_Tail_9_to_128          (S_{1..8})
      4: Transplant_Haiku_Rank1_Sink (S_sink_haiku + S_sem_orig)
      5: Transplant_Haiku_Semantic   (S_sink_orig + S_sem_haiku)
    """
    U, sv, Vh = svd_decompose(S_orig)
    s_f = S_orig.float().cpu()
    S_sink = reconstruct_modes(U, sv, Vh, 0, 1)
    S_2_8 = reconstruct_modes(U, sv, Vh, 1, 8)
    S_1_8 = reconstruct_modes(U, sv, Vh, 0, 8)
    S_sem = s_f - S_sink

    s0 = s_f
    s1 = S_sem
    s2 = s_f - S_2_8
    s3 = S_1_8
    s4 = haiku_sink + S_sem
    s5 = S_sink + haiku_sem
    return torch.cat([s0, s1, s2, s3, s4, s5], dim=0).to(device=S_orig.device, dtype=S_orig.dtype).contiguous()


@torch.no_grad()
def run_part_b_double_dissociation(model, tokenizer, n_layers, layer_types, lin_layers, haiku_donor, gsm8k_items, mbpp_items) -> dict:
    cond_names = [
        "Intact",
        "Zero_Rank1_Sink",
        "Zero_Modes_2_to_8",
        "Zero_Tail_9_to_128",
        "Transplant_Haiku_Rank1_Sink",
        "Transplant_Haiku_Semantic",
    ]
    # B1: Teacher-forced continuation NLL / Perplexity on GSM8K gold solutions (N = len(gsm8k_items))
    nll_per_cond = {c: [] for c in cond_names}
    for pr in gsm8k_items:
        p_txt = format_chat(tokenizer, [{"role": "user", "content": f"Solve step by step:\n{pr['question']}"}], enable_thinking=False)
        inp_p = tokenizer(p_txt, return_tensors="pt").to(DEVICE)
        p_len = inp_p["input_ids"].shape[1]
        ans_ids = tokenizer.encode(pr["answer"], add_special_tokens=False)[:96]
        if len(ans_ids) < 6:
            continue
        o_p = model(**inp_p, use_cache=True)
        pkv_b = expand_hybrid_cache_for_batch(o_p.past_key_values, 6, n_layers, layer_types)
        for li in lin_layers:
            s_orig = o_p.past_key_values.get_recurrent_state(li, state_idx=0)
            h_sink, h_sem = haiku_donor[li]
            pkv_b.layers[li].recurrent_states[0].copy_(build_six_ablation_states(s_orig, h_sink, h_sem))
        ans_t = torch.tensor([ans_ids], dtype=torch.long, device=DEVICE).expand(6, -1)
        pos_t = torch.arange(p_len, p_len + len(ans_ids), dtype=torch.long, device=DEVICE).unsqueeze(0).expand(6, -1)
        # Note: first token logprob comes from prefill logits for Intact, so score tokens 1..L-1 conditioned on mutated state!
        # Wait: feed ans_ids[:, :-1] through mutated cache and score targets ans_ids[:, 1:] so ALL scored tokens pass through the mutated DeltaNet state!
        o_c = model(input_ids=ans_t[:, :-1], past_key_values=pkv_b, position_ids=pos_t[:, :-1], use_cache=False)
        logits_c = o_c.logits.float()  # [6, L-1, V]
        targets = ans_t[:, 1:]         # [6, L-1]
        for ci, cn in enumerate(cond_names):
            loss_val = float(F.cross_entropy(logits_c[ci], targets[ci]).item())
            nll_per_cond[cn].append(loss_val)

    # B2: Live Executable Python Code Generation Accuracy on MBPP (N = len(mbpp_items))
    mbpp_pass = {c: 0 for c in cond_names}
    for pr in mbpp_items:
        u1 = f"Write a concise Python function to solve the following task. Output ONLY a ```python``` code block.\n\nTask: {pr['prompt']}\nExample test: {pr['test_list'][0]}"
        p_txt = format_chat(tokenizer, [{"role": "user", "content": u1}], enable_thinking=False)
        inp_p = tokenizer(p_txt, return_tensors="pt").to(DEVICE)
        # Prefill up to penultimate token, mutate DeltaNet state, then process final prompt token so even Token 1 sees the ablated state!
        ids_pre = inp_p["input_ids"][:, :-1]
        ids_last = inp_p["input_ids"][:, -1:]
        p_len = inp_p["input_ids"].shape[1]
        o_pre = model(input_ids=ids_pre, use_cache=True)
        pkv_b = expand_hybrid_cache_for_batch(o_pre.past_key_values, 6, n_layers, layer_types)
        for li in lin_layers:
            s_orig = o_pre.past_key_values.get_recurrent_state(li, state_idx=0)
            h_sink, h_sem = haiku_donor[li]
            pkv_b.layers[li].recurrent_states[0].copy_(build_six_ablation_states(s_orig, h_sink, h_sem))
        pos_last = torch.full((6, 1), p_len - 1, dtype=torch.long, device=DEVICE)
        o_last = model(input_ids=ids_last.expand(6, -1), past_key_values=pkv_b, position_ids=pos_last, use_cache=True)
        reps = decode_batch(model, tokenizer, o_last.logits[:, -1, :], o_last.past_key_values, p_len, temps=[0.0] * 6, max_new=160)
        for ci, cn in enumerate(cond_names):
            v = verify_mbpp_code(reps[ci], pr["test_imports"], pr["test_list"])
            mbpp_pass[cn] += int(v["correct"])

    res_b = {}
    for cn in cond_names:
        mn = float(np.mean(nll_per_cond[cn]))
        res_b[cn] = {
            "gsm8k_mean_nll": round(mn, 4),
            "gsm8k_ppl": round(float(math.exp(min(mn, 20.0))), 3),
            "mbpp_pass": mbpp_pass[cn],
            "mbpp_n": len(mbpp_items),
            "mbpp_acc_pct": round(100.0 * mbpp_pass[cn] / max(1, len(mbpp_items)), 2),
        }
    return res_b


@torch.no_grad()
def run_part_c_multiscale_bifurcation(model, tokenizer, n_layers, layer_types, lin_layers, att_layers, mbpp_items) -> dict:
    batched_modes = [
        ("Standard_Retry_Greedy",    0.0),
        ("Standard_Retry_Temp08",    0.8),
        ("Wipe_DeltaNet_Only",       0.0),
        ("DeltaReinforce_Pos_0.60",  0.0),
        ("DeltaRepel_SinkProt_0.60", 0.0),
    ]
    all_names = [m for m, _ in batched_modes] + ["Wipe_FullAttn_Only"]
    items = {m: [] for m in all_names}

    for idx, pr in enumerate(mbpp_items):
        u1 = f"Write a concise Python function to solve the following task. Output ONLY a ```python``` code block.\n\nTask: {pr['prompt']}\nExample test: {pr['test_list'][0]}"
        p1_txt = format_chat(tokenizer, [{"role": "user", "content": u1}], enable_thinking=False)
        inp1 = tokenizer(p1_txt, return_tensors="pt").to(DEVICE)
        p1_len = inp1["input_ids"].shape[1]
        o1_p = model(**inp1, use_cache=True)
        snap_p = snapshot_hybrid_cache(o1_p.past_key_values, n_layers, layer_types)
        rep1 = decode_single(model, tokenizer, o1_p.logits[0, -1, :], o1_p.past_key_values, p1_len, max_new=160, temperature=0.0)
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
        suf_t = torch.tensor([suf_ids], dtype=torch.long, device=DEVICE)
        pos_s = torch.arange(r1_len, r1_len + len(suf_ids), dtype=torch.long, device=DEVICE).unsqueeze(0)

        o_b = model(input_ids=r1_full_ids, use_cache=True)
        pkv_b1 = o_b.past_key_values
        snap_a = snapshot_hybrid_cache(pkv_b1, n_layers, layer_types)
        B = len(batched_modes)
        batched_cache = expand_hybrid_cache_for_batch(pkv_b1, B, n_layers, layer_types)
        for li in lin_layers:
            sb = snap_p["recurrent"][li]
            sa = snap_a["recurrent"][li]
            cb = snap_p["conv"][li]
            ca = snap_a["conv"][li]
            s_pos = compute_deltanet_sink_protected_state_tensor(sb, sa, eta=-0.60, n_sink_modes=1, preserve_sem_norm=True)
            s_sp = compute_deltanet_sink_protected_state_tensor(sb, sa, eta=0.60, n_sink_modes=1, preserve_sem_norm=True)
            batched_cache.layers[li].recurrent_states[0].copy_(torch.cat([sa, sa, sb, s_pos, s_sp], dim=0))
            if cb is not None and ca is not None:
                batched_cache.layers[li].conv_states[0].copy_(torch.cat([ca, ca, cb, cb, cb], dim=0))
        o_fb_b = model(input_ids=suf_t.expand(B, -1), past_key_values=batched_cache, position_ids=pos_s.expand(B, -1), use_cache=True)
        reps_b = decode_batch(model, tokenizer, o_fb_b.logits[:, -1, :], o_fb_b.past_key_values, r1_len + len(suf_ids), temps=[t for _, t in batched_modes], max_new=160, base_seed=3030 + idx * 17)
        outs = {m: r for (m, _), r in zip(batched_modes, reps_b)}

        for li in att_layers:
            k_p, v_p = snap_p["kv"][li]
            pkv_b1.layers[li].keys = k_p.clone()
            pkv_b1.layers[li].values = v_p.clone()
        o_wf = model(input_ids=suf_t, past_key_values=pkv_b1, position_ids=pos_s, use_cache=True)
        outs["Wipe_FullAttn_Only"] = decode_single(model, tokenizer, o_wf.logits[0, -1, :], o_wf.past_key_values, r1_len + len(suf_ids), max_new=160, temperature=0.0)

        for m in all_names:
            v2 = verify_mbpp_code(outs[m], pr["test_imports"], pr["test_list"])
            dist = pairwise_ast_strategy_diversity([v1.get("ast_hist", {}), v2.get("ast_hist", {})]) if (v1["correct"] and v2["correct"]) else 0.0
            items[m].append({
                "r1_pass": int(v1["correct"]),
                "r2_pass": int(v2["correct"]),
                "pass_at_2": int(v1["correct"] or v2["correct"]),
                "valid_novel": int(v1["correct"] and v2["correct"] and dist > 0.05),
                "ast_dist": float(dist),
            })

    summary_c = {}
    for m in all_names:
        its = items[m]
        r1 = sum(x["r1_pass"] for x in its)
        r2 = sum(x["r2_pass"] for x in its)
        p2 = sum(x["pass_at_2"] for x in its)
        nv = sum(x["valid_novel"] for x in its)
        ds = [x["ast_dist"] for x in its if x["r1_pass"]]
        summary_c[m] = {
            "n_tasks": len(its),
            "r1_pass": r1,
            "r2_pass": r2,
            "pass_at_2_pct": round(100.0 * p2 / len(its), 2),
            "valid_novel": nv,
            "valid_novel_pct": round(100.0 * nv / max(1, r1), 2),
            "mean_ast_dist": round(float(np.mean(ds)) if ds else 0.0, 4),
        }
    return summary_c


def main():
    scales = sys.argv[1:] if len(sys.argv) > 1 else ["Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-4B"]
    gsm8k = list(load_dataset("openai/gsm8k", "main", split="test"))[:24]
    mbpp = list(load_dataset("google-research-datasets/mbpp", "sanitized", split="test"))[:24]

    out_path = LAB_DIR / "results" / "exp03_multiscale_sink_transplant_and_bifurcation.json"
    all_results = json.load(open(out_path)) if out_path.exists() else {}

    for model_id in scales:
        t0 = time.perf_counter()
        print(f"\n====================================================================", flush=True)
        print(f"[EXP03] Evaluating 2026 Hybrid Scale: {model_id} on {DEVICE}", flush=True)
        print(f"====================================================================", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map=DEVICE).eval()
        n_layers, layer_types, lin_layers, att_layers = get_hybrid_layer_partition(model)
        print(f"  Architecture: {n_layers} layers ({len(lin_layers)} Gated DeltaNet + {len(att_layers)} Full Attention)", flush=True)

        part_a, haiku_donor = run_part_a_spectral_anatomy(model, tokenizer, lin_layers)
        print(
            f"  [Part A - Rank-1 Sink Anatomy] Top1Energy={100*part_a['mean_top1_energy']:.2f}% | "
            f"Top2={100*part_a['mean_top2_energy']:.2f}% | EffRank {part_a['mean_eff_rank_full']:.2f}->{part_a['mean_eff_rank_nosink']:.2f}\n"
            f"     Cross-Domain |cos(u_k)|: M1={part_a['mode_alignment_u']['mode_1']:.4f}, M2={part_a['mode_alignment_u']['mode_2']:.4f}, "
            f"M3={part_a['mode_alignment_u']['mode_3']:.4f}, M4={part_a['mode_alignment_u']['mode_4']:.4f}\n"
            f"     Cross-Domain |cos(v_k)|: M1={part_a['mode_alignment_v']['mode_1']:.4f}, M2={part_a['mode_alignment_v']['mode_2']:.4f}, "
            f"M3={part_a['mode_alignment_v']['mode_3']:.4f}, M4={part_a['mode_alignment_v']['mode_4']:.4f}",
            flush=True,
        )

        part_b = run_part_b_double_dissociation(model, tokenizer, n_layers, layer_types, lin_layers, haiku_donor, gsm8k, mbpp[:20])
        print("  [Part B - Causal Double Dissociation: Spectral Ablation & Cross-Domain Haiku Transplant]", flush=True)
        for cn, st in part_b.items():
            print(f"     {cn:30s} | GSM8K NLL={st['gsm8k_mean_nll']:6.4f} (PPL={st['gsm8k_ppl']:7.3f}) | MBPP Acc={st['mbpp_pass']:2d}/{st['mbpp_n']} ({st['mbpp_acc_pct']:5.1f}%)", flush=True)

        part_c = run_part_c_multiscale_bifurcation(model, tokenizer, n_layers, layer_types, lin_layers, att_layers, mbpp)
        print("  [Part C - Hybrid Functional Bifurcation & DeltaRepel on MBPP N=24]", flush=True)
        for mn, st in part_c.items():
            print(
                f"     {mn:26s} | Pass@2={st['pass_at_2_pct']:5.1f}% | R2={st['r2_pass']:2d}/24 "
                f"| NovelValid={st['valid_novel']:2d}/{st['r1_pass']} ({st['valid_novel_pct']:5.1f}%) | MeanAST={st['mean_ast_dist']:.4f}",
                flush=True,
            )

        all_results[model_id] = {
            "n_layers": n_layers,
            "n_deltanet_layers": len(lin_layers),
            "n_full_attn_layers": len(att_layers),
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            "part_a_spectral_anatomy": part_a,
            "part_b_double_dissociation": part_b,
            "part_c_bifurcation": part_c,
        }
        json.dump(all_results, open(out_path, "w"), indent=2)
        print(f"  [Checkpoint saved to {out_path} in {time.perf_counter() - t0:.1f}s]", flush=True)

        del model, tokenizer, haiku_donor
        gc.collect()
        if DEVICE == "mps":
            torch.mps.empty_cache()

    print("\n[EXP03 COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
