# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch",
#   "transformers>=4.57.0",
#   "accelerate",
#   "huggingface_hub",
#   "datasets",
#   "numpy",
# ]
# ///
"""
exp06_rank1_sink_origin_and_long_context.py
===========================================
Deep Mechanistic Forensics of the `Gated DeltaNet Rank-1 Sink` Across 2026 Hybrid `Qwen3.5`
(`0.8B`, `2B`, `4B`):

  Part A — Causal Origin Test (Raw Zero-BOS 8-First-Word Prompts vs. Chat-Templated Prompts):
    Tests whether the 85–99.8% `Rank-1 Sink` is merely a `<|im_start|>`/BOS artifact OR an
    intrinsic weight-space dynamical attractor of the Gated Delta Rule recurrence!
    Measures `Top1Energy`, `EffRank`, `|cos(u_1)|`, `|cos(v_1)|` across prefix lengths
    `t = 1, 2, 4, 8, 16, 32, 64` for:
      (1) 8 raw texts starting with 8 COMPLETELY DIFFERENT first tokens (`add_special_tokens=False`),
      (2) Same 8 prompts wrapped in standard chat template (`<|im_start|>user\n...`).
    Also extracts exact live Gated DeltaNet retention gate `alpha_t = exp(g_t)` and write gate
    `beta_t = sigmoid(b_t)` at `t = 0` vs `t > 0` across all linear layers!

  Part B — Long-Context Trajectory (`L = 64 -> 2048`) & Sliding-Window KV Eviction Phase Transition:
    1. Tracks `Top1Energy(L)`, `EffRank(L)`, `EffRank_NoSink(L)` from `L = 64` to `L = 2048`
       tokens on real multi-paragraph code/math documents (`0.8B`, `2B`, `4B`).
    2. Resolves the `Qwen3.5-4B` Bypass Mystery from `exp03`: compares spectral ablation &
       Haiku Transplant (`Intact`, `Zero_Rank1_Sink`, `Transplant_Haiku_Rank1_Sink`,
       `Zero_Modes_2_to_8`, `Transplant_Haiku_Semantic`) under:
         (i) Full `Full-Attention KV` intact (short-horizon regime where `4B` bypasses `DeltaNet`), vs.
        (ii) Sliding-Window `Full-Attention KV` (`W = 16` local tokens retained, distant prompt
             evicted from `Full-Attn KV` so `Gated DeltaNet` is the ONLY carrier of distant context!).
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

from deltanet_state_surgery import get_hybrid_layer_partition

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def format_chat(tokenizer, msgs: list[dict]) -> str:
    try:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def get_linear_modules(model) -> dict[int, torch.nn.Module]:
    mods = {}
    for name, mod in model.named_modules():
        if name.endswith(".linear_attn"):
            # Extract layer index from `...layers.<idx>.linear_attn`
            parts = name.split(".")
            for p in reversed(parts[:-1]):
                if p.isdigit():
                    mods[int(p)] = mod
                    break
    return mods


@torch.no_grad()
def analyze_prefix_evolution(model, tokenizer, lin_layers: list[int], texts: list[str], add_special: bool, lengths=(1, 2, 4, 8, 16, 32, 64)) -> dict:
    # Tokenize all 8 texts cleanly and verify distinct first tokens when add_special=False
    toks_list = [tokenizer.encode(t, add_special_tokens=add_special) for t in texts]
    first_toks = [t[0] for t in toks_list]

    results_by_len = {}
    for L in lengths:
        svds = []
        for toks in toks_list:
            sub = toks[: min(L, len(toks))]
            inp = torch.tensor([sub], dtype=torch.long, device=DEVICE)
            out = model(input_ids=inp, use_cache=True)
            pkv = out.past_key_values
            per_l = {}
            for li in lin_layers:
                rs = pkv.get_recurrent_state(li, state_idx=0)[0].detach().float().cpu()  # [H, D, D]
                U, sv, Vh = torch.linalg.svd(rs, full_matrices=False)
                per_l[li] = (U, sv, Vh)
            svds.append(per_l)

        # Aggregate Top1Energy, L0 Top1Energy, EffRank, |cos(u_1)|, |cos(v_1)| across all 28 pairs!
        e1_all, e1_l0, r_full, r_ns = [], [], [], []
        u1_all, v1_all, u1_l0, v1_l0 = [], [], [], []
        for li in lin_layers:
            for d_i in range(len(svds)):
                _, sv, _ = svds[d_i][li]
                e2 = sv ** 2
                e1 = float((e2[:, 0] / e2.sum(dim=-1).clamp(min=1e-12)).mean().item())
                e1_all.append(e1)
                if li == lin_layers[0]:
                    e1_l0.append(e1)
                p = sv / sv.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                r_full.append(float((-(p * p.clamp(min=1e-12).log()).sum(dim=-1)).exp().mean().item()))
                p2 = sv[:, 1:] / sv[:, 1:].sum(dim=-1, keepdim=True).clamp(min=1e-12)
                r_ns.append(float((-(p2 * p2.clamp(min=1e-12).log()).sum(dim=-1)).exp().mean().item()))

            for i in range(len(svds)):
                for j in range(i + 1, len(svds)):
                    Ua, _, Vha = svds[i][li]
                    Ub, _, Vhb = svds[j][li]
                    cu = float((Ua[:, :, 0] * Ub[:, :, 0]).sum(dim=-1).abs().mean().item())
                    cv = float((Vha[:, 0, :] * Vhb[:, 0, :]).sum(dim=-1).abs().mean().item())
                    u1_all.append(cu)
                    v1_all.append(cv)
                    if li == lin_layers[0]:
                        u1_l0.append(cu)
                        v1_l0.append(cv)

        results_by_len[str(L)] = {
            "mean_top1_energy": round(float(np.mean(e1_all)), 4),
            "l0_top1_energy": round(float(np.mean(e1_l0)), 4),
            "mean_eff_rank": round(float(np.mean(r_full)), 3),
            "mean_eff_rank_nosink": round(float(np.mean(r_ns)), 3),
            "mean_cos_u1": round(float(np.mean(u1_all)), 4),
            "mean_cos_v1": round(float(np.mean(v1_all)), 4),
            "l0_cos_u1": round(float(np.mean(u1_l0)), 4),
            "l0_cos_v1": round(float(np.mean(v1_l0)), 4),
        }
    return {"n_unique_first_tokens": len(set(first_toks)), "first_token_ids": first_toks, "by_length": results_by_len}


@torch.no_grad()
def measure_gate_forensics(model, tokenizer, lin_layers: list[int], sample_text: str, add_special: bool) -> dict:
    """Hooks every `linear_attn` to record exact retention gate `alpha_t = exp(g_t)` and write gate `beta_t` at t=0 vs t>0."""
    lin_mods = get_linear_modules(model)
    captured = {}

    def make_hook(li):
        def _hook(mod, args, kwargs, output):
            hs = args[0] if len(args) > 0 else kwargs["hidden_states"]  # [B, T, H_dim]
            b = mod.in_proj_b(hs).sigmoid().float()  # [B, T, H]
            a = mod.in_proj_a(hs).float()
            g = -mod.A_log.float().exp() * F.softplus(a + mod.dt_bias.float())
            alpha = g.exp()  # [B, T, H]
            captured[li] = {
                "alpha_t0": round(float(alpha[0, 0].mean().item()), 4),
                "alpha_t1_end": round(float(alpha[0, 1:].mean().item()), 4) if alpha.shape[1] > 1 else 0.0,
                "alpha_t0_max_head": round(float(alpha[0, 0].max().item()), 4),
                "beta_t0": round(float(b[0, 0].mean().item()), 4),
                "beta_t1_end": round(float(b[0, 1:].mean().item()), 4) if b.shape[1] > 1 else 0.0,
            }
        return _hook

    hooks = [lin_mods[li].register_forward_hook(make_hook(li), with_kwargs=True) for li in lin_layers if li in lin_mods]
    toks = tokenizer.encode(sample_text, add_special_tokens=add_special)[:128]
    _ = model(input_ids=torch.tensor([toks], dtype=torch.long, device=DEVICE), use_cache=False)
    for h in hooks:
        h.remove()

    l0 = captured.get(lin_layers[0], {})
    return {
        "l0_gates": l0,
        "mean_alpha_t0": round(float(np.mean([v["alpha_t0"] for v in captured.values()])), 4),
        "mean_alpha_rest": round(float(np.mean([v["alpha_t1_end"] for v in captured.values()])), 4),
        "mean_beta_t0": round(float(np.mean([v["beta_t0"] for v in captured.values()])), 4),
        "mean_beta_rest": round(float(np.mean([v["beta_t1_end"] for v in captured.values()])), 4),
    }


@torch.no_grad()
def measure_long_context_scaling(model, tokenizer, lin_layers: list[int], long_doc: str, lengths=(64, 128, 256, 512, 1024, 2048)) -> dict:
    toks = tokenizer.encode(long_doc, add_special_tokens=False)
    out_map = {}
    for L in lengths:
        if len(toks) < L:
            continue
        inp = torch.tensor([toks[:L]], dtype=torch.long, device=DEVICE)
        o = model(input_ids=inp, use_cache=True)
        pkv = o.past_key_values
        e1s, r_full, r_ns, frobs = [], [], [], []
        for li in lin_layers:
            rs = pkv.get_recurrent_state(li, state_idx=0)[0].detach().float().cpu()
            sv = torch.linalg.svdvals(rs)
            e2 = sv ** 2
            f2 = e2.sum(dim=-1).clamp(min=1e-12)
            e1s.append(float((e2[:, 0] / f2).mean().item()))
            frobs.append(float(f2.sqrt().mean().item()))
            p = sv / sv.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            r_full.append(float((-(p * p.clamp(min=1e-12).log()).sum(dim=-1)).exp().mean().item()))
            p2 = sv[:, 1:] / sv[:, 1:].sum(dim=-1, keepdim=True).clamp(min=1e-12)
            r_ns.append(float((-(p2 * p2.clamp(min=1e-12).log()).sum(dim=-1)).exp().mean().item()))
        out_map[str(L)] = {
            "top1_energy": round(float(np.mean(e1s)), 4),
            "eff_rank": round(float(np.mean(r_full)), 3),
            "eff_rank_nosink": round(float(np.mean(r_ns)), 3),
            "mean_frob_norm": round(float(np.mean(frobs)), 3),
        }
    return out_map


def svd_reconstruct(U, sv, Vh, s, e):
    return torch.matmul(U[..., s:e] * sv[..., s:e].unsqueeze(-2), Vh[..., s:e, :])


@torch.no_grad()
def run_sliding_window_bypass_test(model, tokenizer, n_layers, layer_types, lin_layers, att_layers, gsm_items) -> dict:
    """
    Tests the `4B` Full-Attention Bypass Hypothesis directly!
    Evaluates GSM8K gold-continuation PPL under 5 DeltaNet spectral interventions:
      (a) `Full_KV_Intact` (standard full-attention KV cache over entire prompt), vs.
      (b) `Sliding_Window_KV_W12` (evicts distant prompt tokens from `Full-Attn KV`, keeping ONLY
          the last 12 tokens of the prompt — forcing ALL earlier problem numbers & premises to flow
          exclusively through the `Gated DeltaNet` matrix states!).
    """
    # Compute Haiku donor states
    haiku_txt = format_chat(tokenizer, [{"role": "user", "content": "Compose three delicate traditional Japanese haiku poems about cold autumn rain falling on cedar roofs at dusk."}])
    o_h = model(**tokenizer(haiku_txt, return_tensors="pt").to(DEVICE), use_cache=True)
    haiku_donor = {}
    for li in lin_layers:
        rs = o_h.past_key_values.get_recurrent_state(li, state_idx=0).float().cpu()
        U, sv, Vh = torch.linalg.svd(rs, full_matrices=False)
        S_sink = svd_reconstruct(U, sv, Vh, 0, 1)
        haiku_donor[li] = (S_sink, rs - S_sink)

    conds = ["Intact", "Zero_Rank1_Sink", "Transplant_Haiku_Rank1_Sink", "Zero_Modes_2_to_8", "Transplant_Haiku_Semantic"]
    res = {}
    for kv_mode in ("Full_KV_Intact", "Sliding_Window_KV_W12"):
        nlls = {c: [] for c in conds}
        for pr in gsm_items:
            p_txt = format_chat(tokenizer, [{"role": "user", "content": f"Solve step by step:\n{pr['question']}"}])
            inp_p = tokenizer(p_txt, return_tensors="pt").to(DEVICE)
            p_len = inp_p["input_ids"].shape[1]
            ans_ids = tokenizer.encode(pr["answer"], add_special_tokens=False)[:96]
            if len(ans_ids) < 6:
                continue
            o_p = model(**inp_p, use_cache=True)
            # Build B=5 batch cache
            pkv_b = copy.deepcopy(o_p.past_key_values)
            for li in range(n_layers):
                ly = pkv_b.layers[li]
                if layer_types[li] == "linear_attention":
                    rs = pkv_b.get_recurrent_state(li, state_idx=0)
                    cs = pkv_b.get_conv_state(li)
                    s_f = rs.float().cpu()
                    U, sv, Vh = torch.linalg.svd(s_f, full_matrices=False)
                    S_sink = svd_reconstruct(U, sv, Vh, 0, 1)
                    S_2_8 = svd_reconstruct(U, sv, Vh, 1, 8)
                    S_sem = s_f - S_sink
                    h_sink, h_sem = haiku_donor[li]
                    stacked = torch.cat([s_f, S_sem, h_sink + S_sem, s_f - S_2_8, S_sink + h_sem], dim=0).to(device=rs.device, dtype=rs.dtype).contiguous()
                    ly.recurrent_states[0] = stacked
                    if cs is not None:
                        ly.conv_states[0] = cs.repeat(5, 1, 1).contiguous()
                else:
                    k, v = ly.keys, ly.values
                    if kv_mode == "Sliding_Window_KV_W12" and k.shape[2] > 12:
                        # Evict all early prompt tokens from Full-Attention KV — keep ONLY last 12 local tokens!
                        k = k[:, :, -12:, :]
                        v = v[:, :, -12:, :]
                    ly.keys = k.repeat(5, 1, 1, 1).contiguous()
                    ly.values = v.repeat(5, 1, 1, 1).contiguous()

            ans_t = torch.tensor([ans_ids], dtype=torch.long, device=DEVICE).expand(5, -1)
            pos_t = torch.arange(p_len, p_len + len(ans_ids), dtype=torch.long, device=DEVICE).unsqueeze(0).expand(5, -1)
            o_c = model(input_ids=ans_t[:, :-1], past_key_values=pkv_b, position_ids=pos_t[:, :-1], use_cache=False)
            logits_c = o_c.logits.float()
            targets = ans_t[:, 1:]
            for ci, cn in enumerate(conds):
                nlls[cn].append(float(F.cross_entropy(logits_c[ci], targets[ci]).item()))

        res[kv_mode] = {
            cn: {"mean_nll": round(float(np.mean(nlls[cn])), 4), "ppl": round(float(math.exp(min(float(np.mean(nlls[cn])), 20.0))), 3)}
            for cn in conds
        }
    return res


def main():
    raw_texts = [
        "def merge_sort(arr):\n    if len(arr) <= 1:\n        return arr\n    mid = len(arr) // 2\n    left = merge_sort(arr[:mid])\n    right = merge_sort(arr[mid:])\n    res = []\n    i = j = 0\n    while i < len(left) and j < len(right):\n        if left[i] < right[j]:\n            res.append(left[i]); i += 1\n        else:\n            res.append(right[j]); j += 1\n    return res + left[i:] + right[j:]",
        "Theorem 4.2 states that any integer equation x^2 - 3y^2 = 2 admits no solutions in integers because reducing modulo 3 yields x^2 congruent to 2 mod 3, which is impossible since quadratic residues modulo 3 are strictly 0 and 1. Therefore by elementary number theory the Diophantine curve has empty rational integral locus.",
        "Autumn rain falls softly across the cedar shingles while cold mist gathers above the quiet mountain valley. Yellow maple leaves drift onto dark stone lanterns beside the empty shrine path, and distant temple bells echo slowly through the fading twilight breeze before winter frost arrives.",
        "Mitochondrial F1Fo ATP synthase operates as a coupled rotary molecular nanomachine embedded in the inner mitochondrial membrane. Proton translocation down the electrochemical gradient drives rotation of the membrane-embedded c-ring and central gamma stalk, inducing sequential conformational transitions across three catalytic beta subunits.",
        "SELECT department_id, COUNT(DISTINCT employee_id) AS active_staff, AVG(salary) AS mean_comp FROM payroll_records WHERE hire_date >= '2024-01-01' AND status = 'ACTIVE' GROUP BY department_id HAVING COUNT(employee_id) > 10 ORDER BY mean_comp DESC LIMIT 25;",
        "In 235 AD the Roman Empire entered the protracted Third Century Crisis following the assassination of Severus Alexander by mutinous legions on the Rhine frontier. Continuous civil wars, severe currency debasement of the silver denarius, plague outbreaks, and simultaneous Germanic and Sassanid incursions fractured imperial administration.",
        "17 * 24 + 93 equals 501 because 17 * 20 = 340, 17 * 4 = 68, summing to 408, and adding 93 yields 501. Checking the modular remainder modulo 9 confirms (8 * 6 + 3) mod 9 = 51 mod 9 = 6, matching 5 + 0 + 1 = 6 identically without arithmetic drift.",
        "Quantum entanglement arises whenever the composite state vector of two or more subsystems cannot be factored as a single tensor product of pure subsystem states. Measuring an observable on subsystem A instantaneously updates the conditional density operator of subsystem B regardless of spatial separation, violating Bell-CHSH inequalities.",
    ]

    gsm8k = list(load_dataset("openai/gsm8k", "main", split="test"))[:24]
    # Build a rich 2500+ token realistic document from GSM8K + MBPP prompts for long-context scaling test!
    mbpp = list(load_dataset("google-research-datasets/mbpp", "sanitized", split="test"))[:40]
    long_doc = "\n\n".join([f"# Problem {i}\n{m['prompt']}\n{m['code']}" for i, m in enumerate(mbpp)])

    scales = ["Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-4B"]
    out_path = LAB_DIR / "results" / "exp06_rank1_sink_origin_and_long_context.json"
    all_res = {}

    for model_id in scales:
        t0 = time.perf_counter()
        print(f"\n========================================================================", flush=True)
        print(f"[EXP06] Origin & Long-Context Forensics: {model_id}", flush=True)
        print(f"========================================================================", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map=DEVICE).eval()
        n_layers, layer_types, lin_layers, att_layers = get_hybrid_layer_partition(model)

        # Part A1: Raw Zero-BOS (8 completely distinct first tokens!) vs Chat-Templated!
        raw_ev = analyze_prefix_evolution(model, tokenizer, lin_layers, raw_texts, add_special=False, lengths=(1, 2, 4, 8, 16, 32, 64))
        chat_texts = [format_chat(tokenizer, [{"role": "user", "content": t}]) for t in raw_texts]
        chat_ev = analyze_prefix_evolution(model, tokenizer, lin_layers, chat_texts, add_special=False, lengths=(1, 2, 4, 8, 16, 32, 64))
        gates_raw = measure_gate_forensics(model, tokenizer, lin_layers, raw_texts[0], add_special=False)
        gates_chat = measure_gate_forensics(model, tokenizer, lin_layers, chat_texts[0], add_special=False)

        print(f"  [Part A - ZERO-BOS RAW ({raw_ev['n_unique_first_tokens']}/8 unique first tokens) vs CHAT-TEMPLATED]", flush=True)
        for L in ("1", "2", "4", "8", "16", "32", "64"):
            r = raw_ev["by_length"][L]
            c = chat_ev["by_length"][L]
            print(
                f"    t={int(L):2d} | RAW: Top1={100*r['mean_top1_energy']:5.1f}% (L0={100*r['l0_top1_energy']:5.1f}%) |cos v1|={r['mean_cos_v1']:.3f} (L0={r['l0_cos_v1']:.3f}) "
                f"|| CHAT: Top1={100*c['mean_top1_energy']:5.1f}% (L0={100*c['l0_top1_energy']:5.1f}%) |cos v1|={c['mean_cos_v1']:.3f}",
                flush=True,
            )
        print(f"  [Gate Forensics RAW ] alpha_t0={gates_raw['mean_alpha_t0']:.4f} vs rest={gates_raw['mean_alpha_rest']:.4f} | beta_t0={gates_raw['mean_beta_t0']:.4f} vs rest={gates_raw['mean_beta_rest']:.4f} | L0={gates_raw['l0_gates']}", flush=True)
        print(f"  [Gate Forensics CHAT] alpha_t0={gates_chat['mean_alpha_t0']:.4f} vs rest={gates_chat['mean_alpha_rest']:.4f} | beta_t0={gates_chat['mean_beta_t0']:.4f} vs rest={gates_chat['mean_beta_rest']:.4f} | L0={gates_chat['l0_gates']}", flush=True)

        # Part B1: Long-context spectral scaling L = 64 .. 2048
        lc = measure_long_context_scaling(model, tokenizer, lin_layers, long_doc, lengths=(64, 128, 256, 512, 1024, 2048))
        print("  [Part B1 - Long-Context Spectral Scaling L=64..2048]", flush=True)
        for L, st in lc.items():
            print(f"    L={int(L):4d} | Top1={100*st['top1_energy']:5.2f}% | EffR={st['eff_rank']:5.2f} -> NoSink={st['eff_rank_nosink']:5.2f} | Frob={st['mean_frob_norm']:6.2f}", flush=True)

        # Part B2: Sliding-Window KV Eviction Phase Transition (Full KV vs W=12 KV)
        sw = run_sliding_window_bypass_test(model, tokenizer, n_layers, layer_types, lin_layers, att_layers, gsm8k)
        print("  [Part B2 - Full-Attention Bypass vs Sliding-Window KV Eviction (GSM8K N=24 PPL)]", flush=True)
        for kv_m in ("Full_KV_Intact", "Sliding_Window_KV_W12"):
            row = sw[kv_m]
            p0 = row["Intact"]["ppl"]
            print(f"    {kv_m:22s}: Intact={p0:.3f} | ZeroSink={row['Zero_Rank1_Sink']['ppl']:.3f} ({100*(row['Zero_Rank1_Sink']['ppl']-p0)/p0:+.1f}%) | HaikuSink={row['Transplant_Haiku_Rank1_Sink']['ppl']:.3f} ({100*(row['Transplant_Haiku_Rank1_Sink']['ppl']-p0)/p0:+.1f}%) | Zero2-8={row['Zero_Modes_2_to_8']['ppl']:.3f} ({100*(row['Zero_Modes_2_to_8']['ppl']-p0)/p0:+.1f}%) | HaikuSem={row['Transplant_Haiku_Semantic']['ppl']:.3f} ({100*(row['Transplant_Haiku_Semantic']['ppl']-p0)/p0:+.1f}%)", flush=True)

        all_res[model_id] = {
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            "part_a_raw_zero_bos": raw_ev,
            "part_a_chat_templated": chat_ev,
            "part_a_gates_raw": gates_raw,
            "part_a_gates_chat": gates_chat,
            "part_b1_long_context": lc,
            "part_b2_sliding_window_bypass": sw,
        }
        json.dump(all_res, open(out_path, "w"), indent=2)
        del model, tokenizer
        gc.collect()
        if DEVICE == "mps":
            torch.mps.empty_cache()

    print(f"\n[EXP06 COMPLETE -> {out_path}]", flush=True)


if __name__ == "__main__":
    main()
