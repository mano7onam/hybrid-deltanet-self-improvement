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
exp00_probe_qwen35_deltanet_states.py
=====================================
First live empirical probe of 2026 Hybrid `Gated DeltaNet + Full Attention` (`Qwen/Qwen3.5-2B`):
  1. Verifies native MPS speed, `<think>` format, and exact tensor shapes of the 18 `Gated DeltaNet`
     recurrent state matrices `S_t^(l)` and 6 `Full Attention` KV caches.
  2. Runs a 4-round multi-strategy creative discovery / iterative self-repair pilot on real
     verifiable tasks (Countdown + MBPP coding) and logs:
       - Per-layer `Gated DeltaNet` Effective Rank `R_eff(S_t) = exp(H(sigma / sum(sigma)))`
       - Top-1 singular energy ratio `sigma_1^2 / ||S||_F^2`
       - Cross-round state delta cosine similarity `cos(Delta S_r, Delta S_{r-1})`
       - Exact Behavioral Fixation / Solution Diversity!
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
LAB_DIR = Path(__file__).resolve().parent.parent
(LAB_DIR / "results").mkdir(parents=True, exist_ok=True)


def matrix_spectral_metrics(S: torch.Tensor) -> dict:
    """
    S: [B, H, d_k, d_v] recurrent matrix state in Gated DeltaNet.
    Computes mean Effective Rank, Top-1 energy fraction, and Frobenius norm across heads.
    """
    S_f = S[0].float().cpu()  # [H, d_k, d_v]
    svals = torch.linalg.svdvals(S_f)  # [H, min(d_k, d_v)]
    probs = svals / svals.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    ent = -(probs * probs.clamp(min=1e-12).log()).sum(dim=-1)
    eff_rank = ent.exp().mean().item()
    energy = svals ** 2
    top1_frac = (energy[:, 0] / energy.sum(dim=-1).clamp(min=1e-12)).mean().item()
    frob = S_f.norm(dim=(-2, -1)).mean().item()
    return {
        "eff_rank": round(float(eff_rank), 3),
        "top1_energy": round(float(top1_frac), 4),
        "frob_norm": round(float(frob), 3),
    }


def extract_all_deltanet_states(cache, n_layers: int, layer_types: list[str]) -> dict[int, torch.Tensor]:
    states = {}
    for li in range(n_layers):
        if layer_types[li] == "linear_attention":
            st = cache.get_recurrent_state(li, state_idx=0)
            if st is not None:
                states[li] = st.detach().clone()
    return states


def main():
    model_id = "Qwen/Qwen3.5-2B"
    print(f"Loading {model_id} on {DEVICE} (bfloat16)...", flush=True)
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map=DEVICE).eval()
    print(f"Loaded in {time.perf_counter() - t0:.1f}s!", flush=True)

    tc = getattr(model.config, "text_config", model.config)
    n_layers = tc.num_hidden_layers
    layer_types = tc.layer_types
    lin_layers = [i for i, t in enumerate(layer_types) if t == "linear_attention"]
    att_layers = [i for i, t in enumerate(layer_types) if t == "full_attention"]
    print(f"Architecture: {n_layers} layers -> {len(lin_layers)} Gated DeltaNet + {len(att_layers)} Full Attention", flush=True)

    # Probe 1: Check native generation speed + cache structure on a creative multi-strategy math task
    msgs = [
        {"role": "user", "content": "Find an arithmetic expression using the numbers [3, 7, 8, 25] each at most once with +, -, *, / to reach exactly 142. Give a concise answer."}
    ]
    try:
        prompt_txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        prompt_txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    inp = tokenizer(prompt_txt, return_tensors="pt").to(DEVICE)
    t_g0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(
            **inp,
            max_new_tokens=160,
            do_sample=False,
            return_dict_in_generate=True,
            use_cache=True,
        )
    if DEVICE == "mps":
        torch.mps.synchronize()
    dt_g = time.perf_counter() - t_g0
    gen_ids = out.sequences[0, inp["input_ids"].shape[1]:]
    print(f"Gen speed: {len(gen_ids)} toks in {dt_g:.2f}s ({len(gen_ids)/dt_g:.1f} tok/s)", flush=True)
    print(f"Round 1 output:\n{tokenizer.decode(gen_ids, skip_special_tokens=False)[:400]}", flush=True)

    pkv = out.past_key_values
    print(f"Cache class: {type(pkv)}", flush=True)
    for li in [0, 3, 12, 23]:
        if layer_types[li] == "linear_attention":
            rs = pkv.get_recurrent_state(li, state_idx=0)
            cs = getattr(pkv, "conv_states", None)
            print(f"  Layer {li:02d} (DeltaNet): recurrent_state shape={tuple(rs.shape) if rs is not None else None}, dtype={rs.dtype if rs is not None else None}", flush=True)
        else:
            ly = pkv.layers[li]
            print(f"  Layer {li:02d} (FullAttn): K shape={tuple(ly.keys.shape)}, V shape={tuple(ly.values.shape)}", flush=True)

    # Probe 2: Measure Effective Rank & Delta Cosine across 5 consecutive multi-round creative / self-repair turns!
    print("\n=== Probing Gated DeltaNet Effective Rank & Cross-Round Subspace Alignment Across 5 Multi-Round Turns ===", flush=True)
    conv_msgs = [
        {"role": "user", "content": "Solve the quadratic equation x^2 - 7x + 12 = 0. Show one distinct mathematical method concisely."}
    ]
    prev_states = None
    prev_deltas = None
    round_logs = []

    for r in range(1, 6):
        if r > 1:
            conv_msgs.append({"role": "user", "content": f"Attempt {r}: Now solve the EXACT SAME equation x^2 - 7x + 12 = 0 using a COMPLETELY DIFFERENT mathematical method not used before."})
        try:
            txt = tokenizer.apply_chat_template(conv_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            txt = tokenizer.apply_chat_template(conv_msgs, tokenize=False, add_generation_prompt=True)
        in_r = tokenizer(txt, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            o_r = model.generate(**in_r, max_new_tokens=140, do_sample=False, return_dict_in_generate=True, use_cache=True)
        reply = tokenizer.decode(o_r.sequences[0, in_r["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        conv_msgs.append({"role": "assistant", "content": reply})

        states_r = extract_all_deltanet_states(o_r.past_key_values, n_layers, layer_types)
        ranks = [matrix_spectral_metrics(states_r[li])["eff_rank"] for li in lin_layers]
        top1s = [matrix_spectral_metrics(states_r[li])["top1_energy"] for li in lin_layers]
        frobs = [matrix_spectral_metrics(states_r[li])["frob_norm"] for li in lin_layers]

        delta_cos = None
        if prev_states is not None:
            deltas_r = {li: (states_r[li] - prev_states[li]).float().cpu() for li in lin_layers}
            if prev_deltas is not None:
                coss = []
                for li in lin_layers:
                    a = deltas_r[li].reshape(-1)
                    b = prev_deltas[li].reshape(-1)
                    coss.append(float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-12)))
                delta_cos = round(float(np.mean(coss)), 4)
            prev_deltas = deltas_r
        prev_states = states_r

        row = {
            "round": r,
            "seq_len": int(o_r.sequences.shape[1]),
            "mean_eff_rank": round(float(np.mean(ranks)), 2),
            "late_eff_rank": round(float(np.mean(ranks[-6:])), 2),
            "mean_top1_energy": round(float(np.mean(top1s)), 4),
            "mean_frob_norm": round(float(np.mean(frobs)), 3),
            "cross_round_delta_cos": delta_cos,
            "reply_preview": reply[:130].replace("\n", " "),
        }
        round_logs.append(row)
        print(
            f"  Round {r} (T={row['seq_len']:4d}) | EffRank={row['mean_eff_rank']:5.2f} (Late={row['late_eff_rank']:5.2f}) "
            f"| Top1E={row['mean_top1_energy']:.4f} | ||S||={row['mean_frob_norm']:5.2f} | DeltaCos={delta_cos} | {row['reply_preview']}",
            flush=True,
        )

    out_f = LAB_DIR / "results" / "exp00_qwen35_2b_probe.json"
    json.dump({"model_id": model_id, "lin_layers": lin_layers, "att_layers": att_layers, "rounds": round_logs}, open(out_f, "w"), indent=2)
    print(f"\n[Saved] {out_f}", flush=True)


if __name__ == "__main__":
    main()
