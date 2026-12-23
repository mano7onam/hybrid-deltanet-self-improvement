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
exp04_hybrid_rlvr_creativity_self_improvement.py
================================================
Pillar 2 — Live Weight-Level Online Verifiable Self-Improvement (`RLVR / GRPO` LoRA)
on 100% Official Public Benchmarks (`MBPP-train` -> Held-Out `MBPP-test` & Cross-Domain `GSM8K-test`)
on 2026 Hybrid `Qwen/Qwen3.5-2B` (18 `Gated DeltaNet` + 6 `Full Attention` layers).

Zero synthetic toy tasks, zero human gold solutions used for training (100% self-generated
rollouts verified strictly by sandboxed Python unit tests!), zero external PEFT fragility.

Evaluates 5 rigorously controlled online self-improvement arms over `R = 4` recursive rounds
(`20` official `MBPP-train` tasks/round x `G = 8` rollouts = `640` live executions/arm = `3,200` total):

  Track A — Architectural Locus of Self-Improvement & Mode Collapse (same `Standard_GRPO`):
    1. `Standard_GRPO_FullHybrid`     (LoRA r=16 on 18 DeltaNet + 6 FullAttn: 6.19M params)
    2. `Standard_GRPO_DeltaNetOnly`   (LoRA r=16 ONLY on 18 Gated DeltaNet layers: ~4.7M params)
    3. `Standard_GRPO_FullAttnOnly`   (LoRA r=48 ONLY on 6 Full Attention layers: ~4.5M params — param-matched!)

  Track B — Creativity-Preserving Continual Self-Improvement (all FullHybrid LoRA r=16):
    4. `Isothermal_Entropy_GRPO`      (Dec 21, 2026 SOTA `arXiv:2612.34288`: exact orthogonalized
                                       token-entropy gradient projection `g_iso = g_pg - proj(g_pg, g_H)`)
    5. `AsymHybrid_Contrastive_GRPO`  (OUR CLOSED-LOOP METHOD directly grounded in `exp02`:
                                       Wave 1 draws 4 rollouts; on Wave-1 verified successes, Wave 2 keeps
                                       `Full-Attn KV` of the solution as contrast anchor while WIPING all
                                       18 `DeltaNet` states to invent structurally distinct Python algorithms;
                                       on Wave-1 failures, Wave 2 resets cleanly without poisoning `Full-Attn KV`;
                                       all verified Wave-1 & Wave-2 solutions are distilled into zero-shot
                                       weights `P(y|x)` with Strategy-Inverse Advantage Reweighting `1/sqrt(n_c)`!)

At EVERY round `r = 0, 1, 2, 3, 4`, measures on strictly held-out official test splits:
  - In-Domain Official `MBPP-test` (`N = 32`, `G = 8` rollouts/task):
      `Pass@1`, unbiased `Pass@8`, `Unique Verified AST Algorithms`, `Mean Pairwise AST Distance`
  - Cross-Domain OOD Official `GSM8K-test` (`N = 32`, `G = 4` rollouts/task):
      `Pass@1`, unbiased `Pass@4`, `Cross-Task Collapse Delta`
  - Live Internal `Gated DeltaNet` Spectral Geometry (`Top-1 Rank-1 Sink Energy`, `EffRank`, `EffRank_NoSink`)!
"""

from __future__ import annotations

import copy
import gc
import json
import math
import re
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR / "src"))

from deltanet_state_surgery import (
    compute_deltanet_spectral_stats,
    get_hybrid_layer_partition,
    snapshot_hybrid_cache,
)
from verifiers_and_diversity import (
    pairwise_ast_strategy_diversity,
    verify_mbpp_code,
)

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


# ---------------------------------------------------------------------------
# 1. Clean Native PyTorch LoRA Injection for Qwen3.5 Hybrid Architectures
# ---------------------------------------------------------------------------
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        in_f, out_f = base.in_features, base.out_features
        self.r = r
        self.scale = alpha / float(r)
        self.lora_A = nn.Parameter(torch.empty((r, in_f), device=base.weight.device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((out_f, r), device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
        return out + delta.to(dtype=out.dtype)


def inject_hybrid_lora(model: nn.Module, scope: str = "full_hybrid", r: int = 16, alpha: float = 32.0) -> list[nn.Parameter]:
    for p in model.parameters():
        p.requires_grad_(False)

    dn_targets = {"in_proj_qkv", "in_proj_z", "out_proj"}
    fa_targets = {"q_proj", "k_proj", "v_proj", "o_proj"}

    trainable = []
    replaced = 0
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        leaf = name.split(".")[-1]
        is_dn = (".linear_attn." in name) and (leaf in dn_targets)
        is_fa = (".self_attn." in name) and (leaf in fa_targets)
        take = (
            (scope == "full_hybrid" and (is_dn or is_fa))
            or (scope == "deltanet_only" and is_dn)
            or (scope == "fullattn_only" and is_fa)
        )
        if not take:
            continue
        parts = name.split(".")
        parent = model
        for p_name in parts[:-1]:
            parent = getattr(parent, p_name)
        wrapped = LoRALinear(mod, r=r, alpha=alpha)
        setattr(parent, parts[-1], wrapped)
        trainable.extend([wrapped.lora_A, wrapped.lora_B])
        replaced += 1

    n_params = sum(p.numel() for p in trainable)
    print(f"  [LoRA] scope={scope:14s} | rank={r:2d} | wrapped={replaced:3d} layers | trainable={n_params/1e6:.2f}M params", flush=True)
    return trainable


def restore_base_from_lora(model: nn.Module) -> None:
    for name, mod in list(model.named_modules()):
        if isinstance(mod, LoRALinear):
            parts = name.split(".")
            parent = model
            for p_name in parts[:-1]:
                parent = getattr(parent, p_name)
            setattr(parent, parts[-1], mod.base)


# ---------------------------------------------------------------------------
# 2. Fast Batched Hybrid Sampling & Verifier-Gated Asymmetric Rollouts
# ---------------------------------------------------------------------------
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


def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def expand_cache_batch(cache_b1, B: int, n_layers: int, layer_types: list[str]):
    batched = copy.deepcopy(cache_b1)
    for li in range(n_layers):
        ly = batched.layers[li]
        if layer_types[li] == "linear_attention":
            rs = batched.get_recurrent_state(li, state_idx=0)
            cs = batched.get_conv_state(li)
            if rs is not None:
                ly.recurrent_states[0] = rs.repeat(B, 1, 1, 1).contiguous()
            if cs is not None:
                ly.conv_states[0] = cs.repeat(B, 1, 1).contiguous()
        else:
            if getattr(ly, "keys", None) is not None:
                ly.keys = ly.keys.repeat(B, 1, 1, 1).contiguous()
            if getattr(ly, "values", None) is not None:
                ly.values = ly.values.repeat(B, 1, 1, 1).contiguous()
    return batched


@torch.no_grad()
def batched_sample_from_prefill(
    model,
    tokenizer,
    prefill_logits: torch.Tensor,
    cache_b1,
    start_pos: int,
    n_layers: int,
    layer_types: list[str],
    B: int = 8,
    max_new: int = 160,
    temperature: float = 0.85,
    top_p: float = 0.95,
    seed: int = 2026,
) -> tuple[list[str], list[list[int]]]:
    eos_set = get_eos_set(tokenizer)
    eos_id = tokenizer.eos_token_id
    batched_cache = expand_cache_batch(cache_b1, B, n_layers, layer_types)
    rngs = [torch.Generator(device="cpu").manual_seed(seed + i * 131) for i in range(B)]

    def _pick(l1d, g):
        if temperature <= 1e-5:
            return int(torch.argmax(l1d).item())
        probs = torch.softmax(l1d.float() / temperature, dim=-1)
        sp, si = torch.sort(probs, descending=True)
        cs = torch.cumsum(sp, dim=-1)
        sp = sp.masked_fill((cs - sp) > top_p, 0.0)
        sp = sp / sp.sum().clamp(min=1e-12)
        c = torch.multinomial(sp.cpu(), num_samples=1, generator=g)
        return int(si.cpu()[c].item())

    seqs = [[] for _ in range(B)]
    finished = [False] * B
    cur = []
    for i in range(B):
        l_i = prefill_logits[i] if prefill_logits.ndim == 2 else prefill_logits
        t = _pick(l_i, rngs[i])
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
        o = model(input_ids=inp_t, past_key_values=batched_cache, position_ids=pos_t, use_cache=True)
        batched_cache = o.past_key_values
        nxt = []
        for i in range(B):
            if finished[i]:
                nxt.append(eos_id)
            else:
                t = _pick(o.logits[i, -1, :], rngs[i])
                seqs[i].append(t)
                if t in eos_set:
                    finished[i] = True
                nxt.append(t)
        cur = nxt
        pos += 1

    texts = [tokenizer.decode(s, skip_special_tokens=True).strip() for s in seqs]
    return texts, seqs


@torch.no_grad()
def generate_mbpp_rollouts(
    model,
    tokenizer,
    user_prompt: str,
    task: dict,
    n_layers: int,
    layer_types: list[str],
    lin_layers: list[int],
    G: int = 8,
    max_new: int = 160,
    temperature: float = 0.85,
    use_asym_contrastive: bool = False,
    seed: int = 2026,
) -> tuple[list[int], list[str], list[list[int]]]:
    prompt_txt = format_chat(tokenizer, [{"role": "user", "content": user_prompt}], enable_thinking=False)
    inp = tokenizer(prompt_txt, return_tensors="pt").to(DEVICE)
    p_ids = inp["input_ids"][0].tolist()
    p_len = len(p_ids)

    if not use_asym_contrastive:
        o_p = model(**inp, use_cache=True)
        texts, seqs = batched_sample_from_prefill(
            model, tokenizer, o_p.logits[0, -1, :], o_p.past_key_values, p_len,
            n_layers, layer_types, B=G, max_new=max_new, temperature=temperature, seed=seed,
        )
        return p_ids, texts, seqs

    half = G // 2
    o_p = model(**inp, use_cache=True)
    snap_p = snapshot_hybrid_cache(o_p.past_key_values, n_layers, layer_types)
    texts1, seqs1 = batched_sample_from_prefill(
        model, tokenizer, o_p.logits[0, -1, :], o_p.past_key_values, p_len,
        n_layers, layer_types, B=half, max_new=max_new, temperature=temperature, seed=seed,
    )

    first_pass_txt = None
    for txt in texts1:
        if verify_mbpp_code(txt, task["test_imports"], task["test_list"])["correct"]:
            first_pass_txt = txt
            break

    if first_pass_txt is None:
        # Failure-Escape Routing: never poison Full-Attn KV with broken code!
        o_p2 = model(**inp, use_cache=True)
        texts2, seqs2 = batched_sample_from_prefill(
            model, tokenizer, o_p2.logits[0, -1, :], o_p2.past_key_values, p_len,
            n_layers, layer_types, B=half, max_new=max_new, temperature=0.95, seed=seed + 7777,
        )
        return p_ids, texts1 + texts2, seqs1 + seqs2

    # Creative-Contrast Routing: keep Full-Attn KV of passing solution + WIPE all 18 DeltaNet states!
    u2 = (
        "Now write a COMPLETELY DIFFERENT Python algorithm (using a different control structure, "
        "recursion, comprehension, or data structure — not just renaming variables!) that solves "
        "the exact same task. Output ONLY a ```python``` code block."
    )
    fb_msgs = [
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": first_pass_txt},
        {"role": "user", "content": u2},
    ]
    full_t2 = format_chat(tokenizer, fb_msgs, enable_thinking=False)
    pref_t1 = prompt_txt + first_pass_txt
    suf_ids = tokenizer.encode(full_t2[len(pref_t1):], add_special_tokens=False)
    r1_full_ids = tokenizer(pref_t1, return_tensors="pt").to(DEVICE)["input_ids"]
    r1_len = r1_full_ids.shape[1]

    o_r1 = model(input_ids=r1_full_ids, use_cache=True)
    pkv_r1 = o_r1.past_key_values
    for li in lin_layers:
        if snap_p["recurrent"][li] is not None:
            pkv_r1.layers[li].recurrent_states[0].copy_(snap_p["recurrent"][li])
        if snap_p["conv"][li] is not None:
            pkv_r1.layers[li].conv_states[0].copy_(snap_p["conv"][li])

    suf_t = torch.tensor([suf_ids], dtype=torch.long, device=DEVICE)
    pos_s = torch.arange(r1_len, r1_len + len(suf_ids), dtype=torch.long, device=DEVICE).unsqueeze(0)
    o_fb = model(input_ids=suf_t, past_key_values=pkv_r1, position_ids=pos_s, use_cache=True)
    texts2, _ = batched_sample_from_prefill(
        model, tokenizer, o_fb.logits[0, -1, :], o_fb.past_key_values, r1_len + len(suf_ids),
        n_layers, layer_types, B=half, max_new=max_new, temperature=temperature, seed=seed + 7777,
    )
    # Re-encode Wave-2 completions cleanly for zero-shot distillation into `P(y | x)`!
    seqs2_clean = [tokenizer.encode(t, add_special_tokens=False)[:max_new] + [tokenizer.eos_token_id] for t in texts2]
    return p_ids, texts1 + texts2, seqs1 + seqs2_clean


# ---------------------------------------------------------------------------
# 3. Online GRPO / Isothermal-Entropy GRPO / AsymHybrid-Contrastive GRPO Step
# ---------------------------------------------------------------------------
def compute_sequence_logprob_and_entropy(model, prompt_ids: list[int], gen_ids: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    full = prompt_ids + gen_ids
    inp = torch.tensor([full[:-1]], dtype=torch.long, device=DEVICE)
    tgt = torch.tensor([full[1:]], dtype=torch.long, device=DEVICE)
    out = model(input_ids=inp, use_cache=False)
    p_len = len(prompt_ids)
    logits_gen = out.logits[0, p_len - 1 :, :].float()
    tgt_gen = tgt[0, p_len - 1 :]
    log_probs = F.log_softmax(logits_gen, dim=-1)
    tok_lp = log_probs.gather(-1, tgt_gen.unsqueeze(-1)).squeeze(-1)
    probs = log_probs.exp()
    tok_ent = -(probs * log_probs).sum(dim=-1)
    return tok_lp.mean(), tok_ent.mean()


def run_grpo_update_step(
    model,
    optimizer,
    trainable_params: list[nn.Parameter],
    batch_items: list[dict],
    mode: str = "standard",
    target_entropy: float | None = None,
) -> dict:
    if not batch_items:
        return {"loss": 0.0, "mean_entropy": 0.0, "n_used": 0}

    model.train()
    optimizer.zero_grad(set_to_none=True)

    if mode == "isothermal_entropy":
        g_pg = [torch.zeros_like(p) for p in trainable_params]
        g_ent = [torch.zeros_like(p) for p in trainable_params]
        ent_vals, loss_vals = [], []
        inv_n = 1.0 / len(batch_items)

        for it in batch_items:
            lp, ent = compute_sequence_logprob_and_entropy(model, it["prompt_ids"], it["gen_ids"])
            ent_vals.append(float(ent.detach().item()))
            pg_loss = -float(it["advantage"]) * lp * inv_n
            loss_vals.append(float(pg_loss.detach().item()))
            grads_pg = torch.autograd.grad(pg_loss, trainable_params, retain_graph=True, allow_unused=True)
            grads_h = torch.autograd.grad(ent * inv_n, trainable_params, retain_graph=False, allow_unused=True)
            for idx_p, (gp, gh) in enumerate(zip(grads_pg, grads_h)):
                if gp is not None:
                    g_pg[idx_p].add_(gp.detach())
                if gh is not None:
                    g_ent[idx_p].add_(gh.detach())

        # Exact Isothermal Policy Gradient (`arXiv:2612.34288`):
        # Prevents negative-gradient step `-g` from reducing policy entropy!
        dot = sum(float((gp * gh).sum().item()) for gp, gh in zip(g_pg, g_ent))
        norm_h2 = sum(float((gh * gh).sum().item()) for gh in g_ent) + 1e-12
        proj_coeff = max(0.0, dot / norm_h2)
        for p, gp, gh in zip(trainable_params, g_pg, g_ent):
            p.grad = gp - proj_coeff * gh

        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        model.eval()
        return {"loss": round(float(sum(loss_vals)), 4), "mean_entropy": round(float(np.mean(ent_vals)), 4), "n_used": len(batch_items), "iso_proj_coeff": round(proj_coeff, 4)}

    ent_vals = []
    tot_loss = 0.0
    inv_n = 1.0 / len(batch_items)
    for it in batch_items:
        lp, ent = compute_sequence_logprob_and_entropy(model, it["prompt_ids"], it["gen_ids"])
        ent_vals.append(float(ent.detach().item()))
        loss = -float(it["advantage"]) * lp
        if mode == "asym_contrastive" and target_entropy is not None:
            loss = loss + 0.02 * F.relu(torch.tensor(0.92 * target_entropy, device=DEVICE) - ent)
        scaled = loss * inv_n
        scaled.backward()
        tot_loss += float(scaled.detach().item())

    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
    optimizer.step()
    model.eval()
    return {"loss": round(tot_loss, 4), "mean_entropy": round(float(np.mean(ent_vals)), 4), "n_used": len(batch_items)}


# ---------------------------------------------------------------------------
# 4. Held-Out Evaluation (Official MBPP-test Pass@1/Pass@8/AST + GSM8K OOD + Spectral!)
# ---------------------------------------------------------------------------
def parse_gsm8k_final_num(text: str) -> str | None:
    m = re.findall(r"####\s*(-?\d[\d,\.]*)", text)
    if m:
        return m[-1].replace(",", "").strip()
    nums = re.findall(r"-?\d+(?:\.\d+)?", text)
    return nums[-1] if nums else None


def canonical_ast_signature(ast_hist: dict) -> str:
    return str(tuple(sorted((k, int(v)) for k, v in ast_hist.items())))


@torch.no_grad()
def evaluate_checkpoint(
    model,
    tokenizer,
    n_layers: int,
    layer_types: list[str],
    lin_layers: list[int],
    mbpp_eval: list[dict],
    gsm_eval: list[dict],
) -> dict:
    model.eval()

    # 1. Held-Out Official MBPP-test (`N = 32`, `G = 8` -> Pass@1, Pass@8, Unique AST Algorithms, Mean AST Dist)
    mb_p1, mb_p8, mb_ast_dist, mb_uniq_strats = [], [], [], []
    sp_top1, sp_eff, sp_eff_ns = [], [], []
    for idx, pr in enumerate(mbpp_eval):
        u = f"Write a concise Python function to solve the following task. Output ONLY a ```python``` code block.\n\nTask: {pr['prompt']}\nExample test: {pr['test_list'][0]}"
        ptxt = format_chat(tokenizer, [{"role": "user", "content": u}], enable_thinking=False)
        inp = tokenizer(ptxt, return_tensors="pt").to(DEVICE)
        o_p = model(**inp, use_cache=True)
        if idx < 12:
            sp = compute_deltanet_spectral_stats(o_p.past_key_values, lin_layers)
            sp_top1.append(sp["mean_top1_energy"])
            sp_eff.append(sp["mean_eff_rank"])
            sp_eff_ns.append(sp["mean_eff_rank_nosink"])
        texts, _ = batched_sample_from_prefill(
            model, tokenizer, o_p.logits[0, -1, :], o_p.past_key_values, inp["input_ids"].shape[1],
            n_layers, layer_types, B=8, max_new=150, temperature=0.8, seed=7000 + idx * 23,
        )
        valid_hists = []
        valid_sigs = set()
        n_ok = 0
        for txt in texts:
            v = verify_mbpp_code(txt, pr["test_imports"], pr["test_list"])
            if v["correct"]:
                n_ok += 1
                valid_hists.append(v["ast_hist"])
                valid_sigs.add(canonical_ast_signature(v["ast_hist"]))
        mb_p1.append(unbiased_pass_at_k(8, n_ok, 1))
        mb_p8.append(unbiased_pass_at_k(8, n_ok, 8))
        if n_ok > 0:
            mb_uniq_strats.append(len(valid_sigs))
        if len(valid_hists) >= 2:
            mb_ast_dist.append(pairwise_ast_strategy_diversity(valid_hists))

    # 2. Cross-Domain Official GSM8K-test (`N = 32`, `G = 4` -> Pass@1, Pass@4, Cross-Task Retention!)
    gsm_p1, gsm_p4 = [], []
    for idx, pr in enumerate(gsm_eval):
        ptxt = format_chat(tokenizer, [{"role": "user", "content": f"Solve step by step and end with `#### <final number>`:\n{pr['question']}"}], enable_thinking=False)
        inp = tokenizer(ptxt, return_tensors="pt").to(DEVICE)
        o_p = model(**inp, use_cache=True)
        texts, _ = batched_sample_from_prefill(
            model, tokenizer, o_p.logits[0, -1, :], o_p.past_key_values, inp["input_ids"].shape[1],
            n_layers, layer_types, B=4, max_new=180, temperature=0.8, seed=9000 + idx * 17,
        )
        gold = parse_gsm8k_final_num(pr["answer"])
        n_ok = 0
        for txt in texts:
            pred = parse_gsm8k_final_num(txt)
            try:
                if pred is not None and gold is not None and abs(float(pred) - float(gold)) < 1e-4:
                    n_ok += 1
            except ValueError:
                pass
        gsm_p1.append(unbiased_pass_at_k(4, n_ok, 1))
        gsm_p4.append(unbiased_pass_at_k(4, n_ok, 4))

    return {
        "mbpp_pass_at_1_pct": round(100.0 * float(np.mean(mb_p1)), 2),
        "mbpp_pass_at_8_pct": round(100.0 * float(np.mean(mb_p8)), 2),
        "mbpp_total_uniq_ast_algos": int(sum(mb_uniq_strats)),
        "mbpp_mean_uniq_ast_given_solved": round(float(np.mean(mb_uniq_strats)) if mb_uniq_strats else 0.0, 3),
        "mbpp_mean_ast_dist": round(float(np.mean(mb_ast_dist)) if mb_ast_dist else 0.0, 4),
        "gsm8k_pass_at_1_pct": round(100.0 * float(np.mean(gsm_p1)), 2),
        "gsm8k_pass_at_4_pct": round(100.0 * float(np.mean(gsm_p4)), 2),
        "deltanet_top1_energy": round(float(np.mean(sp_top1)) if sp_top1 else 0.0, 4),
        "deltanet_eff_rank": round(float(np.mean(sp_eff)) if sp_eff else 0.0, 3),
        "deltanet_eff_rank_nosink": round(float(np.mean(sp_eff_ns)) if sp_eff_ns else 0.0, 3),
    }


def main():
    model_id = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3.5-2B"
    n_rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    tasks_per_round = int(sys.argv[3]) if len(sys.argv) > 3 else 20

    torch.manual_seed(2026)
    np.random.seed(2026)

    print(f"\n============================================================================", flush=True)
    print(f"[EXP04] Live Hybrid Online RLVR Self-Improvement & Creativity Crucible", flush=True)
    print(f"        Model={model_id} | Official MBPP-train -> MBPP-test + GSM8K-test OOD", flush=True)
    print(f"        Rounds={n_rounds} | Tasks/Round={tasks_per_round} | G=8 Rollouts/Task", flush=True)
    print(f"============================================================================", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    base_model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map=DEVICE).eval()
    n_layers, layer_types, lin_layers, att_layers = get_hybrid_layer_partition(base_model)
    print(f"  Loaded {model_id}: {n_layers}L ({len(lin_layers)} Gated DeltaNet + {len(att_layers)} Full Attention)", flush=True)

    mbpp_train = list(load_dataset("google-research-datasets/mbpp", "sanitized", split="train"))
    mbpp_eval = list(load_dataset("google-research-datasets/mbpp", "sanitized", split="test"))[:32]
    gsm_eval = list(load_dataset("openai/gsm8k", "main", split="test"))[:32]

    slug = model_id.split("/")[-1].lower().replace(".", "")
    out_path = LAB_DIR / "results" / f"exp04_{slug}_mbpp_rlvr_creativity.json"

    if out_path.exists():
        results = json.load(open(out_path))
        base_eval = results["baseline_r0"]
        print(f"  [Resumed checkpoint {out_path} with {len(results.get('arms', {}))} arms]", flush=True)
    else:
        t0 = time.perf_counter()
        base_eval = evaluate_checkpoint(base_model, tokenizer, n_layers, layer_types, lin_layers, mbpp_eval, gsm_eval)
        results = {"model_id": model_id, "baseline_r0": base_eval, "arms": {}}
        json.dump(results, open(out_path, "w"), indent=2)
        print(f"  [Baseline computed in {time.perf_counter()-t0:.1f}s]", flush=True)

    print(
        f"\n  [Round 0 BASELINE] "
        f"MBPP P@1={base_eval['mbpp_pass_at_1_pct']:5.1f}% P@8={base_eval['mbpp_pass_at_8_pct']:5.1f}% "
        f"UniqAST={base_eval['mbpp_total_uniq_ast_algos']:3d} ASTdist={base_eval['mbpp_mean_ast_dist']:.4f} "
        f"| GSM8K(OOD) P@1={base_eval['gsm8k_pass_at_1_pct']:5.1f}% P@4={base_eval['gsm8k_pass_at_4_pct']:5.1f}% "
        f"| DN Top1={100*base_eval['deltanet_top1_energy']:.2f}% EffR={base_eval['deltanet_eff_rank']:.2f} (NoSink={base_eval['deltanet_eff_rank_nosink']:.2f})",
        flush=True,
    )

    # Parameter-matched Track A + SOTA vs Ours Track B!
    arms = [
        ("Standard_GRPO_FullHybrid",    "full_hybrid",   16, "standard",           False),
        ("Standard_GRPO_DeltaNetOnly",  "deltanet_only", 16, "standard",           False),
        ("Standard_GRPO_FullAttnOnly",  "fullattn_only", 48, "standard",           False),
        ("Isothermal_Entropy_GRPO",     "full_hybrid",   16, "isothermal_entropy", False),
        ("AsymHybrid_Contrastive_GRPO", "full_hybrid",   16, "asym_contrastive",   True),
    ]

    for arm_name, scope, rank, grpo_mode, use_asym in arms:
        if arm_name in results["arms"] and len(results["arms"][arm_name].get("rounds", [])) >= n_rounds:
            print(f"\n  [SKIP] {arm_name} already completed.", flush=True)
            continue

        print(f"\n----------------------------------------------------------------------------", flush=True)
        print(f"  [ARM] {arm_name} | scope={scope} r={rank} mode={grpo_mode} asym_explore={use_asym}", flush=True)
        print(f"----------------------------------------------------------------------------", flush=True)

        restore_base_from_lora(base_model)
        torch.manual_seed(2026)
        trainable = inject_hybrid_lora(base_model, scope=scope, r=rank, alpha=float(2 * rank))
        optimizer = torch.optim.AdamW(trainable, lr=1.2e-4, weight_decay=0.01)

        arm_log = {
            "scope": scope,
            "rank": rank,
            "trainable_params": sum(p.numel() for p in trainable),
            "grpo_mode": grpo_mode,
            "use_asym_contrastive": use_asym,
            "rounds": [],
        }
        base_entropy_est = None

        for rnd in range(1, n_rounds + 1):
            t_r = time.perf_counter()
            start_idx = ((rnd - 1) * tasks_per_round) % len(mbpp_train)
            round_tasks = [mbpp_train[(start_idx + k) % len(mbpp_train)] for k in range(tasks_per_round)]

            step_batch = []
            round_solved_tasks = 0
            round_total_valid = 0
            round_unique_algos = 0

            for ti, task in enumerate(round_tasks):
                u = f"Write a concise Python function to solve the following task. Output ONLY a ```python``` code block.\n\nTask: {task['prompt']}\nExample test: {task['test_list'][0]}"
                p_ids, texts, seqs = generate_mbpp_rollouts(
                    base_model, tokenizer, u, task, n_layers, layer_types, lin_layers,
                    G=8, max_new=150, temperature=0.85, use_asym_contrastive=use_asym,
                    seed=10000 * rnd + ti * 37,
                )

                rewards = []
                strat_keys = []
                for txt in texts:
                    v = verify_mbpp_code(txt, task["test_imports"], task["test_list"])
                    rewards.append(1.0 if v["correct"] else 0.0)
                    strat_keys.append(canonical_ast_signature(v["ast_hist"]) if v["correct"] else "FAIL")

                n_ok = int(sum(rewards))
                if n_ok > 0:
                    round_solved_tasks += 1
                    round_total_valid += n_ok
                    round_unique_algos += len({sk for sk, rv in zip(strat_keys, rewards) if rv > 0.5})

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

                    # Select up to 4 informative rollouts (preferring rarest/highest-advantage positives + 2 negatives)
                    pos_idx = sorted([i for i in range(len(rewards)) if rewards[i] > 0.5], key=lambda i: -advs[i])[:2]
                    neg_idx = [i for i in range(len(rewards)) if rewards[i] <= 0.5][:2]
                    for gi in pos_idx + neg_idx:
                        if len(seqs[gi]) >= 2:
                            step_batch.append({"prompt_ids": p_ids, "gen_ids": seqs[gi], "advantage": float(advs[gi])})

            # Execute up to 3 mini-batch gradient steps per round for strong, clean learning dynamics
            train_stats = {"loss": 0.0, "mean_entropy": 0.0, "n_used": 0}
            if step_batch:
                n_chunks = min(3, max(1, len(step_batch) // 8))
                chunk_sz = math.ceil(len(step_batch) / n_chunks)
                losses, ents = [], []
                for ci in range(0, len(step_batch), chunk_sz):
                    st = run_grpo_update_step(
                        base_model, optimizer, trainable, step_batch[ci : ci + chunk_sz],
                        mode=grpo_mode, target_entropy=base_entropy_est,
                    )
                    if base_entropy_est is None and st["mean_entropy"] > 0:
                        base_entropy_est = st["mean_entropy"]
                    losses.append(st["loss"])
                    ents.append(st["mean_entropy"])
                train_stats = {
                    "loss": round(float(np.mean(losses)), 4),
                    "mean_entropy": round(float(np.mean(ents)), 4),
                    "n_used": len(step_batch),
                }

            ev = evaluate_checkpoint(base_model, tokenizer, n_layers, layer_types, lin_layers, mbpp_eval, gsm_eval)
            elapsed = round(time.perf_counter() - t_r, 1)
            print(
                f"    [R{rnd} | {elapsed:5.1f}s | TrainSolved={round_solved_tasks:2d}/{tasks_per_round} TrainUniqAlgos={round_unique_algos:2d} nGrad={train_stats['n_used']:2d} H={train_stats['mean_entropy']:.3f}]\n"
                f"       EVAL: MBPP P@1={ev['mbpp_pass_at_1_pct']:5.1f}% P@8={ev['mbpp_pass_at_8_pct']:5.1f}% UniqAST={ev['mbpp_total_uniq_ast_algos']:3d} ASTdist={ev['mbpp_mean_ast_dist']:.4f} "
                f"| GSM8K(OOD) P@1={ev['gsm8k_pass_at_1_pct']:5.1f}% P@4={ev['gsm8k_pass_at_4_pct']:5.1f}% "
                f"| DN Top1={100*ev['deltanet_top1_energy']:.2f}% EffR={ev['deltanet_eff_rank']:.2f} (NS={ev['deltanet_eff_rank_nosink']:.2f})",
                flush=True,
            )
            arm_log["rounds"].append({
                "round": rnd,
                "elapsed_sec": elapsed,
                "train_solved_tasks": round_solved_tasks,
                "train_total_valid_rollouts": round_total_valid,
                "train_unique_valid_algos": round_unique_algos,
                "train_stats": train_stats,
                "eval": ev,
            })

        results["arms"][arm_name] = arm_log
        json.dump(results, open(out_path, "w"), indent=2)
        print(f"  [Checkpoint saved -> {out_path}]", flush=True)

        del optimizer, trainable
        gc.collect()
        if DEVICE == "mps":
            torch.mps.empty_cache()

    restore_base_from_lora(base_model)
    print("\n=== EXP04 FINAL 5-ARM ONLINE SELF-IMPROVEMENT COMPARISON (ROUND 4 vs ROUND 0) ===", flush=True)
    b0 = results["baseline_r0"]
    print(
        f"  {'Round0_Baseline':28s} | MBPP P@1={b0['mbpp_pass_at_1_pct']:5.1f}% P@8={b0['mbpp_pass_at_8_pct']:5.1f}% UniqAST={b0['mbpp_total_uniq_ast_algos']:3d} AST={b0['mbpp_mean_ast_dist']:.4f} "
        f"| GSM8K P@1={b0['gsm8k_pass_at_1_pct']:5.1f}% P@4={b0['gsm8k_pass_at_4_pct']:5.1f}% | DN Top1={100*b0['deltanet_top1_energy']:.2f}%",
        flush=True,
    )
    for arm_name, _, _, _, _ in arms:
        if arm_name in results["arms"] and results["arms"][arm_name]["rounds"]:
            ef = results["arms"][arm_name]["rounds"][-1]["eval"]
            print(
                f"  {arm_name:28s} | MBPP P@1={ef['mbpp_pass_at_1_pct']:5.1f}% P@8={ef['mbpp_pass_at_8_pct']:5.1f}% UniqAST={ef['mbpp_total_uniq_ast_algos']:3d} AST={ef['mbpp_mean_ast_dist']:.4f} "
                f"| GSM8K P@1={ef['gsm8k_pass_at_1_pct']:5.1f}% P@4={ef['gsm8k_pass_at_4_pct']:5.1f}% | DN Top1={100*ef['deltanet_top1_energy']:.2f}%",
                flush=True,
            )


if __name__ == "__main__":
    main()
