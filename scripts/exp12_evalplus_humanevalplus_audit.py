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
exp12_evalplus_humanevalplus_audit.py
=====================================
Anti-Reward-Hacking & Strict-Edge-Case Robustness Audit on `evalplus/humanevalplus`
(ALL 164 UNSEEN official HumanEval+ tasks with ~80x stricter adversarial test suites!)
using the already-trained R=8 LoRA checkpoints from `exp08` and `exp10` on `Qwen/Qwen3.5-2B`.

Evaluates at exact matched G=4, seed=9999:
  1. `Round0_Baseline`
  2. `Standard_GRPO_FullHybrid`     (exp08 checkpoint, 6.19M)
  3. `Standard_GRPO_FullAttnOnly`   (exp08 checkpoint, 4.42M)
  4. `AsymHybrid_FullAttnOnly_Full` (exp08 checkpoint, 4.42M)
  5. `AsymHybrid_FullHybrid_Full`   (exp10 checkpoint, 6.19M)

Verifies every generated program against BOTH standard HumanEval tests AND HumanEval+
adversarial tests, reporting Pass@1, Pass@4, Unique Valid AST Algos, retention ratio
(HumanEval+ / HumanEval), and exact paired Wilcoxon/McNemar significance tests!
"""

from __future__ import annotations

import gc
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
sys.path.insert(0, str(LAB_DIR / "scripts"))

import exp04_hybrid_rlvr_creativity_self_improvement as e4
import exp08_r8_ablation_humaneval_mbpp257 as e8
from deltanet_state_surgery import get_hybrid_layer_partition
from humaneval_verifier import verify_humaneval_code
from verifiers_and_diversity import pairwise_ast_strategy_diversity

DEVICE = e4.DEVICE
CKPT_DIR = LAB_DIR / "results" / "checkpoints"


@torch.no_grad()
def eval_humaneval_plus(
    model,
    tokenizer,
    n_layers: int,
    layer_types: list[str],
    he_base: list[dict],
    he_plus: list[dict],
    G: int = 4,
    seed: int = 9999,
) -> dict:
    model.eval()
    base_map = {x["task_id"]: x for x in he_base}
    items_plus, items_base = [], []
    t0 = time.perf_counter()

    for idx, pr_p in enumerate(he_plus):
        tid = pr_p["task_id"]
        pr_b = base_map[tid]
        u = (
            "Complete the following Python function accurately. "
            "Output ONLY a ```python``` code block containing the complete function.\n\n"
            f"```python\n{pr_p['prompt']}\n```"
        )
        p_txt = e4.format_chat(tokenizer, [{"role": "user", "content": u}], enable_thinking=False)
        inp = tokenizer(p_txt, return_tensors="pt").to(DEVICE)
        p_len = inp["input_ids"].shape[1]
        o = model(**inp, use_cache=True)
        texts, _ = e4.batched_sample_from_prefill(
            model, tokenizer, o.logits[0, -1, :], o.past_key_values, p_len,
            n_layers, layer_types, B=G, max_new=170, temperature=0.8, seed=seed + idx * 53,
        )

        n_ok_p, n_ok_b = 0, 0
        hists_p, sigs_p = [], set()
        hists_b, sigs_b = [], set()
        for txt in texts:
            vb = verify_humaneval_code(txt, pr_b["prompt"], pr_b["test"], pr_b["entry_point"], timeout_s=3.0)
            if vb["correct"]:
                n_ok_b += 1
                hists_b.append(vb["ast_hist"])
                sigs_b.add(e4.canonical_ast_signature(vb["ast_hist"]))
                # Only run heavy 80x HumanEval+ suite when base passes (strict superset of tests!)
                vp = verify_humaneval_code(txt, pr_p["prompt"], pr_p["test"], pr_p["entry_point"], timeout_s=6.0)
                if vp["correct"]:
                    n_ok_p += 1
                    hists_p.append(vp["ast_hist"])
                    sigs_p.add(e4.canonical_ast_signature(vp["ast_hist"]))

        items_base.append({
            "task_id": tid,
            "n_ok": n_ok_b,
            "p1": e4.unbiased_pass_at_k(G, n_ok_b, 1),
            "p4": e4.unbiased_pass_at_k(G, n_ok_b, min(4, G)),
            "uniq_ast": len(sigs_b),
            "ast_dist": pairwise_ast_strategy_diversity(hists_b) if len(hists_b) >= 2 else 0.0,
        })
        items_plus.append({
            "task_id": tid,
            "n_ok": n_ok_p,
            "p1": e4.unbiased_pass_at_k(G, n_ok_p, 1),
            "p4": e4.unbiased_pass_at_k(G, n_ok_p, min(4, G)),
            "uniq_ast": len(sigs_p),
            "ast_dist": pairwise_ast_strategy_diversity(hists_p) if len(hists_p) >= 2 else 0.0,
        })

    def summarize(items):
        return {
            "n": len(items),
            "p1_pct": round(100.0 * float(np.mean([x["p1"] for x in items])), 2),
            "p4_pct": round(100.0 * float(np.mean([x["p4"] for x in items])), 2),
            "total_uniq_ast": int(sum(x["uniq_ast"] for x in items)),
            "mean_ast_dist": round(float(np.mean([x["ast_dist"] for x in items])), 4),
        }

    sb, sp = summarize(items_base), summarize(items_plus)
    return {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "humaneval_base": {"summary": sb, "items": items_base},
        "humaneval_plus": {"summary": sp, "items": items_plus},
        "plus_retention_p1": round(sp["p1_pct"] / max(1e-6, sb["p1_pct"]), 4),
        "plus_retention_p4": round(sp["p4_pct"] / max(1e-6, sb["p4_pct"]), 4),
    }


def main():
    model_id = "Qwen/Qwen3.5-2B"
    print("\n============================================================================", flush=True)
    print("[EXP12] Anti-Reward-Hacking Audit: EvalPlus HumanEval+ (ALL 164 Tasks, 80x Tests)", flush=True)
    print("============================================================================", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map=DEVICE).eval()
    n_layers, layer_types, _, _ = get_hybrid_layer_partition(model)

    he_base = list(load_dataset("openai/openai_humaneval", split="test"))
    he_plus = list(load_dataset("evalplus/humanevalplus", split="test"))

    specs = [
        ("Round0_Baseline",              None,            0,  None),
        ("Standard_GRPO_FullHybrid",     "full_hybrid",   16, CKPT_DIR / "exp08_qwen35-2b_Standard_GRPO_FullHybrid_r8.pt"),
        ("Standard_GRPO_FullAttnOnly",   "fullattn_only", 48, CKPT_DIR / "exp08_qwen35-2b_Standard_GRPO_FullAttnOnly_r8.pt"),
        ("AsymHybrid_FullAttnOnly_Full", "fullattn_only", 48, CKPT_DIR / "exp08_qwen35-2b_AsymHybrid_FullAttnOnly_Full_r8.pt"),
        ("AsymHybrid_FullHybrid_Full",   "full_hybrid",   16, CKPT_DIR / "exp10_qwen35-2b_AsymHybrid_FullHybrid_Full_r8.pt"),
    ]

    out_path = LAB_DIR / "results" / "exp12_evalplus_humanevalplus_audit.json"
    results = json.load(open(out_path)) if out_path.exists() else {"model_id": model_id, "arms": {}, "paired_plus": {}}

    for name, scope, rank, ckpt in specs:
        if name in results["arms"]:
            print(f"  [SKIP] {name} already evaluated.", flush=True)
            continue
        e4.restore_base_from_lora(model)
        if ckpt is not None:
            e4.inject_hybrid_lora(model, scope=scope, r=rank, alpha=float(2 * rank))
            sd = torch.load(ckpt, map_location=DEVICE)
            _, unexpected = model.load_state_dict(sd, strict=False)
            assert not unexpected, f"Unexpected keys in {ckpt}: {unexpected}"

        ev = eval_humaneval_plus(model, tokenizer, n_layers, layer_types, he_base, he_plus, G=4, seed=9999)
        results["arms"][name] = ev
        json.dump(results, open(out_path, "w"), indent=2)
        sb, sp = ev["humaneval_base"]["summary"], ev["humaneval_plus"]["summary"]
        print(
            f"  [{name:30s} | {ev['elapsed_sec']:5.1f}s] "
            f"HE_Base: {sb['p1_pct']:5.1f}/{sb['p4_pct']:5.1f} (Alg={sb['total_uniq_ast']:3d}) | "
            f"HE_PLUS: {sp['p1_pct']:5.1f}/{sp['p4_pct']:5.1f} (Alg={sp['total_uniq_ast']:3d}) | "
            f"Ret={100*ev['plus_retention_p1']:.1f}%",
            flush=True,
        )
        gc.collect()
        if DEVICE == "mps":
            torch.mps.empty_cache()

    e4.restore_base_from_lora(model)
    paired = {}
    for tgt in ("AsymHybrid_FullHybrid_Full", "AsymHybrid_FullAttnOnly_Full"):
        for base in ("Round0_Baseline", "Standard_GRPO_FullHybrid", "Standard_GRPO_FullAttnOnly", "AsymHybrid_FullAttnOnly_Full"):
            if tgt == base:
                continue
            paired[f"{tgt}_vs_{base}"] = e8.paired_compare(
                results["arms"][tgt]["humaneval_plus"]["items"],
                results["arms"][base]["humaneval_plus"]["items"],
                "p4",
            )
    results["paired_plus"] = paired
    json.dump(results, open(out_path, "w"), indent=2)

    print("\n=== EXP12 EVALPLUS HUMANEVAL+ (80x STRICTER TESTS) PAIRED SIGNIFICANCE ===", flush=True)
    for k, v in paired.items():
        print(f"  {k:62s} | {v}", flush=True)
    print(f"\n[EXP12 COMPLETE -> {out_path}]", flush=True)


if __name__ == "__main__":
    main()
