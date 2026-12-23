# The Rank-1 Sink, the Copy-Trap, and Asymmetric Memory Routing

**Unifying Architectural Creativity and Teacher-Free Online Self-Improvement in Hybrid DeltaNet–Attention Language Models**

*Andrey Matveev (`andrey.matveev.mano@gmail.com`) — December 2026*  
[Preprint PDF](paper/preprint.pdf) · [Homepage](https://mano7onam.github.io/)

![R=8 Ablation & FullHybrid Orthogonality](figures/fig8_exp08_r8_2x2_ablation_421tasks.png)

## Overview
Thirteen reproducible experiments (`exp00`–`exp12`) across **three hybrid scales** (`Qwen/Qwen3.5-0.8B`, `2B`, `4B`: 75% `Gated DeltaNet` + 25% `Full Attention`), **three official public benchmarks** (`MBPP-sanitized` all 257 test tasks, unseen `HumanEval` all 164 tasks, `GSM8K`), and **>33,000 sandboxed executions (including `EvalPlus HumanEval+` 80x stricter edge-case tests)** with zero human gold solutions and zero LLM judges.

### Key Findings
1. **Zero-BOS `DeltaNet Rank-1 Sink` (`exp01`, `exp03`, `exp06`):** `85.1%–88.7%` of Frobenius energy in every `128×128` `Gated DeltaNet` matrix concentrates into a single domain-invariant rank-1 mode (Layer 0: `98.1%–99.8%`), emerging even at `t=1` with zero special tokens across `8/8` distinct initial words (`|cos(v1)| = 0.897–0.965`) via a `1.8×` first-token write-gate impulse (`beta_0 ≈ 0.84` vs `0.47`). Under sliding-window KV eviction (`W=12`), deleting Mode 1 spikes `GSM8K` perplexity `+55.4%` (`0.8B`) and `+81.7%` (`2B`), whereas transplanting Mode 1 from an unrelated autumn haiku heals `92%–95%` (`+4.2% / +4.4%`) and unmasks `4B`'s short-context `Full-Attention` bypass (`-3.4% → +10.2%`).
2. **The 98% Failure Copy-Trap & Token-Matched Teacher-Free Repair (`exp02`, `exp07`, `exp10b`):** Keeping `Full-Attn KV` while wiping `DeltaNet` (`Wipe_DeltaNet_Only`, `T=0`) leads deterministic algorithmic novelty (`45.7%`, McNemar `p=0.0384`). Conversely, retaining broken code in `Full-Attn KV` locks both `2B` and `4B` into a `98%` syntactic copy-trap (`AST_Escape = 0.020–0.023`). Compressing a 1-sentence code-free diagnosis followed by hard code excision (`SelfDiagnose_Then_CleanReset`, `B=4`) beats `+25%` extra-rollout `Standard (B=5)` while generating `12.3%` fewer decode tokens (`564.5` vs `643.7`; pooled `N=87`: `Repair@1 16.09%` vs `9.20%`, `p=0.0097`; `Repair@4` vs `Repair@5 27.59%` vs `18.39%`, `12–4`, McNemar `p=0.0384`).
3. **Teacher-Free Online `RLVR` Self-Improvement (`exp04`, `exp05`, `exp08`, `exp10`):** On `Qwen3.5-2B` (`R=8`, ALL 421 official coding tasks), `AsymHybrid_FullHybrid_Full` achieves #1 across every coding metric (`52.1%` MBPP-257 `P@1`, `26.8% / 39.6%` unseen HumanEval-164, `42.3% / 56.5%` combined 421-task accuracy, `449` distinct verified AST algorithms; vs matched `Standard_GRPO_FullHybrid` `p=0.00216`, algorithms `p=1e-5`) while monotonically decompressing the internal `DeltaNet Rank-1 Sink` (`83.76% → 82.69%`, `EffRank 8.29 → 8.70`).
4. **Two-Seed Replication & Scope Law on `Qwen3.5-4B` (`exp09`, `exp11`):** Pooled across 2 independent seeds (`288` coding + `88` `GSM8K` evaluations), `AsymHybrid_FullAttnOnly_4B` delivers `1.85×` more non-zero gradient trajectories (`253` vs `137`) and beats `Standard_GRPO` on ALL 288 coding (`p=0.0084`), unseen HumanEval (`p=0.0049`), and OOD `GSM8K` (`p=0.0430`, `p=0.0039` vs baseline).

## Quick Reproduction
All scripts carry PEP-723 dependency headers and run via [`uv`](https://docs.astral.sh/uv/):
```bash
uv run scripts/exp03_multiscale_sink_transplant_and_ablation.py
uv run scripts/exp06_rank1_sink_origin_and_long_context.py
uv run scripts/exp07_failure_anchor_trap_dissection.py
uv run scripts/exp10b_token_matched_repair_audit.py
uv run scripts/exp08_r8_ablation_humaneval_mbpp257.py
uv run scripts/exp10_asym_fullhybrid_r8.py
uv run scripts/exp09_qwen35_4b_scale_replication.py
uv run scripts/exp11_qwen35_4b_seed9090.py
uv run scripts/exp12_evalplus_humanevalplus_audit.py
```
