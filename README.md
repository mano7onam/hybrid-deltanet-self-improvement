# Memory Routing in Hybrid DeltaNet--Attention Models: Rank-1 Sinks, Copy-Traps, and Teacher-Free Online RLVR

*Andrey Matveev (`andrey.matveev.mano@gmail.com`), Independent Researcher*  
[Preprint PDF](paper/preprint.pdf) · [Homepage](https://mano7onam.github.io/)

![R=8 Ablation & FullHybrid Test](figures/fig8_exp08_r8_2x2_ablation_421tasks.png)

## Overview
Thirteen controlled experiments (`exp00`–`exp12`) across three 3:1 hybrid architectures (`Qwen/Qwen3.5-0.8B`, `2B`, `4B`: 75% Gated DeltaNet + 25% Full Attention), official public benchmarks (`MBPP-sanitized` all 257 test tasks, unseen `HumanEval` all 164 tasks, `EvalPlus HumanEval+` 80x stricter edge-case tests, and `GSM8K`), and >33,000 sandboxed executions with zero gold labels and zero LLM judges. All reported p-values are exact two-sided paired Wilcoxon signed-rank and McNemar binomial tests.

### Key Empirical Findings
1. **Zero-BOS DeltaNet Rank-1 Sink (`exp01`, `exp03`, `exp06`):** 85.1%–88.7% of Frobenius energy in every `128x128` Gated DeltaNet matrix concentrates in a single domain-invariant rank-1 mode (Layer 0: 98.1%–99.8%), appearing at `t=1` even without BOS tokens across 8/8 distinct opening words (`|cos(v1)| = 0.897–0.965`) via a `1.8x` first-token write-gate impulse (`beta_0 ≈ 0.84` vs `0.47`) retained to `L=2,048`. Under sliding-window KV eviction (`W=12`), removing Mode 1 increases GSM8K perplexity by `+55.4%` (`0.8B`) and `+81.7%` (`2B`), while transplanting Mode 1 from an unrelated haiku recovers 92%–95% of that increase (`+4.2% / +4.4%`) and reveals a short-context Full-Attention bypass at `4B` (`-3.4% -> +10.2%`).
2. **Failure Copy-Trap and Token-Matched Repair Audit (`exp02`, `exp07`, `exp10b`):** Keeping Full-Attention KV while clearing DeltaNet (`Wipe_DeltaNet_Only`, `T=0`) gives the highest deterministic novel-algorithm rate (`45.7%`, `p=0.0213` vs norm-matched noise). After a failed attempt (`N=87` failures across `2B` and `4B`), standard retry locks both scales into a 98% syntactic copy-trap (`AST_Escape = 0.020–0.023`). Distilling a one-sentence code-free diagnosis before clearing the broken code (`SelfDiagnose_Then_CleanReset`, `B=4`) uses 12.3% fewer generated tokens than five-rollout standard retry (`564.5` vs `643.7`) while improving pooled `Repair@1` from `9.20%` to `16.09%` (`p=0.0193`; vs matched `B=4`: `Repair@1 p=0.0226`, `Repair@4 27.59%` vs `17.24%`, `13–4`, `p=0.0490`).
3. **Teacher-Free Online RLVR (`exp04`, `exp05`, `exp08`, `exp10`, `exp12`):** On `Qwen3.5-2B` (`R=8`, all 421 official coding tasks), `AsymHybrid_FullHybrid_Full` ranks highest on every coding metric (`52.1%` MBPP-257 `P@1`, `26.8% / 39.6%` unseen HumanEval-164, `42.3% / 56.5%` combined 421-task accuracy, `449` unique verified AST algorithms; vs matched `Standard_GRPO_FullHybrid` `p=0.0043`, algorithms `p=1e-5`), persists under `EvalPlus HumanEval+` (`29.3% / 45.1%`, `94.6%` retention, `p=0.0034` vs `Standard_GRPO_FullAttnOnly`), and produces the largest DeltaNet sink reduction (`83.76% -> 82.69%`, `EffRank 8.29 -> 8.70`).
4. **Two-Seed Replication and Scope Behavior on `Qwen3.5-4B` (`exp09`, `exp11`):** Pooled across two independent seeds (`288` coding + `88` GSM8K evaluations), `AsymHybrid_FullAttnOnly_4B` yields `1.85x` more non-zero gradient trajectories (`253` vs `137`) and significantly outperforms `Standard_GRPO` on all 288 coding tasks (`61.5%` vs `58.7%`, `p=0.0168`) and unseen HumanEval (`49.5%` vs `46.0%`, `p=0.0097`), while improving OOD GSM8K over baseline (`11.7%` vs `8.2%`, `p=0.0078`). Updating all 24 DeltaNet layers at `4B` degrades OOD transfer (`40.6%` vs `47.8%`, `p=0.0186`), consistent with the `4B` Full-Attention bypass.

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

## Notes
- Literature verification used the public [arXiv API](https://info.arxiv.org/help/api/index.html).
- Raw per-task execution logs for all thirteen experiments are stored under `results/`.
