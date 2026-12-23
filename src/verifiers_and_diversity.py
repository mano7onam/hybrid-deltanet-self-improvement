"""
verifiers_and_diversity.py — Deterministic Verifiers & True Strategy-Level Diversity Metrics
============================================================================================
Provides zero-LLM-judge, 100% objective executable verifiers and structural strategy
fingerprints (beyond surface wording!) across three standard reasoning/coding domains:
  1. Countdown Combinatorial Search (exact AST arithmetic verification + canonical tree hash)
  2. MBPP Executable Python Coding (sandboxed subprocess unit-test execution + normalized AST strategy distance)
  3. GSM8K / MATH Numerical Reasoning (exact numeric equivalence + intermediate-value pathway diversity)
"""

from __future__ import annotations

import ast
import math
import operator
import random
import re
import subprocess
import sys
from collections import Counter
from typing import Any


# ==============================================================================
# 1. COUNTDOWN COMBINATORIAL SEARCH (Exact Verifier + Canonical Strategy Tree)
# ==============================================================================

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def generate_countdown_dataset(n_problems: int = 120, seed: int = 2026) -> list[dict]:
    """
    Generates deterministic solvable 4-number Countdown problems (similar to TinyZero /
    Isothermal-PG 2612.34288) with moderate-to-hard targets (10..200) requiring multi-step
    non-trivial compositions (and admitting multiple distinct valid creative strategies!).
    """
    rng = random.Random(seed)
    problems = []
    seen = set()
    ops = [("+", operator.add), ("-", operator.sub), ("*", operator.mul), ("/", operator.truediv)]

    while len(problems) < n_problems:
        nums = sorted([rng.randint(2, 12), rng.randint(3, 15), rng.randint(4, 25), rng.randint(5, 50)])
        # Build a valid target by random expression tree over all 4 numbers
        vals = [(float(x), str(x)) for x in nums]
        rng.shuffle(vals)
        ok = True
        while len(vals) > 1:
            a_v, a_s = vals.pop()
            b_v, b_s = vals.pop()
            sym, fn = rng.choice(ops)
            if sym == "/":
                if abs(b_v) < 1e-9 or abs(a_v / b_v - round(a_v / b_v)) > 1e-9:
                    sym, fn = rng.choice(ops[:3])
            res = fn(a_v, b_v)
            if abs(res) > 500 or not math.isfinite(res):
                ok = False
                break
            vals.append((res, f"({a_s} {sym} {b_s})"))
        if not ok:
            continue
        target = vals[0][0]
        if abs(target - round(target)) > 1e-9:
            continue
        t_int = int(round(target))
        if t_int < 15 or t_int > 250 or t_int in nums:
            continue
        key = (tuple(nums), t_int)
        if key in seen:
            continue
        seen.add(key)
        problems.append({
            "id": f"countdown_{len(problems):03d}",
            "nums": nums,
            "target": t_int,
            "ref_expr": vals[0][1],
        })
    return problems


def _eval_and_canonicalize_ast(node: ast.AST, used_nums: list[int]) -> tuple[float, str]:
    if isinstance(node, ast.Expression):
        return _eval_and_canonicalize_ast(node.body, used_nums)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        if isinstance(node.value, bool):
            raise ValueError("bool")
        v = int(node.value) if float(node.value).is_integer() else float(node.value)
        used_nums.append(int(v))
        return float(v), str(v)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v, s = _eval_and_canonicalize_ast(node.operand, used_nums)
        return -v, f"(-{s})"
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        lv, ls = _eval_and_canonicalize_ast(node.left, used_nums)
        rv, rs = _eval_and_canonicalize_ast(node.right, used_nums)
        if isinstance(node.op, ast.Div) and abs(rv) < 1e-12:
            raise ZeroDivisionError
        val = _SAFE_OPS[type(node.op)](lv, rv)
        sym = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}[type(node.op)]
        # Commutative canonicalization for + and * so `(3+7)` and `(7+3)` share one strategy fingerprint!
        if sym in ("+", "*"):
            a_s, b_s = sorted([ls, rs])
            canon = f"({a_s}{sym}{b_s})"
        else:
            canon = f"({ls}{sym}{rs})"
        return val, canon
    raise ValueError(f"Unsupported AST node: {type(node)}")


def extract_countdown_expr(text: str) -> str:
    # Prefer <answer>...</answer>, \boxed{...}, or final expression line containing = target
    m = re.findall(r"<answer>(.*?)</answer>", text, flags=re.S | re.I)
    if m:
        cand = m[-1].strip()
    else:
        b = re.findall(r"\\boxed\{([^}]+)\}", text)
        if b:
            cand = b[-1].strip()
        else:
            # Look for equation lines like "(25 - 7) * 8 = 144" or standalone arithmetic expression
            lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
            cand = lines[-1] if lines else ""
    if "=" in cand:
        cand = cand.split("=")[0].strip()
    cand = cand.replace("×", "*").replace("÷", "/").replace("−", "-").replace("\\times", "*").replace("\\cdot", "*")
    cand = re.sub(r"[^0-9+\-*/().\s]", "", cand).strip()
    return cand


def verify_countdown(text: str, nums: list[int], target: int) -> dict:
    """
    Returns `{correct, expr, canonical_strategy, error_msg}` where `canonical_strategy`
    is a commutative-invariant algebraic tree fingerprint!
    """
    expr = extract_countdown_expr(text)
    if not expr:
        return {"correct": False, "expr": "", "canonical_strategy": "", "error": "No arithmetic expression found."}
    try:
        tree = ast.parse(expr, mode="eval")
        used: list[int] = []
        val, canon = _eval_and_canonicalize_ast(tree, used)
    except Exception as e:
        return {"correct": False, "expr": expr, "canonical_strategy": "", "error": f"Invalid expression '{expr}': {e}"}

    avail = Counter(nums)
    used_c = Counter(used)
    for k, cnt in used_c.items():
        if cnt > avail[k]:
            return {
                "correct": False,
                "expr": expr,
                "canonical_strategy": canon,
                "error": f"Used number {k} ({cnt}x) not available in {nums}.",
            }
    if abs(val - target) > 1e-6:
        return {
            "correct": False,
            "expr": expr,
            "canonical_strategy": canon,
            "error": f"Expression '{expr}' evaluates to {val:g}, not target {target} (diff={val - target:+g}).",
        }
    return {"correct": True, "expr": expr, "canonical_strategy": canon, "error": ""}


# ==============================================================================
# 2. MBPP EXECUTABLE PYTHON CODING (Sandboxed Verifier + AST Strategy Fingerprint)
# ==============================================================================

def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        return blocks[-1].strip()
    # Fallback: find `def ` onward
    idx = text.find("def ")
    if idx >= 0:
        return text[idx:].strip()
    return text.strip()


def ast_strategy_fingerprint(code: str) -> tuple[str, dict[str, int]]:
    """
    Computes an alpha-renamed (identifier-invariant!) structural AST strategy fingerprint
    for Python functions so renaming `x` -> `val` yields the EXACT SAME fingerprint, whereas
    switching recursion / list comprehension / built-in sort / dynamic programming / loop
    yields genuinely distinct structural strategy signatures!
    """
    try:
        tree = ast.parse(code)
    except Exception:
        return "", {}
    tags: list[str] = []
    hist: Counter[str] = Counter()
    for node in ast.walk(tree):
        tname = type(node).__name__
        if tname in (
            "For", "While", "If", "ListComp", "DictComp", "SetComp", "GeneratorExp",
            "Lambda", "Try", "Return", "Yield", "BinOp", "Compare", "BoolOp",
            "Subscript", "Slice", "AugAssign", "FunctionDef",
        ):
            hist[tname] += 1
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                tags.append(f"CALL:{node.func.id}")
                hist[f"CALL:{node.func.id}"] += 1
            elif isinstance(node.func, ast.Attribute):
                tags.append(f"ATTR:{node.func.attr}")
                hist[f"ATTR:{node.func.attr}"] += 1
    # Check self-recursion
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            fn_name = node.name
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == fn_name:
                    hist["RECURSION"] += 1
                    break
    sig = "|".join(f"{k}:{hist[k]}" for k in sorted(hist.keys()))
    return sig, dict(hist)


def verify_mbpp_code(text: str, test_imports: list[str], test_list: list[str], timeout_s: float = 2.0) -> dict:
    code = extract_python_code(text)
    if not code:
        return {"correct": False, "code": "", "strategy_sig": "", "error": "No Python code found."}
    sig, hist = ast_strategy_fingerprint(code)
    script_parts = []
    if test_imports:
        script_parts.extend(test_imports)
    script_parts.append(code)
    script_parts.extend(test_list)
    full_script = "\n".join(script_parts)
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", full_script],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode == 0:
            return {"correct": True, "code": code, "strategy_sig": sig, "ast_hist": hist, "error": ""}
        err = (proc.stderr or proc.stdout).strip().splitlines()
        short_err = err[-1] if err else f"Exit code {proc.returncode}"
        return {"correct": False, "code": code, "strategy_sig": sig, "ast_hist": hist, "error": short_err[:220]}
    except subprocess.TimeoutExpired:
        return {"correct": False, "code": code, "strategy_sig": sig, "ast_hist": hist, "error": "TimeoutExpired (>2s)"}
    except Exception as e:
        return {"correct": False, "code": code, "strategy_sig": sig, "ast_hist": hist, "error": str(e)[:200]}


def pairwise_ast_strategy_diversity(hists: list[dict[str, int]]) -> float:
    """Mean pairwise cosine distance (1 - cos_sim) across structural AST histograms in [0, 1]."""
    valid = [h for h in hists if h]
    if len(valid) < 2:
        return 0.0
    keys = sorted({k for h in valid for k in h})
    vecs = []
    for h in valid:
        v = [float(h.get(k, 0)) for k in keys]
        nrm = math.sqrt(sum(x * x for x in v))
        vecs.append([x / nrm for x in v] if nrm > 0 else v)
    dists = []
    for i in range(len(vecs)):
        for j in range(i + 1, len(vecs)):
            cos_ij = sum(a * b for a, b in zip(vecs[i], vecs[j]))
            dists.append(max(0.0, 1.0 - cos_ij))
    return round(sum(dists) / len(dists), 4)


# ==============================================================================
# 3. GSM8K NUMERICAL VERIFIER + INTERMEDIATE-VALUE PATHWAY DIVERSITY
# ==============================================================================

def extract_gsm8k_gold(answer_str: str) -> str:
    m = re.search(r"####\s*(-?[\d,\.]+)", answer_str)
    if m:
        return m.group(1).replace(",", "").strip()
    return answer_str.strip()


def extract_gsm8k_pred(text: str) -> str:
    b = re.findall(r"\\boxed\{([^}]+)\}", text)
    if b:
        s = b[-1]
    else:
        m = re.findall(r"####\s*(-?[\d,\.]+)", text)
        if m:
            s = m[-1]
        else:
            nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text)
            s = nums[-1] if nums else ""
    s = s.replace(",", "").replace("$", "").strip()
    m_num = re.search(r"-?\d+(?:\.\d+)?", s)
    return m_num.group(0) if m_num else ""


def verify_gsm8k(text: str, gold_answer_field: str) -> dict:
    gold = extract_gsm8k_gold(gold_answer_field)
    pred = extract_gsm8k_pred(text)
    ok = False
    if pred and gold:
        try:
            ok = abs(float(pred) - float(gold)) < 1e-5
        except Exception:
            ok = (pred == gold)
    # Pathway fingerprint: ordered unique set of intermediate calculated numbers (`= X`)
    intermediates = tuple(sorted(set(re.findall(r"=\s*\$?(-?\d+(?:\.\d+)?)", text))))
    return {
        "correct": ok,
        "pred": pred,
        "gold": gold,
        "pathway_sig": "|".join(intermediates[:12]),
    }
