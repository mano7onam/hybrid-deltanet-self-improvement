"""
humaneval_verifier.py — Deterministic Sandboxed Executor & Alpha-Invariant AST Strategy Extractor
for Official `openai/openai_humaneval` (164 zero-shot Python coding benchmarks).
"""

from __future__ import annotations

import ast
import subprocess
import sys
from typing import Any

from verifiers_and_diversity import ast_strategy_fingerprint, extract_python_code, pairwise_ast_strategy_diversity


def _prepare_humaneval_code(raw_text: str, prompt: str, entry_point: str) -> str:
    """
    Handles both full-function completions (starting with `def <entry_point>`) and
    body-only continuations (indented lines completing `prompt`).
    """
    code = extract_python_code(raw_text)
    if not code:
        return ""
    if f"def {entry_point}" in code:
        # Prepend any imports/helpers from prompt if not already defined
        prefix_lines = []
        for ln in prompt.splitlines():
            if ln.strip().startswith(("import ", "from ")):
                prefix_lines.append(ln)
        prefix = "\n".join(prefix_lines)
        return (prefix + "\n\n" + code) if prefix else code
    # Otherwise treat as indented function body continuation appended to prompt
    lines = code.splitlines()
    if lines and not lines[0].startswith((" ", "\t")):
        code = "\n".join("    " + ln for ln in lines)
    return prompt.rstrip("\n") + "\n" + code


def verify_humaneval_code(raw_text: str, prompt: str, test_code: str, entry_point: str, timeout_s: float = 2.5) -> dict[str, Any]:
    """
    Executes `full_code + test_code + check(entry_point)` inside an isolated subprocess.
    Returns `{correct, code, ast_hist, error}`.
    """
    full_code = _prepare_humaneval_code(raw_text, prompt, entry_point)
    if not full_code.strip():
        return {"correct": False, "code": "", "ast_hist": {}, "error": "Empty code block"}

    # Quick syntax pre-check before spawning subprocess
    try:
        ast.parse(full_code)
    except SyntaxError as e:
        return {"correct": False, "code": full_code, "ast_hist": {}, "error": f"SyntaxError: {e.msg}"}

    harness = f"{full_code}\n\n{test_code}\n\ncheck({entry_point})\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", harness],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode == 0:
            _, hist = ast_strategy_fingerprint(full_code)
            return {"correct": True, "code": full_code, "ast_hist": hist, "error": ""}
        err_lines = [ln.strip() for ln in (proc.stderr or proc.stdout).splitlines() if ln.strip()]
        err_msg = err_lines[-1][:180] if err_lines else f"Exit {proc.returncode}"
        return {"correct": False, "code": full_code, "ast_hist": {}, "error": err_msg}
    except subprocess.TimeoutExpired:
        return {"correct": False, "code": full_code, "ast_hist": {}, "error": "TimeoutExpired"}
    except Exception as e:
        return {"correct": False, "code": full_code, "ast_hist": {}, "error": str(e)[:160]}
