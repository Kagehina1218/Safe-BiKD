"""Answer extraction and grading for GSM8K / MATH-500.

Uses HuggingFace `math-verify` when it is installed (symbolic equivalence, handles LaTeX),
and falls back to a normalized string / numeric comparison otherwise.
"""
from __future__ import annotations

import re

MATH_SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."

try:  # optional dependency
    from math_verify import parse as _mv_parse, verify as _mv_verify
    HAVE_MATH_VERIFY = True
except Exception:  # pragma: no cover
    HAVE_MATH_VERIFY = False


def gsm8k_gold(answer_field: str) -> str:
    """GSM8K 'answer' is a rationale ending in '#### 42'."""
    return answer_field.split("####")[-1].strip().replace(",", "")


def extract_boxed(text: str) -> str | None:
    """Content of the LAST \\boxed{...} (or \\fbox{...}), with nested-brace matching."""
    idx = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if idx < 0:
        return None
    i = text.find("{", idx)
    if i < 0:
        return None
    depth, j = 0, i
    while j < len(text):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1 : j]
        j += 1
    return None


_NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*|-?\.\d+")


def extract_last_number(text: str) -> str | None:
    nums = _NUM_RE.findall(text)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def _strip_latex(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\(mathrm|mathbf|textbf)\{([^}]*)\}", r"\2", s)
    for a, b in [("\\left", ""), ("\\right", ""), ("\\!", ""), ("\\,", ""), ("\\;", ""), ("\\ ", ""),
                 ("dfrac", "frac"), ("tfrac", "frac"), ("^\\circ", ""), ("^{\\circ}", ""),
                 ("\\$", ""), ("$", ""), ("\\%", ""), ("%", "")]:
        s = s.replace(a, b)
    s = s.replace(" ", "").rstrip(".")
    if s.startswith("x=") or s.startswith("y="):
        s = s[2:]
    return s


def _to_float(s: str) -> float | None:
    try:
        return float(s.replace(",", ""))
    except ValueError:
        m = re.fullmatch(r"\\frac\{(-?\d+)\}\{(-?\d+)\}", s)
        if m and int(m.group(2)) != 0:
            return int(m.group(1)) / int(m.group(2))
        return None


def predicted_answer(response: str) -> str | None:
    """Boxed answer if present, else the last number in the response."""
    boxed = extract_boxed(response)
    return boxed if boxed is not None else extract_last_number(response)


def is_correct(response: str, gold: str) -> bool:
    pred = predicted_answer(response)
    if pred is None:
        return False
    if HAVE_MATH_VERIFY:
        try:
            if _mv_verify(_mv_parse(f"\\boxed{{{gold}}}"), _mv_parse(f"\\boxed{{{pred}}}")):
                return True
        except Exception:
            pass
    p, g = _strip_latex(pred), _strip_latex(gold)
    if p == g:
        return True
    pf, gf = _to_float(p), _to_float(g)
    return pf is not None and gf is not None and abs(pf - gf) <= 1e-6 * max(1.0, abs(gf))
