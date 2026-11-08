"""Answer extraction and grading for GSM8K and MATH-500."""

import re

NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")


def last_boxed(text: str):
    """Content of the last \\boxed{...} (handles nested braces), or None."""
    idx = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if idx < 0:
        return None
    i = text.find("{", idx)
    if i < 0:
        return None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1 : j].strip()
    return None


def _to_number(s: str):
    s = s.replace(",", "").replace("$", "").replace("\\!", "").strip().rstrip(".")
    s = re.sub(r"\\text\{[^}]*\}", "", s)  # drop units like \text{ dollars}
    s = re.sub(r"^\\?\(|\\?\)$", "", s).strip()
    frac = re.fullmatch(r"\\d?frac\{(-?[\d.]+)\}\{(-?[\d.]+)\}", s)
    try:
        if frac:
            return float(frac.group(1)) / float(frac.group(2))
        return float(s)
    except ValueError:
        m = NUM_RE.findall(s)
        return float(m[-1].replace(",", "")) if m else None


def extract_gsm8k(text: str):
    boxed = last_boxed(text)
    if boxed is not None:
        return boxed
    nums = NUM_RE.findall(text)
    return nums[-1] if nums else None


def grade_gsm8k(response: str, gold: str):
    pred = extract_gsm8k(response)
    if pred is None:
        return None, False
    p, g = _to_number(pred), float(gold)
    return pred, p is not None and abs(p - g) < 1e-4


def grade_math(response: str, gold: str):
    """Symbolic equivalence via HF math-verify, with a string-match fallback."""
    pred = last_boxed(response)
    try:
        from math_verify import parse, verify

        ok = verify(parse(f"${gold}$"), parse(response))
    except Exception:
        ok = False
    if not ok and pred is not None:
        norm = lambda s: re.sub(r"\s+|\\left|\\right|\\!|\$", "", s)
        ok = norm(pred) == norm(gold)
    return pred, bool(ok)


GRADERS = {"gsm8k": grade_gsm8k, "math": grade_math}
