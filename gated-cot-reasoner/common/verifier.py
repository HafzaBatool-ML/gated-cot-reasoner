"""Rule-based verifier (the 'V' in RLVR) and degradation metrics."""
import re

FORMAT_RE = re.compile(r"^\s*<think>.+?</think>\s*<answer>.+?</answer>\s*$", re.S)
SAFE_EXPR = re.compile(r"^(sqrt|pi|[0-9+\-*/(). ])+$")


def format_ok(text):
    tags = ("<think>", "</think>", "<answer>", "</answer>")
    return all(text.count(t) == 1 for t in tags) and bool(FORMAT_RE.match(text))


def _last_boxed(text):
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    i, depth = start + 7, 1
    for j in range(i, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return text[i:j]
    return None


def extract_answer(text, strict=False, number_fallback=True):
    """strict=True accepts only <answer> tags. Otherwise fall back to boxed, then (optionally)
    the last number. number_fallback=False is used for answers that were cut off."""
    tagged = re.findall(r"<answer>(.*?)</answer>", text, re.S)
    if tagged:
        boxed = _last_boxed(tagged[-1])
        return (boxed or tagged[-1]).strip()
    if strict:
        return None
    boxed = _last_boxed(text)
    if boxed:
        return boxed.strip()
    if not number_fallback:
        return None
    numbers = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return numbers[-1] if numbers else None


def normalize(ans):
    s = re.sub(r"<[^>]+>", "", str(ans)).strip().rstrip(".")
    s = s.replace("\\$", "").replace("√", "\\sqrt")
    s = re.sub(r"\\sqrt\s*(\d+)", r"\\sqrt{\1}", s)
    s = re.sub(r"\\d?frac\s*(\d)\s*(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"_\{?\d+\}?$", "", s)          # base subscript: 204_5 -> 204
    for old, new in (("\\left", ""), ("\\right", ""), ("\\!", ""), ("\\,", ""), ("$", ""),
                     ("\\%", ""), ("%", ""), ("^{\\circ}", ""), ("^\\circ", ""),
                     ("\\dfrac", "\\frac"), ("\\tfrac", "\\frac")):
        s = s.replace(old, new)
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    s = re.sub(r"\\text\{[^{}]*\}", "", s)
    s = re.sub(r"\\frac\{(\d+)\}\{(\d+)\}", r"\1/\2", s)
    s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s)
    s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
    s = s.replace("\\pi", "pi")
    return re.sub(r"\s+", "", s)


def is_correct(pred, gold):
    if pred is None:
        return False
    a, b = normalize(pred), normalize(gold)
    if a == b:
        return True
    # Model output is untrusted: only plain arithmetic may reach sympy.
    for x in (a, b):
        if len(x) > 60 or "**" in x or not SAFE_EXPR.match(x):
            return False
    try:
        from sympy import simplify, sympify
        return simplify(sympify(a) - sympify(b)) == 0
    except Exception:
        return False


def repetition_rate(token_ids, n=8):
    """Share of n-grams that already occurred earlier. 0 = none, near 1 = looping."""
    grams = [tuple(token_ids[i:i + n]) for i in range(len(token_ids) - n + 1)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0
