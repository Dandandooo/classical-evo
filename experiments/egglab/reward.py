"""Answer extraction and rewards.

0/1 reward: the extracted answer equals the reference (relative tolerance 1e-4).
Graded reward: 1 for a correct answer. A wrong answer earns partial credit only if it ends with a '####' line:
0.1 for the answer line plus up to 0.2 for being numerically close, so wrong answers score 0 to 0.3 and a correct
answer always beats every wrong one.
"""
import re

import numpy as np

_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
GRADED = dict(format_credit=0.1, closeness_credit=0.2)


def extract_answer(text):
    """'#### x' if present, else the last \\boxed{x}, else the last number in the completion."""
    if "####" in text:
        m = _NUM.search(text.split("####")[-1].replace("$", ""))
        if m:
            return m.group(0)
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", text)
    if boxed and (m := _NUM.search(boxed[-1])):
        return m.group(0)
    nums = _NUM.findall(text)
    return nums[-1] if nums else None


def answer_line(text):
    """The number after the last '####', or None when the model never wrote an answer line."""
    if "####" not in text:
        return None
    m = _NUM.search(text.split("####")[-1].replace("$", ""))
    return m.group(0) if m else None


def _to_float(s):
    try:
        return float(s.replace(",", "").rstrip("."))
    except (AttributeError, ValueError):
        return None


def is_correct(completion, gold):
    p, g = _to_float(extract_answer(completion)), _to_float(gold)
    return p is not None and g is not None and abs(p - g) <= 1e-4 * max(1.0, abs(g))


def score(completion, gold):
    """(correct, has_answer_line, closeness) for one completion. closeness = 1/(1 + |pred-gold|/max(1,|gold|))."""
    c = is_correct(completion, gold)
    p, g = _to_float(answer_line(completion)), _to_float(gold)
    formatted = p is not None
    close = 1.0 / (1.0 + abs(p - g) / max(1.0, abs(g))) if (formatted and g is not None) else 0.0
    return c, formatted, close


def graded_reward(correct, formatted, close):
    correct, formatted, close = (np.asarray(x, dtype=np.float64) for x in (correct, formatted, close))
    return np.where(correct > 0, 1.0, formatted * (GRADED["format_credit"] + GRADED["closeness_credit"] * close))
