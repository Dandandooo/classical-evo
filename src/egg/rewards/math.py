import re


def extract_number(text):
    """The last number in the text, or None."""
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return float(nums[-1].replace(",", "").rstrip(".")) if nums else None


def numeric_match(completions, answer, **_):
    """1.0 where the last number in the completion equals the gold answer."""
    return [float(extract_number(c) == extract_number(a)) for c, a in zip(completions, answer)]
