import numpy as np

from egglab.reward import extract_answer, graded_reward, score
from egglab.stats import mcnemar_exact, paired_gain
from egglab.utils import bits, unbits


def test_answer_extraction_order():
    assert extract_answer("work 3\n#### 42") == "42"
    assert extract_answer("so \\boxed{17} done") == "17"
    assert extract_answer("first 3 then 9") == "9"
    assert extract_answer("no numbers") is None
    assert extract_answer("#### $1,250") == "1,250"


def test_score_and_graded_reward():
    assert score("so 3+4=7\n#### 7", "7") == (True, True, 1.0)
    c, f, cl = score("#### 9", "6")
    assert not c and f and abs(cl - 1 / 1.5) < 1e-9
    assert score("the answer is 12", "12") == (True, False, 0.0)        # correct without an answer line
    assert score("I think 5 then", "12") == (False, False, 0.0)
    assert np.allclose(graded_reward([1, 0, 0], [1, 1, 0], [1.0, 0.5, 0.9]), [1.0, 0.2, 0.0])
    # a wrong answer never earns more than 0.3, so a correct answer always ranks first
    assert graded_reward([0], [1], [1.0])[0] <= 0.3 + 1e-12


def test_paired_statistics():
    a = np.array([1, 1, 0, 0, 0, 0, 1, 0], dtype=bool)
    b = np.array([1, 0, 1, 1, 1, 0, 1, 0], dtype=bool)
    g, se, p, fixed, broken = paired_gain(a, b)
    assert (fixed, broken) == (3, 1) and abs(g - 0.25) < 1e-12 and abs(p - 0.625) < 1e-9
    assert mcnemar_exact(0, 0) == 1.0 and mcnemar_exact(10, 0) < 0.01 and 0 < mcnemar_exact(900, 700) < 1e-3


def test_bits_roundtrip():
    assert unbits(bits([True, False, True])).tolist() == [True, False, True]
