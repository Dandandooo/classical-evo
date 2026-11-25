"""Table of the gated-momentum robustness sweep (runs/robust_*): test reward at each eval, train reward (fresh prompts
every step, so also out-of-sample) averaged over windows of steps, and the gate's trust/gamma.
Usage: python scripts/summarize_gate.py [log_dir]"""
import json
import sys
from pathlib import Path


def load(d):
    rows = [json.loads(l) for l in (d / "metrics.jsonl").read_text().splitlines() if l.strip()]
    test = {r["step"]: r["test_reward"] for r in rows if "test_reward" in r}
    train = {r["step"]: r for r in rows if "train_reward" in r}
    return test, train


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "runs")
    windows = [(0, 10), (10, 20), (20, 30), (30, 41)]
    head = f"{'run':<18}{'steps':>6}" + "".join(f"{'test@' + str(s):>9}" for s in (0, 20, 40))
    head += "".join(f"{f'tr{a}-{b - 1}':>9}" for a, b in windows) + f"{'tr_all':>8}{'trust':>8}{'gamma':>8}"
    print(head)
    for d in sorted(root.glob("robust_*")):
        if not (d / "metrics.jsonl").exists():
            continue
        test, train = load(d)
        if not train:
            continue
        line = f"{d.name[7:]:<18}{max(train) + 1:>6}"
        line += "".join(f"{test.get(s, float('nan')):>9.3f}" for s in (0, 20, 40))
        line += "".join(f"{mean(train[s]['train_reward'] for s in train if a <= s < b):>9.3f}" for a, b in windows)
        line += f"{mean(r['train_reward'] for r in train.values()):>8.3f}"
        last = train[max(train)]
        line += f"{last.get('vel_trust', float('nan')):>8.3f}{mean(r.get('vel_gamma', float('nan')) for r in train.values()):>8.3f}"
        print(line)


if __name__ == "__main__":
    main()
