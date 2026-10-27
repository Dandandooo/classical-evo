"""Summarizes runs written by `egg.tracking.Tracker`: one row per run, showing only the hyperparameters that differ
between the selected runs plus the latest / best value of each metric.

    python scripts/compare_runs.py                      # every run under runs/
    python scripts/compare_runs.py runs/mom* --sort test_reward
"""
import argparse
import json
from pathlib import Path


def load(run_dir):
    run = json.loads((run_dir / "config.json").read_text())
    lines = (run_dir / "metrics.jsonl").read_text().splitlines()
    run["metrics"] = [json.loads(l) for l in lines if l.strip()]
    return run


def summarize(run, metrics):
    """Per metric: mean of its last 5 logged values (smooths noisy train rewards) and its best value."""
    out = {"steps": max((m["step"] for m in run["metrics"]), default=-1) + 1}
    for name in metrics:
        values = [m[name] for m in run["metrics"] if name in m]
        out[name] = sum(values[-5:]) / len(values[-5:]) if values else None
        out[f"best_{name}"] = max(values) if values else None
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*", type=Path, help="run directories (default: all under runs/)")
    p.add_argument("--sort", help="column to sort by, descending (e.g. test_reward, best_test_reward)")
    p.add_argument("--all-config", action="store_true", help="show every hyperparameter, not just differing ones")
    args = p.parse_args()

    dirs = args.runs or sorted(Path("runs").glob("*"))
    runs = {d.name: load(d) for d in dirs if (d / "config.json").exists()}
    if not runs:
        raise SystemExit("no runs found")

    keys = sorted({k for r in runs.values() for k in r["config"]})
    if not args.all_config:
        keys = [k for k in keys if len({json.dumps(r["config"].get(k)) for r in runs.values()}) > 1]
    metrics = sorted({k for r in runs.values() for m in r["metrics"] for k in m} - {"step", "time"})

    rows = []
    for name, r in runs.items():
        dirty = "*" if r["meta"].get("dirty") else ""
        row = {"run": name, "commit": r["meta"].get("commit", "")[:7] + dirty}
        row.update({k: r["config"].get(k) for k in keys})
        row.update(summarize(r, metrics))
        rows.append(row)
    if args.sort:
        rows.sort(key=lambda row: (row.get(args.sort) is not None, row.get(args.sort) or 0), reverse=True)

    def fmt(v):
        return "-" if v is None else f"{v:.4g}" if isinstance(v, float) else str(v)

    columns = list(rows[0])
    table = [columns] + [[fmt(row.get(c)) for c in columns] for row in rows]
    widths = [max(len(line[i]) for line in table) for i in range(len(columns))]
    for i, line in enumerate(table):
        print("  ".join(cell.ljust(w) for cell, w in zip(line, widths)))
        if i == 0:
            print("  ".join("-" * w for w in widths))


if __name__ == "__main__":
    main()
