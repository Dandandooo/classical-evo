"""Builds one self-contained HTML page for comparing runs: pick any set of run groups (runs that differ only in seed)
and see their test reward, smoothed train reward, gate coefficient and the effect against the matching baseline as
charts side by side, plus a sortable table. Regenerate it whenever more runs have finished.
Usage: python scripts/report_runs.py [--log_dir runs] [--prefix robust_] [--out runs/report.html]"""
import argparse
import json
import re
from pathlib import Path

IGNORED = {"run_name", "log_dir", "seed", "display_reserve_gb", "gpu_mem_gb"}  # do not change what a run computes
GATE_KEYS = ("gate", "gate_beta", "gate_rate", "gate_gain", "gate_floor",
             "tpa", "tpa_scale", "tpa_smoothing", "tpa_damping", "tpa_max_factor")  # what a method adds on top of plain
OFF = {"gate": 0, "tpa": False}
# options added after some runs were made, at their defaults, so older runs group with newer ones that leave them off
ADDED_LATER = {"tpa": False, "tpa_scale": 1.0, "tpa_smoothing": 0.3, "tpa_damping": 16.0, "tpa_max_factor": 10.0}
TRAIN_KEYS = ("train_reward", "vel_gamma", "vel_trust", "step_rel", "lr")


def load_run(d, prefix):
    cfg = json.loads((d / "config.json").read_text())
    config = {**ADDED_LATER, **cfg["config"]}
    rows = [json.loads(l) for l in (d / "metrics.jsonl").read_text().splitlines() if l.strip()]
    test = [[r["step"], r["test_reward"]] for r in rows if "test_reward" in r]
    train = [[r["step"]] + [r.get(k) for k in TRAIN_KEYS] for r in rows if "train_reward" in r]
    if not train:
        return None
    name = d.name[len(prefix):] if d.name.startswith(prefix) else d.name
    return {
        "name": name,
        "label": re.sub(r"_s\d+$", "", name),
        "seed": config.get("seed", 0),
        "steps": config.get("steps"),
        "done": train[-1][0] + 1 >= config.get("steps", 0),
        "config": config,
        "key": json.dumps({k: v for k, v in sorted(config.items()) if k not in IGNORED}),
        "base_key": json.dumps({k: OFF.get(k, v) for k, v in sorted(config.items())
                                if k not in IGNORED and (k in OFF or k not in GATE_KEYS)}),
        "test": test,
        "train": train,
    }


def build(log_dir, prefix):
    runs = []
    for d in sorted(Path(log_dir).iterdir()):
        if d.is_dir() and d.name.startswith(prefix) and (d / "metrics.jsonl").exists() and (d / "config.json").exists():
            r = load_run(d, prefix)
            if r:
                runs.append(r)
    groups = {}
    for r in runs:
        g = groups.setdefault(r["key"], {"key": r["key"], "labels": set(), "runs": [], "config": r["config"]})
        g["labels"].add(r["label"])
        g["runs"].append(r["name"])
    keys_of_base = {}
    for g in groups.values():
        g["label"] = min(g["labels"], key=len)
        del g["labels"]
        c = g["config"]
        g["method"] = "tpa" if c.get("tpa") else "gated" if c.get("gate", 0) > 0 else "plain"
        g["gated"] = g["method"] != "plain"  # has a controller on top of plain EGGROLL, so has a baseline
        g["lr"] = c.get("lr")
        if not g["gated"]:
            keys_of_base[runs_by_name(runs, g["runs"][0])["base_key"]] = g["key"]
    for g in groups.values():
        g["baseline"] = keys_of_base.get(runs_by_name(runs, g["runs"][0])["base_key"]) if g["gated"] else None
        # hyperparameters that tell this group apart: anything differing from the most common value
    varied = {}
    for g in groups.values():
        for k, v in g["config"].items():
            if k not in IGNORED:
                varied.setdefault(k, set()).add(json.dumps(v))
    shown = [k for k, vs in varied.items() if len(vs) > 1]
    for g in groups.values():
        g["hparams"] = {k: g["config"].get(k) for k in shown}
        del g["config"]
    for r in runs:
        del r["config"], r["base_key"]
    return {"runs": runs, "groups": sorted(groups.values(), key=lambda g: (g["lr"] or 0, g["gated"], g["label"])),
            "hparams": shown, "train_keys": list(TRAIN_KEYS)}


def runs_by_name(runs, name):
    return next(r for r in runs if r["name"] == name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log_dir", default="runs")
    p.add_argument("--prefix", default="robust_")
    p.add_argument("--out", default=None)
    p.add_argument("--template", default="report_template.html", help="slide_template.html for the two-chart slide figure")
    p.add_argument("--show", default="gated", choices=["gated", "tpa", "both"], help="methods the slide figure shows")
    a = p.parse_args()
    data = build(a.log_dir, a.prefix)
    template = (Path(__file__).parent / a.template).read_text().replace("__SHOW__", a.show)
    out = Path(a.out or Path(a.log_dir) / "report.html")
    out.write_text(template.replace("__DATA__", json.dumps(data, separators=(",", ":")).replace("</", "<\\/")))
    print(f"{len(data['runs'])} runs in {len(data['groups'])} groups -> {out}")


if __name__ == "__main__":
    main()
