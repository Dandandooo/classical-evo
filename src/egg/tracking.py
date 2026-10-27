import dataclasses
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path


class Tracker:
    """Gives each run its own directory under `root` holding `config.json` (hyperparameters, git commit, start time)
    and `metrics.jsonl` (one `{"step", "time", **metrics}` line per log call). If `tensorboard` is installed the
    same metrics also go to TensorBoard events in that directory, with the config as hparams, so
    `tensorboard --logdir runs` overlays every experiment and the HParams tab compares them on `hparam_metrics`."""

    def __init__(self, root="runs", name=None, config=(), hparam_metrics=(), tensorboard=True):
        name = name or datetime.now().strftime("%Y%m%d-%H%M%S")
        self.dir = _unique_dir(Path(root) / name)
        self.dir.mkdir(parents=True)
        self.hparams = _flatten(config)
        self.start = time.time()
        meta = {"name": self.dir.name, "started": datetime.now().isoformat(timespec="seconds"), **_git_info()}
        (self.dir / "config.json").write_text(json.dumps({"meta": meta, "config": self.hparams}, indent=2))
        self.metrics = open(self.dir / "metrics.jsonl", "a", buffering=1)
        self.writer = _tensorboard_writer(self.dir) if tensorboard else None
        if self.writer is not None:
            self._write_hparams(hparam_metrics)

    def log(self, step, **metrics):
        self.metrics.write(json.dumps({"step": step, "time": round(time.time() - self.start, 2), **metrics}) + "\n")
        if self.writer is not None:
            for k, v in metrics.items():
                self.writer.add_scalar(k, v, step)

    def _write_hparams(self, metric_names):
        """HParams needs the metric names up front; their values come from the scalars later logged under those tags."""
        from torch.utils.tensorboard.summary import hparams
        hp = {k: v if isinstance(v, (int, float, str, bool)) else str(v) for k, v in self.hparams.items()}
        for summary in hparams(hp, dict.fromkeys(metric_names, 0.0)):
            self.writer.file_writer.add_summary(summary)

    def close(self):
        self.metrics.close()
        if self.writer is not None:
            self.writer.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _flatten(configs):
    """Merges dataclasses / dicts (or a sequence of them) into one flat dict; later ones win on key clashes."""
    configs = [configs] if dataclasses.is_dataclass(configs) or isinstance(configs, dict) else configs
    flat = {}
    for c in configs:
        flat.update(dataclasses.asdict(c) if dataclasses.is_dataclass(c) else c)
    return flat


def _unique_dir(path):
    candidate, i = path, 1
    while candidate.exists():
        candidate, i = path.with_name(f"{path.name}-{i}"), i + 1
    return candidate


def _git_info():
    def git(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()
    try:
        return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}
    except FileNotFoundError:
        return {}


def _tensorboard_writer(path):
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        print("tensorboard not installed; logging to metrics.jsonl only", flush=True)
        return None
    return SummaryWriter(path)
