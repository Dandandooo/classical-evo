"""egglab: EGGROLL experiments on GSM8K with many runs per generate() call.

The code was moved here from the project notebooks (experiments/notebooks/eggroll_lexicase_v3.ipynb) so that
the hyperparameter survey and the lexicase study share one tested implementation.

Modules
    data        GSM8K prompts and the train / validation / test split
    reward      answer extraction, 0/1 correctness and the graded reward
    generation  batched greedy decoding that also reports which answers were cut off
    kernels     switch for Qwen3.5's fast linear-attention kernels, with a check against the reference code
    eggroll     MultiRunEggroll: low-rank ES noise and per-run updates added through forward hooks
    selection   fitness shaping (mean fitness, graded mean, shuffle control) and a registry for other rules
    config      run settings, run names, learning-rate schedules
    trainer     EsContext, run_group (one group of runs in lockstep), run_queue (resumable, OOM-tolerant)
    bench       timing and memory benchmarks, group-size calibration, run-time estimates
    stats       exact McNemar test and paired accuracy differences
    analysis    tables built from a results file (convergence, paired comparisons, truncation split)
    loading     model and data loading for scripts
    testing     a tiny random Qwen3.5 model, a stub tokenizer and synthetic data for CPU tests and dry runs
"""

__version__ = "0.3.0"
