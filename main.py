# main.py — CLI entry point. Run:  python main.py

import os
import json
import config
from dataset import load_cases
from runner import run_sequential, run_parallel
from evaluate import accuracy, parity, speedup, efficiency, median_time


def main():
    print("=" * 60)
    print("TraceWise — Sequential vs Parallel Root-Cause Detection")
    print("=" * 60)

    cases, meta = load_cases()
    print(f"Loaded {meta['n_cases']} cases from: {config.DATA_DIR}")
    print(f"Services detected    = {meta['n_services']}")
    print(f"Service names        = {meta['service_names']}")
    print(f"Cases with truth     = {meta['has_truth']}")
    print("-" * 60)

    seq_times, seq_results = [], None
    for _ in range(config.REPEATS):
        out, dt = run_sequential(cases)
        seq_times.append(dt)
        seq_results = out

    seq_med = median_time(seq_times)
    seq_acc = {k: accuracy(seq_results, cases, k) for k in config.TOP_K_ACCURACY}

    print(f"SEQUENTIAL  time={seq_med:.4f}s  "
          + "  ".join(f"top{k}={seq_acc[k]:.3f}" for k in config.TOP_K_ACCURACY))

    report = {
        "dataset": {k: v for k, v in meta.items() if k != "files"},
        "sequential": {"time": seq_med, "accuracy": seq_acc},
        "parallel": [],
    }

    for w in config.N_WORKERS:
        times, results = [], None
        for _ in range(config.REPEATS):
            out, dt = run_parallel(cases, w)
            times.append(dt)
            results = out

        med = median_time(times)
        sp = speedup(seq_med, med)
        eff = efficiency(sp, w)
        acc = {k: accuracy(results, cases, k) for k in config.TOP_K_ACCURACY}
        par = parity(seq_results, results)

        print(f"workers={w:<2d}  time={med:.4f}s  speedup={sp:.2f}x  "
              f"efficiency={eff:.2f}  "
              + "  ".join(f"top{k}={acc[k]:.3f}" for k in config.TOP_K_ACCURACY)
              + f"  parity={par}")

        report["parallel"].append({
            "workers": w,
            "time": med,
            "speedup": sp,
            "efficiency": eff,
            "accuracy": acc,
            "parity": par,
        })

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    with open(config.RESULTS_FILE, "w") as f:
        json.dump(report, f, indent=2, default=str)

    print("-" * 60)
    print(f"Saved results -> {config.RESULTS_FILE}")


if __name__ == "__main__":
    main()