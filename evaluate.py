# evaluate.py — Accuracy, parity, speedup, efficiency helpers.

import numpy as np


def top_k_hit(ranked, truth, k):
    return truth in [svc for svc, _ in ranked[:k]]


def accuracy(results, cases, k):
    hits, total = 0, 0
    for (_, ranked), case in zip(results, cases):
        truth = case.get("truth")
        if truth is None:
            continue
        total += 1
        if top_k_hit(ranked, truth, k):
            hits += 1
    return (hits / total) if total else float("nan")


def parity(seq_results, par_results):
    if len(seq_results) != len(par_results):
        return False
    for (_, a), (_, b) in zip(seq_results, par_results):
        if [s for s, _ in a] != [s for s, _ in b]:
            return False
    return True


def speedup(seq_time, par_time):
    return seq_time / par_time if par_time > 0 else float("nan")


def efficiency(sp, workers):
    return sp / workers if workers > 0 else float("nan")


def median_time(times):
    return float(np.median(times)) if times else float("nan")