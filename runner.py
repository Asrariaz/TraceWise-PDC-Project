# runner.py — Path-based parallel (no DataFrame pickling).

import time
from multiprocessing import Pool
from scoring import score_case


def run_sequential(cases):
    t0 = time.perf_counter()
    out = [score_case(c) for c in cases]
    return out, time.perf_counter() - t0


def run_parallel(cases, n_workers):
    """Unchanged: Pool.map score_case(case) — only works if cases small.
    Here we keep it but recommend: reduce workers OR keep as is (finding)."""
    t0 = time.perf_counter()
    with Pool(processes=n_workers) as pool:
        out = pool.map(score_case, cases)
    return out, time.perf_counter() - t0