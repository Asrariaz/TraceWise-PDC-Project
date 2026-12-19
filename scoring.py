# scoring.py — Baseline-diff scoring (RCAEval-style).
# Compare each service's metric during fault window vs its own baseline.

import numpy as np
import pandas as pd


FAULT_KEYWORDS = {
    "cpu":    ["cpu"],
    "memory": ["mem"],
    "disk":   ["disk", "io"],
    "delay":  ["latency", "delay", "rt"],
    "loss":   ["loss", "error", "packet"],
}

IGNORE_SERVICES = {"PassthroughCluster", "frontend-external", "main"}


def _detect_fault_type(case_name):
    lower = case_name.lower()
    for ftype in FAULT_KEYWORDS:
        if ftype in lower:
            return ftype
    return "generic"


def _metric_weight(col_lower, fault_type):
    words = FAULT_KEYWORDS.get(fault_type, [])
    return 2.0 if any(w in col_lower for w in words) else 1.0


def score_case(case):
    df = case["df"]
    service_cols = case["service_cols"]
    name = case["name"]
    fault_type = _detect_fault_type(name)

    service_cols = {c: s for c, s in service_cols.items()
                    if s not in IGNORE_SERVICES}
    if not service_cols:
        return name, []

    by_service = {}
    for col, svc in service_cols.items():
        by_service.setdefault(svc, []).append(col)

    num = df[list(service_cols.keys())].apply(pd.to_numeric, errors="coerce")

    n = len(num)
    if n < 10:
        return name, []

    # baseline = first 30% rows (before fault), fault = last 30% rows
    base = num.iloc[: max(1, int(n * 0.3))]
    fault = num.iloc[-max(1, int(n * 0.3)):]

    # per-column baseline-diff score = |fault_mean - base_mean| / (base_std + eps)
    col_scores = {}
    for col in num.columns:
        b = base[col].dropna()
        f = fault[col].dropna()
        if len(b) < 2 or len(f) < 2:
            continue
        bm, bs = float(b.mean()), float(b.std())
        fm = float(f.mean())
        if np.isnan(bm) or np.isnan(fm):
            continue
        denom = bs if bs > 1e-6 else 1e-6
        col_scores[col] = abs(fm - bm) / denom

    if not col_scores:
        return name, []

    # per-service score = weighted mean of its column scores
    base_scores = {}
    for svc, cols in by_service.items():
        avail = [c for c in cols if c in col_scores]
        if not avail:
            continue
        z_list, w_list = [], []
        for c in avail:
            w = _metric_weight(c.lower(), fault_type)
            z_list.append(col_scores[c] * w)
            w_list.append(w)
        base_scores[svc] = float(sum(z_list) / sum(w_list)) if w_list else 0.0

    if not base_scores:
        return name, []

    # propagation damping (MicroRCA-inspired)
    max_s = max(base_scores.values())
    final = {}
    for svc, sc in base_scores.items():
        norm = sc / max_s if max_s > 0 else 0.0
        if 0.45 <= norm <= 0.85:
            norm *= 0.95
        elif norm > 0.85:
            norm *= 1.05
        final[svc] = norm * sc

    ranked = sorted(final.items(), key=lambda kv: kv[1], reverse=True)
    return name, ranked