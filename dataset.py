# dataset.py — Load RCAEval RE1 cases (wide format: <service>_<metric> columns).

import os
import glob
import pandas as pd
import config


def _find_files(data_dir):
    """Return one metrics.parquet/csv per case folder."""
    files = []
    for ext in ("*.parquet", "*.csv"):
        files += glob.glob(os.path.join(data_dir, "**", ext), recursive=True)
    # keep only files whose basename starts with "metrics"
    files = sorted(f for f in files if os.path.basename(f).startswith("metrics"))
    if not files:
        raise FileNotFoundError(
            f"No metrics.parquet/csv found under:\n  {data_dir}\n"
            f"Make sure RE1 folders are inside that folder."
        )
    return files


def _read_file(path):
    return pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)


def _service_from_column(col, suffixes):
    """If col ends with _<suffix>, return the service prefix; else None."""
    for suf in suffixes:
        if col.endswith("_" + suf):
            return col[: -(len(suf) + 1)]
    return None


def _truth_from_folder(path):
    """Extract ground-truth service from folder name, e.g.
    re1ob_adservice_cpu_1 -> adservice
    re1tt_ts-order-service_loss_4 -> ts-order-service
    """
    folder = os.path.basename(os.path.dirname(path))
    parts = folder.split("_")
    # expected: re1<system>_<service>_<fault>_<idx>  -> service is everything between 1st and last 2
    if len(parts) >= 3:
        # try to find fault keyword in parts
        fault_types = ("cpu", "mem", "delay", "disk", "loss")
        for i, p in enumerate(parts):
            if p in fault_types and i >= 2:
                return "_".join(parts[1:i])
    return None


def load_cases():
    files = _find_files(config.DATA_DIR)
    suffix_names = list(config.METRIC_SUFFIXES)

    cases = []
    all_service_cols = None  # to know full service list for grouping

    for f in files:
        df = _read_file(f)

        # discover service columns & build prefix->service mapping
        service_cols = {}
        for c in df.columns:
            if c == "time":
                continue
            svc = _service_from_column(c, suffix_names)
            if svc:
                service_cols[c] = svc

        if not service_cols:
            raise ValueError(
                f"[{f}] No <service>_<metric> columns detected. "
                f"Expected suffixes: {suffix_names}\nColumns: {list(df.columns)}"
            )

        truth = _truth_from_folder(f)
        name = os.path.relpath(f, config.DATA_DIR)
        cases.append({
            "name": name,
            "df": df,
            "service_cols": service_cols,
            "truth": truth,
        })
        if all_service_cols is None:
            all_service_cols = set(service_cols.values())

    meta = {
        "n_cases": len(cases),
        "n_services": len(all_service_cols) if all_service_cols else 0,
        "service_names": sorted(all_service_cols) if all_service_cols else [],
        "has_truth": sum(1 for c in cases if c["truth"]),
        "files": files[:3],  # sample
    }
    return cases, meta