# config.py — All settings in one place.

import os

BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
DATA_DIR     = os.path.join(BASE_DIR, "data")
RESULTS_DIR  = os.path.join(BASE_DIR, "results")
RESULTS_FILE = os.path.join(RESULTS_DIR, "results.json")



# Column names — None = auto-detect
SERVICE_COL = None
LABEL_COL   = None
METRIC_COLS = None

# Benchmark settings
N_WORKERS       = [2, 4]
REPEATS         = 3
TOP_K_ACCURACY  = [1, 3]

METRIC_SUFFIXES = ["cpu", "mem", "load", "latency", "error"]