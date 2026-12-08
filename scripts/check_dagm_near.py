"""Pixel correlation of DAGM phash-near pairs that involve a test image (seeded sample).

Run from the repository root:  python scripts/check_dagm_near.py
"""
import csv
import gzip
import random
from functools import lru_cache

import numpy as np
from PIL import Image

SAMPLE, SEED = 20000, 42
SOURCE = "results/integrity/cross_split_pairs_dagm_near.csv.gz"

with gzip.open(SOURCE, "rt", newline="") as f:
    pool = [r for r in csv.DictReader(f) if r["view"] == "classification" and r["split_b"] == "test"]


@lru_cache(maxsize=None)
def load(path):
    return np.asarray(Image.open(f"datasets/DAGM/{path}").convert("L"))


corr = np.array([np.corrcoef(load(r["file_a"]).ravel(), load(r["file_b"]).ravel())[0, 1]
                 for r in random.Random(SEED).sample(pool, SAMPLE)])

row = {"dataset": "DAGM", "view": "classification", "pairs": "phash-near, train-test and val-test",
       "pairs_available": len(pool), "pairs_sampled": SAMPLE, "seed": SEED,
       "corr_median": round(float(np.median(corr)), 4), "corr_max": round(float(corr.max()), 4),
       "source": SOURCE}
with open("results/integrity/dagm_near_correlation.csv", "w", newline="") as f:
    w = csv.DictWriter(f, row.keys(), lineterminator="\n")
    w.writeheader()
    w.writerow(row)
print(row)
