"""Quick linear probe of each Whisper layer (LOSO ridge classifier)."""
from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import RidgeClassifier

from serloso.config import DATASETS, FEAT_DIR, TABLE_DIR
from serloso.data import build_store
from serloso.extract import load_features
from serloso.metrics import compute_metrics
from serloso.splits import make_folds

LAYERS = [8, 16, 24, 32]


def probe_dataset(ds: str, rows: list[dict] | None = None):
    tokens, stats, ntok, meta = load_features(ds)
    store = build_store(ds, meta, tokens, stats)
    folds = make_folds(
        ds, store.labels, store.speakers, store.sessions,
        split_by=DATASETS[ds]["split_by"], inner_val="speaker",
    )
    results = []
    variants = {f"L{l}": stats[:, i, :2, :].reshape(store.n, -1) for i, l in enumerate(LAYERS)}
    variants["all"] = stats[:, :, :2, :].reshape(store.n, -1)
    for name, X in variants.items():
        X = X.astype(np.float32)
        uars, wars = [], []
        t0 = time.time()
        for f in folds:
            mu = X[f.train_idx].mean(0)
            sd = X[f.train_idx].std(0) + 1e-6
            clf = RidgeClassifier(alpha=10.0, class_weight="balanced")
            clf.fit((X[f.train_idx] - mu) / sd, store.labels[f.train_idx])
            p = clf.predict((X[f.test_idx] - mu) / sd)
            m = compute_metrics(store.labels[f.test_idx], p, n_classes=len(store.label_names))
            uars.append(m["uar"])
            wars.append(m["war"])
        row = {
            "dataset": ds,
            "variant": name,
            "dim": X.shape[1],
            "uar_mean": float(np.mean(uars)),
            "uar_std": float(np.std(uars)),
            "war_mean": float(np.mean(wars)),
            "n_folds": len(folds),
            "seconds": time.time() - t0,
        }
        results.append(row)
        print(f"{ds:9s} {name:4s} dim={X.shape[1]:5d} UAR {row['uar_mean']*100:5.2f}±{row['uar_std']*100:4.2f}", flush=True)
        if rows is not None:
            rows.append(row)
    return results


def main(datasets):
    rows: list[dict] = []
    for ds in datasets:
        probe_dataset(ds, rows)
    out = TABLE_DIR / "layer_probe.csv"
    exists = out.exists()
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if not exists:
            w.writeheader()
        w.writerows(rows)
    print("saved", out)


if __name__ == "__main__":
    import argparse

    from serloso.config import DATASET_ORDER

    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DATASET_ORDER)
    args = ap.parse_args()
    main(args.datasets)
