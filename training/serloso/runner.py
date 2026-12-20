"""Run one or more LOSO experiments and aggregate the results."""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from .config import (
    DATASETS,
    RESULT_DIR,
    RUN_DIR,
    TABLE_DIR,
    va_matrix,
)
from .data import build_fused_store, build_store
from .extract import load_features, load_prosody
from .metrics import bootstrap_uar_ci, compute_metrics, pool_predictions, summarize_folds
from .presets import PRESETS
from .splits import make_folds, make_random_folds
from .train import merge_cfg, train_fold
from .utils import fmt_seconds, json_dump, pick_device, set_seed

CSV_FIELDS = [
    "exp", "dataset", "seed", "n_folds", "uar_mean", "uar_std", "war_mean", "war_std",
    "f1_mean", "ece_mean", "pooled_uar", "pooled_war", "pooled_f1", "ci_lo", "ci_hi",
    "n_params", "seconds",
]


def _append_csv(row: dict, path: Path = TABLE_DIR / "runs.csv"):
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if not exists:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in CSV_FIELDS})


def build_folds_with_cfg(store, ds, cfg, seed=0):
    info = DATASETS[ds]
    if cfg.get("split_by") == "random":
        return make_random_folds(ds, store.labels, store.speakers, n_folds=cfg.get("n_folds", 5), seed=seed)
    return make_folds(
        ds,
        store.labels,
        store.speakers,
        store.sessions,
        split_by=cfg.get("split_by") or info["split_by"],
        inner_val=cfg.get("inner_val") or ("speaker" if info["split_by"] == "speaker" else "speaker"),
        seed=seed,
    )


def run_dataset(
    ds: str, exp: str, cfg: dict, seeds: list[int], device, resume=True,
    folds_limit=None, verbose=True, workers: int = 1, init_state_path=None,
):
    kind = cfg.get("features", "whisper")
    if kind == "fused":
        store = build_fused_store(ds, all_streams=cfg.get("all_streams", False))
    else:
        tokens, stats, ntok, meta = load_features(ds, kind=kind)
        store = build_store(ds, meta, tokens, stats, prosody=load_prosody(ds) if kind == "whisper" else None)
    n_classes = len(store.label_names)
    from .losses import va_similarity

    va_sim = va_similarity(torch.from_numpy(va_matrix(store.label_names))).to(device)
    folds = build_folds_with_cfg(store, ds, cfg)
    if folds_limit:
        folds = folds[:folds_limit]
    if verbose:
        print(f"\n### {ds}: {len(folds)} folds, {n_classes} classes, {store.n} utts", flush=True)

    tasks = []
    for seed in seeds:
        for fold in folds:
            out_dir = RUN_DIR / exp / ds / f"fold{fold.fold:02d}_seed{seed}"
            if resume and (out_dir / "result.json").exists():
                continue
            tasks.append((fold, seed, out_dir))

    if workers > 1 and len(tasks) > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        from .parallel import fold_worker

        payloads = [(ds, fold, cfg, str(out_dir), seed, init_state_path) for fold, seed, out_dir in tasks]
        with ProcessPoolExecutor(max_workers=min(workers, len(payloads))) as ex:
            futs = {ex.submit(fold_worker, p): p for p in payloads}
            for fut in as_completed(futs):
                r = fut.result()
                if verbose:
                    print(
                        f"  [{exp}] {ds} fold {r['fold']} seed {r['seed']} "
                        f"UAR {r['uar']:.4f} WAR {r['war']:.4f} ({r['seconds']:.0f}s)",
                        flush=True,
                    )
    else:
        for fold, seed, out_dir in tasks:
            if verbose:
                print(
                    f"  [{exp}] {ds} fold {fold.fold} test={fold.test_group} "
                    f"({fold.summary()['n_train']}/{fold.summary()['n_val']}/{fold.summary()['n_test']}) seed={seed}",
                    flush=True,
                )
            t0 = time.time()
            init_state = None
            if init_state_path:
                init_state = torch.load(init_state_path, map_location="cpu", weights_only=True)["state_dict"]
            res = train_fold(store, fold, cfg, out_dir, seed, va_sim, device, verbose=verbose,
                             init_state=init_state)
            if verbose:
                print(
                    f"    -> test UAR {res['test']['uar']:.4f} WAR {res['test']['war']:.4f} "
                    f"({fmt_seconds(time.time()-t0)}, {res['seconds']:.1f}s)",
                    flush=True,
                )

    # ----- aggregate -----
    aggregate(ds, exp, seeds, n_classes, folds, verbose=verbose)
    del store
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()


def aggregate(ds: str, exp: str, seeds: list[int], n_classes: int, folds, verbose=True):
    per_seed = {}
    for seed in seeds:
        fold_results = []
        for fold in folds:
            p = RUN_DIR / exp / ds / f"fold{fold.fold:02d}_seed{seed}" / "result.json"
            if p.exists():
                fold_results.append(json.loads(p.read_text()))
        if not fold_results:
            continue
        summary = summarize_folds([r["test"] for r in fold_results])
        y_true, y_pred, probs = [], [], []
        for fold in folds:
            pp = RUN_DIR / exp / ds / f"fold{fold.fold:02d}_seed{seed}" / "preds.npz"
            if not pp.exists():
                continue
            z = np.load(pp)
            y_true.append(z["y_true"])
            y_pred.append(z["probs"].argmax(1))
            probs.append(z["probs"])
        if y_true:
            if probs:
                y_true_c = np.concatenate(y_true)
                y_pred_c = np.concatenate(y_pred)
                probs_c = np.concatenate(probs)
                pooled = compute_metrics(y_true_c, y_pred_c, probs_c, n_classes)
                ci = bootstrap_uar_ci(y_true_c, y_pred_c, seed=seed)
            else:
                pooled, ci = None, (float("nan"), float("nan"))
        else:
            pooled, ci = None, (float("nan"), float("nan"))

        n_params = int(np.mean([r["n_params"] for r in fold_results]))
        seconds = float(np.sum([r["seconds"] for r in fold_results]))
        out = {
            "exp": exp,
            "dataset": ds,
            "seed": seed,
            "summary": summary,
            "pooled": pooled,
            "ci95": ci,
            "folds": [r["test"] for r in fold_results],
            "best_epochs": [r["best_epoch"] for r in fold_results],
            "n_params": n_params,
            "seconds": seconds,
        }
        per_seed[seed] = out
        json_dump(out, RESULT_DIR / f"{exp}_{ds}_seed{seed}.json")
        _append_csv(
            {
                "exp": exp, "dataset": ds, "seed": seed,
                "n_folds": summary["n_folds"],
                "uar_mean": summary["uar_mean"], "uar_std": summary["uar_std"],
                "war_mean": summary["war_mean"], "war_std": summary["war_std"],
                "f1_mean": summary["f1_macro_mean"], "ece_mean": summary["ece_mean"],
                "pooled_uar": pooled["uar"] if pooled else float("nan"),
                "pooled_war": pooled["war"] if pooled else float("nan"),
                "pooled_f1": pooled["f1_macro"] if pooled else float("nan"),
                "ci_lo": ci[0], "ci_hi": ci[1],
                "n_params": n_params, "seconds": seconds,
            }
        )
        if verbose:
            print(
                f"  [{exp}] {ds} seed {seed}: UAR {summary['uar_mean']*100:.2f}±{summary['uar_std']*100:.2f} "
                f"WAR {summary['war_mean']*100:.2f} pooled-UAR {pooled['uar']*100:.2f} "
                f"CI [{ci[0]*100:.2f},{ci[1]*100:.2f}]",
                flush=True,
            )

    # Multi-seed ensemble (average probabilities per fold).
    if len(per_seed) >= 2:
        y_true, y_pred, probs = [], [], []
        ok = True
        for fold in folds:
            ps = []
            for seed in seeds:
                pp = RUN_DIR / exp / ds / f"fold{fold.fold:02d}_seed{seed}" / "preds.npz"
                if not pp.exists():
                    ok = False
                    continue
                ps.append(np.load(pp))
            if not ok:
                continue
            y_true.append(ps[0]["y_true"])
            p = np.mean([x["probs"] for x in ps], axis=0)
            probs.append(p)
            y_pred.append(p.argmax(1))
        if ok and y_true:
            ens = compute_metrics(np.concatenate(y_true), np.concatenate(y_pred), np.concatenate(probs), n_classes)
            out = {
                "exp": exp, "dataset": ds, "seed": "ensemble",
                "summary": per_seed[seeds[0]]["summary"] if len(per_seed) else {},
                "pooled": ens, "ensemble_seeds": list(per_seed.keys()),
            }
            json_dump(out, RESULT_DIR / f"{exp}_{ds}_ensemble.json")
            if verbose:
                print(f"  [{exp}] {ds} ensemble: pooled UAR {ens['uar']*100:.2f}", flush=True)

    # Combined across seeds file
    json_dump(
        {
            "exp": exp,
            "dataset": ds,
            "seeds": list(per_seed.keys()),
            "results": per_seed,
        },
        RESULT_DIR / f"{exp}_{ds}.json",
    )


# ---------------------------------------------------------------------------
# Logistic-regression baseline on last-layer mean/std stats
# ---------------------------------------------------------------------------
def run_logreg(ds: str, seeds=(0,), device=None, verbose=True):
    from sklearn.linear_model import LogisticRegression

    kind = cfg.get("features", "whisper")
    if kind == "fused":
        store = build_fused_store(ds, all_streams=cfg.get("all_streams", False))
    else:
        tokens, stats, ntok, meta = load_features(ds, kind=kind)
        store = build_store(ds, meta, tokens, stats, prosody=load_prosody(ds) if kind == "whisper" else None)
    features = stats[:, -1, :2, :].reshape(store.n, -1).astype(np.float32)
    folds = build_folds_with_cfg(store, ds, {"model": "logreg"})
    exp = "logreg"
    for fold in folds:
        y_tr = store.labels[fold.train_idx]
        mu = features[fold.train_idx].mean(0)
        sd = features[fold.train_idx].std(0) + 1e-6
        Xtr = (features[fold.train_idx] - mu) / sd
        Xv = (features[fold.val_idx] - mu) / sd
        Xte = (features[fold.test_idx] - mu) / sd
        clf = LogisticRegression(
            C=1.0, max_iter=3000, class_weight="balanced", n_jobs=-1
        )
        clf.fit(Xtr, y_tr)
        prob = clf.predict_proba(Xte)
        # align columns to the full class space
        full = np.zeros((len(Xte), len(store.label_names)), dtype=np.float32)
        full[:, clf.classes_] = prob
        pred = full.argmax(1)
        m = compute_metrics(store.labels[fold.test_idx], pred, full, len(store.label_names))
        out_dir = RUN_DIR / exp / ds / f"fold{fold.fold:02d}_seed0"
        out_dir.mkdir(parents=True, exist_ok=True)
        json_dump(
            {"dataset": ds, "fold": fold.fold, "seed": 0, "test": m, "n_params": int(Xtr.shape[1]),
             "seconds": float("nan"), "best_epoch": 0, "cfg": {"model": "logreg"}},
            out_dir / "result.json",
        )
        np.savez_compressed(
            out_dir / "preds.npz",
            uids=np.asarray([store.uids[i] for i in fold.test_idx]),
            y_true=store.labels[fold.test_idx],
            y_pred=pred,
            probs=full,
            speakers=store.speakers[fold.test_idx],
        )
        if verbose:
            print(f"  [{exp}] {ds} fold {fold.fold} UAR {m['uar']:.4f}", flush=True)
    aggregate(ds, exp, [0], len(store.label_names), folds, verbose=verbose)


if __name__ == "__main__":
    # quick manual run
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="casper")
    ap.add_argument("--datasets", nargs="+", default=["EmoDB"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--folds", type=int, default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    cfg = dict(PRESETS[args.preset])
    cfg["epochs"] = args.epochs
    dev = pick_device(args.device)
    for ds in args.datasets:
        if args.preset == "logreg":
            run_logreg(ds)
        else:
            run_dataset(ds, args.preset, cfg, args.seeds, dev, resume=True, folds_limit=args.folds)
