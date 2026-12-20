"""Compute study tables from local out-of-fold predictions.
The output directory is for local analysis. Use summarize.py for the aggregate tables.
Run with --outputs PATH_TO_OUTPUTS --dest NEW_DIRECTORY. Percentages use a 0-100 scale.
"""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations, permutations
from math import comb
from pathlib import Path

import numpy as np
import scipy
import sklearn
from decisions import assign, relax, audit_solver
from group_controls import group_controls
from ordering import diagnose, transitions

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--outputs",
    type=Path,
    default=Path("outputs"),
)
parser.add_argument("--dest", type=Path, required=True, help="Write new summary tables in this directory.")
args = parser.parse_args()
BASE, DEST = args.outputs, args.dest
if not __debug__:
    raise SystemExit("Run without -O to keep the consistency checks.")
DEST.mkdir(parents=True, exist_ok=True)
if any(DEST.iterdir()):
    raise SystemExit("Choose an empty output directory.")
COMMON = ["anger", "fear", "happiness", "neutral", "sadness", "surprise"]
CLASSES = {
    "BodEMODB": COMMON,
    "CASIA": COMMON,
    "EmoDB": ["anger", "boredom", "disgust", "fear", "happiness", "neutral", "sadness"],
}
WARP, DUAL, WHIS, TEMP, NORM = (
    "fused_all_warp",
    "fused_all",
    "token_transformer",
    "fused_all_nostats",
    "fused_all_nocmvn",
)
records, inputs = defaultdict(list), {}
dual_scores = {}


def track(f):
    inputs[f.relative_to(BASE).as_posix()] = hashlib.sha256(f.read_bytes()).hexdigest()
    return f


def add(file, **row):
    records[file].append(row)


def write():
    for name, rows in records.items():
        with (DEST / (name + ".csv")).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            for r in rows:
                w.writerow(
                    {
                        k: f"{v:.8f}" if isinstance(v, (float, np.floating)) else v
                        for k, v in r.items()
                    }
                )
    (DEST / "inputs.sha256").write_text("".join(f"{inputs[k]}  {k}\n" for k in sorted(inputs)))
    (DEST / "versions.txt").write_text(
        f"Python {sys.version.split()[0]}\nnumpy {np.__version__}\n"
        f"scipy {scipy.__version__}\nscikit-learn {sklearn.__version__}\n"
    )


def metrics(y, h, c):
    cm = np.bincount(c * y + h, minlength=c * c).reshape(c, c)
    n = cm.sum(1)
    ok = n > 0
    tp = cm.diagonal()
    return {
        "uar": 100 * (tp[ok] / n[ok]).mean(),
        "acc": 100 * tp.sum() / n.sum(),
        "f1": 100 * (2 * tp[ok] / (n + cm.sum(0))[ok]).mean(),
    }


def diff(x):
    return {
        "mean_pp": np.mean(x),
        "sd_pp": np.std(x),
        "lo_pp": np.min(x),
        "hi_pp": np.max(x),
        "wins": int((x > 1e-8).sum()),
        "ties": int((np.abs(x) <= 1e-8).sum()),
        "losses": int((x < -1e-8).sum()),
        "loo_min": min(np.delete(x, i).mean() for i in range(len(x))),
        "loo_max": max(np.delete(x, i).mean() for i in range(len(x))),
    }


with track(BASE / "manifest.csv").open() as stream:
    manifest = [r for r in csv.DictReader(stream) if r["dataset"] in CLASSES]
assert len(manifest) == len({r["uid"] for r in manifest}) == len({r["path"] for r in manifest})
assert Counter(r["dataset"] for r in manifest) == {"BodEMODB": 3000, "CASIA": 1200, "EmoDB": 535}


def data(d):
    rows = {r["uid"]: r for r in manifest if r["dataset"] == d}
    for r in rows.values():
        r["yi"] = CLASSES[d].index(r["label"])
    return rows


def load(d, run, k, rows):
    folder = BASE / "runs" / run / d / f"fold{k:02d}_seed0"
    meta = json.loads(track(folder / "result.json").read_text())
    with np.load(track(folder / "preds.npz"), allow_pickle=False) as z:
        test, val = z["uids"].tolist(), z["val_uids"].tolist()
        y, p = z["y_true"].astype(int), z["probs"].astype(float)
        vy = z["val_y_true"].astype(int)
        assert np.array_equal(p.argmax(1), z["y_pred"])
    assert meta["dataset"] == d and meta["fold"] == k and meta["seed"] == 0
    assert meta["selected_checkpoint"] == "best_ema" and meta["init_loaded"] == 0
    assert np.all(np.isfinite(p)) and p.min() > 0 and np.allclose(p.sum(1), 1, atol=1e-6)
    assert all(len(set(q)) == len(q) for q in (test, val)) and not set(test) & set(val)
    excluded = set(test + val)
    train = [i for i in rows if i not in excluded]
    assert [len(q) for q in (train, val, test)] == [
        meta["n_" + q] for q in ("train", "val", "test")
    ]
    group = "speaker"
    assert set(test) == {u for u, r in rows.items() if r[group] == meta["test_group"]}
    for ids, labs in ((test, y), (val, vy)):
        assert [rows[i]["yi"] for i in ids] == labs.tolist()
    tr, va, te = ({rows[i]["speaker"] for i in ids} for ids in (train, val, test))
    assert te.isdisjoint(tr | va)
    if d == "CASIA":
        assert tr == va and len(tr) == 3 and len(val) == 144
        assert set(Counter((rows[i]["speaker"], rows[i]["yi"]) for i in val).values()) == {8}
    else:
        assert tr.isdisjoint(va) and va == {sorted(tr | va)[k % len(tr | va)]}
    m = metrics(y, p.argmax(1), p.shape[1])
    assert np.allclose(
        [m["uar"], m["acc"], m["f1"]],
        [100 * meta["test"][n] for n in ["uar", "war", "f1_macro"]],
        atol=1e-6,
    )
    cfg = meta["cfg"]
    assert cfg["epochs"] == 100 and not cfg["use_tta"] and cfg["use_warp"] == (run == WARP)
    assert cfg["use_stats"] == (run != TEMP) and (cfg["input_norm"] == "none") == (run == NORM)
    assert (cfg.get("features") == "fused") == (run != WHIS)
    assert cfg["use_ema"] and cfg["use_prior_adjust"] and not cfg["use_proto"]
    add(
        "folds",
        corpus=d,
        run=run,
        fold=k,
        n_train=len(train),
        n_val=len(val),
        n_test=len(test),
        n_labels=len(set(y)),
        n_params=meta["n_params"],
        epoch=meta["best_epoch"],
        tau=meta["prior_tau"],
        **m,
    )
    return train, val, test, y, p




def grouped(d, k, run, ids, y, p):
    # Extract only the permitted prefix or numerical prompt; never use class fields.
    keys = [i.split("/")[-1] for i in ids]
    if d == "BodEMODB":
        keys = [s[:5] for s in keys]
    else:
        assert d == "CASIA" and set(keys) == set(map(str, range(201, 251)))
    # Randomise before assignment so a label-sorted manifest cannot break ties.
    rng = np.random.default_rng(4100 + 100 * int(d == "CASIA") + k)
    order = rng.permutation(len(ids))
    blocks = defaultdict(list)
    for i in order:
        blocks[keys[i]].append(i)
    assert len(blocks) == 50 and all(len(a) == 6 for a in blocks.values())
    g = np.array(list(blocks.values()))
    assert p.min() > 1.0e-12
    cost = -np.log(p)
    base = p.argmax(1)
    broad = np.empty_like(base)
    broad[order] = assign(cost[order], 50)
    local = np.empty_like(base)
    for ix in g:
        local[ix] = assign(cost[ix])
        assert np.array_equal(assign(cost[ix][::-1])[::-1], local[ix])
    assert np.all(np.sort(y[g], axis=1) == np.arange(6))  # scoring audit only

    # This equality holds on balanced test folds, even when predictions are skewed.
    def pct(x):
        return 100 * np.mean(x == y)

    for h in (base, broad, local):
        assert abs(pct(h) - metrics(y, h, 6)["uar"]) < 1e-7
    row = {"corpus": d, "run": run, "fold": k}
    add(
        "decoding",
        **row,
        independent=pct(base),
        counts=pct(broad),
        prompt=pct(local),
        exact_ind=int((base[g] == y[g]).all(1).sum()),
        exact_prompt=int((local[g] == y[g]).all(1).sum()),
        fixed=int(((base != y) & (local == y)).sum()),
        broken=int(((base == y) & (local != y)).sum()),
        changed_wrong=int(((base != y) & (local != y) & (base != local)).sum()),
        min_score=float(p.min()),
    )
    # Independent second check of all exact assignments against 6! possible labels.
    perms = np.array(list(permutations(range(6))))
    for ix in g:
        costs = cost[ix][np.arange(6), perms].sum(1)
        assert (costs == costs.min()).sum() == 1
        assert np.array_equal(perms[costs.argmin()], local[ix])
    add("ordering", **row, **diagnose(cost, y, g, local))
    if run == DUAL:
        dual_scores[d, k] = (ids, p)
    if run == TEMP:
        paired_ids, dual = dual_scores.pop((d, k))
        assert paired_ids == ids
        add("transitions", corpus=d, fold=k, **transitions(y, g, p, dual))
    if run in (TEMP, DUAL):
        # Use the same 100 permutations for both sides of the ablation.
        for rec in group_controls(g, cost, y, 8100 + 100 * int(d == "CASIA") + k, diagnostic=False):
            add("matched", **row, **rec)
    if run != WARP:
        return
    # Exhaustively delete renditions. The decoder sees no identities of missing classes.
    for m in range(1, 7):
        hits = tot = 0
        for ix in g:
            for sub in combinations(ix, m):
                ii = list(sub)
                hits += int((assign(cost[ii]) == y[ii]).sum())
                tot += m
        assert tot == 50 * comb(6, m) * m
        add("subsets", **row, m=m, correct=hits, appearances=tot, uar=100 * hits / tot)
        if m in [1, 6]:
            assert abs(100 * hits / tot - pct(base if m == 1 else local)) < 1e-8
    # Soft constraints and simple, quota-free log-score centering.
    for name, ii in [("speaker", order[None, :]), ("prompt", g)]:
        blockcost = cost[ii]
        centered = np.empty_like(base)
        centered[ii] = (blockcost - blockcost.mean(axis=1, keepdims=True)).argmin(2)
        add("center", **row, scope=name, uar=pct(centered))

    def sweep(ii, r):
        prev = 10**6
        for factor in (1, 2, 4, 8, 16, np.inf):
            h = np.empty_like(base)
            for jj in ii:
                h[jj] = relax(cost[jj], factor)
            missing = int(sum(6 - len(set(a)) for a in h[ii]))
            assert missing <= prev
            prev = missing
            add(
                "relax",
                **row,
                rep=r,
                factor="hard" if factor == np.inf else factor,
                uar=pct(h),
                repeated=missing,
            )
        return h

    assert np.array_equal(sweep(g, -1), local)
    # Corrupt metadata by uniformly re-partitioning within speaker.
    # The shuffles never condition on a label. Preserve the original 300 recordings.
    for r in range(100):
        sh = rng.permutation(len(ids)).reshape(50, 6)
        fake = sweep(sh, r)
        ceiling = sum(len(set(ys)) for ys in y[sh]) / 3
        assert pct(fake) <= ceiling + 1e-8
        add("shuffle", **row, rep=r, uar=pct(fake), perfect_score_ceiling=ceiling)
    for rec in group_controls(g, cost, y, 8100 + 100 * int(d == "CASIA") + k):
        add("controls", **row, **rec)
    for tag, h in [("independent", base), ("counts", broad), ("prompt", local)]:
        for j, name in enumerate(COMMON):
            add(
                "class_recall",
                **row,
                decision=tag,
                label=name,
                n=int((y == j).sum()),
                recall=100 * (h[y == j] == j).mean(),
            )


def main():
    audit_solver()
    for d, folds in [("BodEMODB", 10), ("CASIA", 4), ("EmoDB", 10)]:
        rows = data(d)
        runs = [WARP] if d == "EmoDB" else [WARP, DUAL, WHIS, TEMP, NORM]
        ref = {}
        for run in runs:
            seen = []
            for k in range(folds):
                fold = load(d, run, k, rows)
                _train, val, test, y, p = fold[:5]
                if k in ref:
                    assert ref[k] == (val, test)
                else:
                    ref[k] = (val, test)
                seen += test
                if d in ("CASIA", "BodEMODB"):
                    grouped(d, k, run, test, y, p)
            assert Counter(seen) == Counter(rows.keys())
            out = [r for r in records["folds"] if r["corpus"] == d and r["run"] == run]
            vals = np.array([r["uar"] for r in out])
            add(
                "acoustic",
                corpus=d,
                run=run,
                folds=folds,
                n=len(rows),
                mean=vals.mean(),
                sd=vals.std(),
                acc=np.mean([r["acc"] for r in out]),
                f1=np.mean([r["f1"] for r in out]),
            )
        if d != "EmoDB":

            def vector(t, d=d):
                return np.array(
                    [r["uar"] for r in records["folds"] if r["corpus"] == d and r["run"] == t]
                )

            for a, b in [(DUAL, WHIS), (DUAL, TEMP), (DUAL, NORM), (WARP, DUAL)]:
                add("paired", corpus=d, a=a, b=b, **diff(vector(a) - vector(b)))
        if d in ("CASIA", "BodEMODB"):
            for run in runs:
                dec = [r for r in records["decoding"] if r["corpus"] == d and r["run"] == run]
                vals = {
                    key: np.array([v[key] for v in dec])
                    for key in ("independent", "counts", "prompt")
                }
                add("by_head", corpus=d, run=run, **{key: v.mean() for key, v in vals.items()})
                if run != WARP:
                    continue
                for a, b in [
                    ("counts", "independent"),
                    ("prompt", "counts"),
                    ("prompt", "independent"),
                ]:
                    add("paired", corpus=d, a=a, b=b, **diff(vals[a] - vals[b]))
                r = (
                    np.array([v["uar"] for v in records["shuffle"] if v["corpus"] == d])
                    .reshape(folds, 100)
                    .mean(0)
                )
                add(
                    "negative",
                    corpus=d,
                    mean=r.mean(),
                    sd=r.std(),
                    lo=r.min(),
                    hi=r.max(),
                    theoretical_ceiling=100 * (1 - comb(250, 6) / comb(300, 6)),
                )
        print("Audited", d, len(rows), "items", len(runs) * folds, "records", flush=True)
    assert len(records["folds"]) == 80
    write()


if __name__ == "__main__":
    main()
