"""Run a matrix of experiments (resumable)."""
from __future__ import annotations

import argparse
import sys

from serloso.config import DATASET_ORDER
from serloso.presets import PRESETS
from serloso.runner import run_dataset, run_logreg
from serloso.utils import pick_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", nargs="+", required=True)
    ap.add_argument("--datasets", nargs="+", default=DATASET_ORDER)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--folds", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--init", default=None, help="cross-corpus checkpoint template, {ds} substituted")
    args = ap.parse_args()

    device = pick_device(args.device)
    print(f"device={device} exps={args.exps} datasets={args.datasets} seeds={args.seeds}", flush=True)
    for exp in args.exps:
        if exp not in PRESETS:
            print(f"unknown preset {exp}", file=sys.stderr)
            continue
        cfg = dict(PRESETS[exp])
        cfg["epochs"] = args.epochs
        for ds in args.datasets:
            if exp == "logreg":
                run_logreg(ds)
            else:
                init_path = args.init.format(ds=ds) if args.init else None
                run_dataset(
                    ds, exp, cfg, args.seeds, device,
                    resume=not args.no_resume, folds_limit=args.folds,
                    workers=(args.workers if device.type == "cpu" else 1),
                    init_state_path=init_path,
                )


if __name__ == "__main__":
    main()
