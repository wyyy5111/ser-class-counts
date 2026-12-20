"""CLI: extract frozen Whisper features for one or more corpora."""
from __future__ import annotations

import argparse
import time

from serloso.config import DATASET_ORDER
from serloso.extract import WhisperFeatureEncoder, extract_dataset, load_features
from serloso.manifest import load_manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DATASET_ORDER)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--chunk-size", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None, help="smoke-test only")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    rows_all = load_manifest()
    enc = WhisperFeatureEncoder(device=args.device)
    print(f"encoder on {enc.device} ({enc.dtype}), load {enc.load_s:.1f}s", flush=True)
    for ds in args.datasets:
        rows = [r for r in rows_all if r["dataset"] == ds]
        if args.limit:
            rows = rows[: args.limit]
        print(f"\n=== {ds}: {len(rows)} utterances ===", flush=True)
        t0 = time.time()
        extract_dataset(ds, rows, enc, chunk_size=args.chunk_size, batch_size=args.batch_size)
        tok, stat, ntok, meta = load_features(ds)
        print(
            f"{ds} done in {(time.time()-t0)/60:.1f} min  tokens{tok.shape} stats{stat.shape}",
            flush=True,
        )


if __name__ == "__main__":
    main()
