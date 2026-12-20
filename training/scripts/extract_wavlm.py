"""CLI: extract frozen WavLM-large features."""
from __future__ import annotations

import argparse

from serloso.config import DATASET_ORDER
from serloso.extract_wavlm import WavLMEncoder, extract_dataset, load_wavlm_features
from serloso.manifest import load_manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DATASET_ORDER)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--chunk-size", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    rows_all = load_manifest()
    enc = WavLMEncoder()
    print(f"WavLM on {enc.device} ({enc.dtype}), load {enc.load_s:.1f}s", flush=True)
    for ds in args.datasets:
        rows = [r for r in rows_all if r["dataset"] == ds]
        if args.limit:
            rows = rows[: args.limit]
        print(f"\n=== {ds}: {len(rows)} ===", flush=True)
        extract_dataset(ds, rows, enc, chunk_size=args.chunk_size, batch_size=args.batch_size)
        tok, st, nt, meta = load_wavlm_features(ds)
        print(f"{ds} done tokens{tok.shape} stats{st.shape}", flush=True)


if __name__ == "__main__":
    main()
