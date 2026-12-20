"""Optional process-parallel fold execution (CPU)."""
from __future__ import annotations

from pathlib import Path

import torch

from .config import FEAT_DIR  # noqa: F401  (ensures paths exist)
from .data import build_fused_store, build_store
from .extract import load_features, load_prosody
from .losses import va_similarity
from .train import train_fold


def fold_worker(payload):
    """Each worker loads features and trains one fold."""
    ds, fold, cfg, out_dir, seed, init_state_path = payload
    torch.set_num_threads(2)
    kind = cfg.get("features", "whisper")
    if kind == "fused":
        store = build_fused_store(ds, all_streams=cfg.get("all_streams", False))
    else:
        tokens, stats, ntok, meta = load_features(ds, mmap=True, kind=kind)
        store = build_store(
            ds, meta, tokens, stats,
            prosody=load_prosody(ds) if kind == "whisper" else None,
        )
    from .config import va_matrix

    va_sim = va_similarity(torch.from_numpy(va_matrix(store.label_names)))
    init_state = None
    if init_state_path:
        init_state = torch.load(init_state_path, map_location="cpu", weights_only=True)["state_dict"]
    res = train_fold(
        store, fold, cfg, Path(out_dir), seed, va_sim, torch.device("cpu"),
        verbose=False, init_state=init_state,
    )
    return {
        "fold": fold.fold,
        "seed": seed,
        "uar": res["test"]["uar"],
        "war": res["test"]["war"],
        "seconds": res["seconds"],
    }
