"""Frozen WavLM-large feature extraction (multi-layer, cached).

WavLM-large (24 layers, d=1024, 50 Hz) is a strong general SSL backbone for
paralinguistics.  We keep layers 6/12/18/24, pool to 32 tokens, and store
mean/std/max/min statistics, mirroring the Whisper cache so the same heads can
be reused.
"""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import FEAT_DIR, MAX_SEC, ROOT, WHISPER_DIR  # noqa: F401
from .extract import load_audio

WAVLM_DIR = ROOT / "models" / "wavlm-large"
WAVLM_LAYERS = [6, 12, 18, 24]
TOKEN_POOL = 32
VERSION = "wavlm-large-L6-12-18-24-T32-v1"


class WavLMEncoder:
    def __init__(self, device: str | None = None):
        from transformers import Wav2Vec2FeatureExtractor, WavLMModel

        if device is None:
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = torch.device(device)
        self.dtype = torch.float16 if self.device.type == "mps" else torch.float32
        t0 = time.time()
        self.model = WavLMModel.from_pretrained(
            str(WAVLM_DIR), dtype=self.dtype, low_cpu_mem_usage=True
        ).eval().to(self.device)
        self.fe = Wav2Vec2FeatureExtractor.from_pretrained(str(WAVLM_DIR))
        self.layers = list(WAVLM_LAYERS)
        self.load_s = time.time() - t0

    @torch.inference_mode()
    def encode(self, wavs: list[np.ndarray]):
        inputs = self.fe(
            wavs, sampling_rate=16000, return_tensors="pt",
            padding=True, return_attention_mask=True,
        )
        iv = inputs["input_values"].to(self.device, dtype=self.dtype)
        am = inputs["attention_mask"].to(self.device, dtype=self.dtype)
        # WavLM's HF padding-mask path has an off-by-one for some lengths;
        # batches are length-sorted, so we slice valid frames instead.
        out = self.model(iv, output_hidden_states=True)
        hs = out.hidden_states  # tuple: embedding + 24 layers
        lengths = inputs["attention_mask"].sum(-1)
        B = iv.shape[0]
        tok_out, stat_out, ntok_out = [], [], []
        valid_t = []
        for b in range(B):
            valid_t.append(int(max(1, min(10**9, (int(lengths[b]) - 400) // 320 + 1))))
        for li in self.layers:
            h = hs[li].float().cpu()  # (B,T,d)
            T = h.shape[1]
            tok_layer = torch.zeros(B, TOKEN_POOL, h.shape[-1], dtype=torch.float16)
            stat_layer = torch.zeros(B, 4, h.shape[-1], dtype=torch.float16)
            for b in range(B):
                t = int(max(1, min(T, valid_t[b])))
                v = h[b, :t].unsqueeze(0)
                pooled = F.adaptive_avg_pool1d(v.transpose(1, 2), TOKEN_POOL).transpose(1, 2)
                tok_layer[b] = pooled[0].half()
                stat_layer[b, 0] = v.mean(1)[0].half()
                stat_layer[b, 1] = v.std(1, unbiased=False)[0].half()
                stat_layer[b, 2] = v.max(1).values[0].half()
                stat_layer[b, 3] = v.min(1).values[0].half()
            tok_out.append(tok_layer)
            stat_out.append(stat_layer)
        return torch.stack(tok_out, dim=1), torch.stack(stat_out, dim=1), np.asarray(valid_t, dtype=np.int16)


def _chunk_path(ds: str, i: int) -> Path:
    return FEAT_DIR / f"{ds}_{VERSION}_c{i:04d}.npz"


def extract_dataset(ds: str, rows: list[dict], enc: WavLMEncoder, chunk_size=128, batch_size=4, log=print):
    n = len(rows)
    order = np.argsort([r["duration"] for r in rows])
    total = (n + chunk_size - 1) // chunk_size
    t0 = time.time()
    done = 0
    for ci in range(total):
        cp = _chunk_path(ds, ci)
        if cp.exists():
            done += 1
            continue
        idxs = order[ci * chunk_size : (ci + 1) * chunk_size]
        tok_buf, stat_buf, ntok_buf = [], [], []
        for b0 in range(0, len(idxs), batch_size):
            bidx = idxs[b0 : b0 + batch_size]
            wavs = [load_audio(ROOT / rows[int(j)]["path"]) for j in bidx]
            tok, stat, ntok = enc.encode(wavs)
            tok_buf.append(tok)
            stat_buf.append(stat)
            ntok_buf.append(ntok)
        tokens = torch.cat(tok_buf, 0).numpy()
        stats = torch.cat(stat_buf, 0).numpy()
        np.savez_compressed(cp, idx=np.asarray(idxs, np.int32), tokens=tokens, stats=stats,
                           n_tokens=np.concatenate(ntok_buf))
        done += 1
        log(f"[{ds}] chunk {done}/{total}  {(time.time()-t0)/60:.1f} min  "
            f"ETA {(time.time()-t0)/done*(total-done)/60:.1f} min")
    first = np.load(_chunk_path(ds, 0))
    _, L, T, d = first["tokens"].shape
    tokens_arr = np.zeros((n, L, T, d), dtype=np.float16)
    stats_arr = np.zeros((n, L, 4, d), dtype=np.float16)
    ntok_arr = np.zeros(n, dtype=np.int16)
    for ci in range(total):
        z = np.load(_chunk_path(ds, ci))
        idx = z["idx"]
        tokens_arr[idx] = z["tokens"]
        stats_arr[idx] = z["stats"]
        ntok_arr[idx] = z["n_tokens"]
    np.save(FEAT_DIR / f"{ds}_{VERSION}_tokens.npy", tokens_arr)
    np.save(FEAT_DIR / f"{ds}_{VERSION}_stats.npy", stats_arr)
    np.save(FEAT_DIR / f"{ds}_{VERSION}_ntok.npy", ntok_arr)
    meta = {
        "dataset": ds, "version": VERSION, "n": n, "layers": WAVLM_LAYERS,
        "token_pool": TOKEN_POOL, "d_in": int(d),
        "uids": [r["uid"] for r in rows], "speakers": [r["speaker"] for r in rows],
        "sessions": [r["session"] for r in rows], "labels": [r["label"] for r in rows],
        "durations": [r["duration"] for r in rows], "n_tokens": ntok_arr.tolist(),
        "paths": [r["path"] for r in rows],
    }
    (FEAT_DIR / f"{ds}_{VERSION}_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    for ci in range(total):
        _chunk_path(ds, ci).unlink(missing_ok=True)
    log(f"[{ds}] merged ({tokens_arr.shape}) in {(time.time()-t0)/60:.1f} min")


def load_wavlm_features(ds: str):
    tok = np.load(FEAT_DIR / f"{ds}_{VERSION}_tokens.npy")
    st = np.load(FEAT_DIR / f"{ds}_{VERSION}_stats.npy")
    ntok = np.load(FEAT_DIR / f"{ds}_{VERSION}_ntok.npy")
    meta = json.loads((FEAT_DIR / f"{ds}_{VERSION}_meta.json").read_text())
    return tok, st, ntok, meta
