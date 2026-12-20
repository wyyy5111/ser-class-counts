"""Frozen Whisper-large-v3 encoder feature extraction (multi-layer, cached).

Key points
----------
* Variable-length encoding: HF's WhisperEncoder insists on 30 s / 3000 mel
  frames.  We reproduce conv1/conv2 + the frozen sinusoidal position table and
  slice positions 0..T, so a 1.5 s clip costs ~1.5 s worth of tokens instead of
  30 s.  This is exact for the frozen position table and ~5-10x faster.
* We keep 32 temporal tokens per layer (adaptive average pooling) plus
  mean/std/max/min statistics over all raw tokens.
* Utterances longer than MAX_SEC are cropped around the maximum-energy window;
  all audio is peak-normalised and lightly trimmed.
* Chunked, resumable writes: re-running skips finished chunks.
"""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import (
    FEAT_DIR,
    ROOT,
    FEATURE_VERSION,
    MAX_SEC,
    PEAK_NORM,
    SAMPLE_RATE,
    TOKEN_POOL,
    WHISPER_DIR,
    WHISPER_LAYERS,
)

EPS = 1e-8


# ---------------------------------------------------------------------------
# Audio
# ---------------------------------------------------------------------------
def load_audio(path: Path, sr: int = SAMPLE_RATE, max_sec: float = MAX_SEC) -> np.ndarray:
    import librosa

    y, _ = librosa.load(str(path), sr=sr, mono=True, res_type="soxr_hq")
    if y.size == 0:
        return y.astype(np.float32)
    y = y.astype(np.float32, copy=False)
    peak = float(np.max(np.abs(y)))
    if peak > 0:
        y = y * (PEAK_NORM / peak)
    # Lightly remove leading/trailing near-silence; keep breaths and pauses.
    trimmed, _ = librosa.effects.trim(y, top_db=45)
    if trimmed.size >= sr * 0.2:
        y = trimmed
    max_samples = int(max_sec * sr)
    if y.size > max_samples:
        y = energy_crop(y, max_samples, sr)
    return y


def energy_crop(y: np.ndarray, max_samples: int, sr: int) -> np.ndarray:
    """Crop the maximum-energy window of length max_samples (25 ms frames)."""
    hop = 160  # 10 ms
    win = 400  # 25 ms
    n_frames = 1 + max(0, (len(y) - win) // hop)
    if n_frames <= 1:
        return y[:max_samples]
    # Cheap frame energy via strided view.
    idx = np.arange(win)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = y[idx]
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + EPS)
    smooth = max(1, int(0.4 / 0.01))  # 400 ms
    kernel = np.ones(smooth) / smooth
    rms_s = np.convolve(rms, kernel, mode="same")
    start = int(np.argmax(rms_s)) * hop
    start = min(start, len(y) - max_samples)
    return y[start : start + max_samples]


# ---------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------
class WhisperFeatureEncoder:
    def __init__(self, device: str | None = None, dtype=torch.float16):
        from transformers import WhisperFeatureExtractor, WhisperModel

        if device is None:
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = torch.device(device)
        self.dtype = dtype if self.device.type == "mps" else torch.float32

        t0 = time.time()
        model = WhisperModel.from_pretrained(
            str(WHISPER_DIR), dtype=self.dtype, low_cpu_mem_usage=True
        )
        self.encoder = model.encoder.eval().to(self.device)
        # The decoder is not needed and costs ~1 GB.
        try:
            del model.decoder
            del model.proj_out
        except AttributeError:
            pass
        del model
        gc.collect()
        if self.device.type == "mps":
            torch.mps.empty_cache()

        fe = WhisperFeatureExtractor.from_pretrained(str(WHISPER_DIR))
        self.mel_filters = torch.from_numpy(np.asarray(fe.mel_filters)).float().T.contiguous()
        self.hann = torch.hann_window(400)
        self.layers = list(WHISPER_LAYERS)
        self.load_s = time.time() - t0

    # -- frontend ---------------------------------------------------------
    def logmel(self, y: torch.Tensor) -> torch.Tensor:
        """y: float32 1-D on CPU -> normalised log-mel (128, F) on CPU."""
        stft = torch.stft(
            y,
            n_fft=400,
            hop_length=160,
            window=self.hann,
            return_complex=True,
            center=True,
        )
        mag = stft[..., :-1].abs() ** 2
        mel = self.mel_filters @ mag
        log = torch.clamp(mel, min=1e-10).log10()
        log = torch.maximum(log, log.max() - 8.0)
        return (log + 4.0) / 4.0

    @torch.inference_mode()
    def encode(self, mels: torch.Tensor, valid_tokens: list[int]):
        """mels: (B,128,F) padded to even F.  Returns tokens/stats per layer."""
        enc = self.encoder
        x = F.gelu(enc.conv1(mels))
        x = F.gelu(enc.conv2(x))  # (B, d, T)
        x = x.permute(0, 2, 1)
        T = x.shape[1]
        if T > enc.embed_positions.num_embeddings:
            raise ValueError(f"sequence of {T} tokens exceeds Whisper positions")
        h = x + enc.embed_positions.weight[:T].to(dtype=x.dtype)

        wanted = set(self.layers)
        collected: dict[int, torch.Tensor] = {}
        for i, layer in enumerate(enc.layers, start=1):
            h = layer(h, attention_mask=None)
            if i in wanted:
                collected[i] = h

        B = h.shape[0]
        tok_out, stat_out, ntok_out = [], [], []
        # Stats over raw tokens (per utterance, per layer).
        for li, layer_idx in enumerate(self.layers):
            # MPS adaptive_avg_pool1d requires divisible sizes; do the pooling
            # and statistics on CPU (a small transfer compared to the encoder).
            hs = collected[layer_idx].float().cpu()  # (B,T,d) float32 CPU
            tok_layer = torch.zeros(B, TOKEN_POOL, hs.shape[-1], dtype=torch.float16)
            stat_layer = torch.zeros(B, 4, hs.shape[-1], dtype=torch.float16)
            for b in range(B):
                t = max(1, min(int(valid_tokens[b]), T))
                v = hs[b, :t].unsqueeze(0)  # (1,T,d)
                pooled = F.adaptive_avg_pool1d(v.transpose(1, 2), TOKEN_POOL).transpose(1, 2)
                tok_layer[b] = pooled[0].half().cpu()
                stat_layer[b, 0] = v.mean(dim=1)[0].half().cpu()
                stat_layer[b, 1] = v.std(dim=1, unbiased=False)[0].half().cpu()
                stat_layer[b, 2] = v.max(dim=1).values[0].half().cpu()
                stat_layer[b, 3] = v.min(dim=1).values[0].half().cpu()
                ntok_out.append(t)
            tok_out.append(tok_layer)
            stat_out.append(stat_layer)
        tokens = torch.stack(tok_out, dim=1)  # (B, L, T, d)  CPU fp16
        stats = torch.stack(stat_out, dim=1)  # (B, L, 4, d) CPU fp16
        return tokens, stats, np.asarray([min(v, T) for v in valid_tokens], dtype=np.int16)


# ---------------------------------------------------------------------------
# Dataset-level extraction
# ---------------------------------------------------------------------------
def _chunk_path(ds: str, i: int) -> Path:
    return FEAT_DIR / f"{ds}_{FEATURE_VERSION}_c{i:04d}.npz"


def extract_dataset(
    ds: str,
    rows: list[dict],
    encoder: WhisperFeatureEncoder,
    chunk_size: int = 128,
    batch_size: int = 8,
    log=print,
):
    """Extract and cache features for one corpus.  Resumable per chunk."""
    meta_path = FEAT_DIR / f"{ds}_{FEATURE_VERSION}_meta.json"
    n = len(rows)
    order = np.argsort([r["duration"] for r in rows])  # length-sorted batches
    total_chunks = (n + chunk_size - 1) // chunk_size
    t_start = time.time()
    done = 0

    # Map each chunk -> contiguous slice of the *original* order, but process
    # in duration-sorted order to minimise padding.  We simply group the sorted
    # index list into chunks; stored idx keeps the original row index.
    for ci in range(total_chunks):
        cp = _chunk_path(ds, ci)
        if cp.exists():
            done += 1
            continue
        idxs = order[ci * chunk_size : (ci + 1) * chunk_size]
        tok_buf, stat_buf, ntok_buf = [], [], []
        for b0 in range(0, len(idxs), batch_size):
            bidx = idxs[b0 : b0 + batch_size]
            mels, valid = [], []
            for j in bidx:
                y = load_audio(ROOT / rows[int(j)]["path"])
                yt = torch.from_numpy(y)
                if yt.numel() < 1600:
                    yt = torch.nn.functional.pad(yt, (0, 1600 - yt.numel()))
                m = encoder.logmel(yt)
                if m.shape[-1] % 2:
                    m = m[..., :-1]
                valid.append(m.shape[-1] // 2)
                mels.append(m.cpu())
            pad_f = max(m.shape[-1] for m in mels)
            mel_batch = torch.zeros(len(mels), 128, pad_f)
            for k, m in enumerate(mels):
                mel_batch[k, :, : m.shape[-1]] = m
            tok, stat, ntok = encoder.encode(
                mel_batch.to(encoder.device, dtype=encoder.dtype), valid
            )
            tok_buf.append(tok)
            stat_buf.append(stat)
            ntok_buf.append(ntok)

        tokens = torch.cat(tok_buf, dim=0).numpy()
        stats = torch.cat(stat_buf, dim=0).numpy()
        n_tokens = np.concatenate(ntok_buf)
        np.savez_compressed(
            cp, idx=np.asarray(idxs, dtype=np.int32), tokens=tokens, stats=stats, n_tokens=n_tokens
        )
        done += 1
        elapsed = time.time() - t_start
        per = elapsed / max(1, done)
        eta = per * (total_chunks - done)
        log(
            f"[{ds}] chunk {done}/{total_chunks}  {len(idxs)} utts  "
            f"{elapsed/60:.1f} min elapsed  ETA {eta/60:.1f} min"
        )

    # Merge chunks into contiguous arrays.
    first = np.load(_chunk_path(ds, 0))
    _, n_layers, n_tok, d_model = first["tokens"].shape
    tokens_arr = np.zeros((n, n_layers, n_tok, d_model), dtype=np.float16)
    stats_arr = np.zeros((n, n_layers, 4, d_model), dtype=np.float16)
    n_tokens_arr = np.zeros(n, dtype=np.int16)
    for ci in range(total_chunks):
        z = np.load(_chunk_path(ds, ci))
        idx = z["idx"]
        tokens_arr[idx] = z["tokens"]
        stats_arr[idx] = z["stats"]
        n_tokens_arr[idx] = z["n_tokens"]
    np.save(FEAT_DIR / f"{ds}_{FEATURE_VERSION}_tokens.npy", tokens_arr)
    np.save(FEAT_DIR / f"{ds}_{FEATURE_VERSION}_stats.npy", stats_arr)
    np.save(FEAT_DIR / f"{ds}_{FEATURE_VERSION}_ntok.npy", n_tokens_arr)

    meta = {
        "dataset": ds,
        "version": FEATURE_VERSION,
        "n": n,
        "layers": WHISPER_LAYERS,
        "token_pool": TOKEN_POOL,
        "uids": [r["uid"] for r in rows],
        "speakers": [r["speaker"] for r in rows],
        "sessions": [r["session"] for r in rows],
        "labels": [r["label"] for r in rows],
        "durations": [r["duration"] for r in rows],
        "n_tokens": n_tokens_arr.tolist(),
        "paths": [r["path"] for r in rows],
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    # Remove chunks to save disk (arrays are now merged).
    for ci in range(total_chunks):
        _chunk_path(ds, ci).unlink(missing_ok=True)
    log(f"[{ds}] merged -> {meta_path.parent} ({(time.time()-t_start)/60:.1f} min)")
    return meta


def load_features(ds: str, mmap: bool = False, kind: str = "whisper"):
    if kind == "wavlm":
        from .extract_wavlm import load_wavlm_features

        return load_wavlm_features(ds)
    tokens = np.load(FEAT_DIR / f"{ds}_{FEATURE_VERSION}_tokens.npy", mmap_mode="r" if mmap else None)
    stats = np.load(FEAT_DIR / f"{ds}_{FEATURE_VERSION}_stats.npy", mmap_mode="r" if mmap else None)
    ntok = np.load(FEAT_DIR / f"{ds}_{FEATURE_VERSION}_ntok.npy")
    meta = json.loads((FEAT_DIR / f"{ds}_{FEATURE_VERSION}_meta.json").read_text())
    return tokens, stats, ntok, meta


def load_prosody(ds: str):
    """Optional eGeMAPS-lite features, aligned with the manifest order."""
    p = FEAT_DIR / f"{ds}_prosody.npy"
    return np.load(p) if p.exists() else None
