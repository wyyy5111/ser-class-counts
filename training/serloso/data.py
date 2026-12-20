"""Batching, class-balanced sampling, feature standardisation, augmentations."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .config import DATASETS, TOKEN_POOL


@dataclass
class FeatureStore:
    tokens: np.ndarray      # [N, L, T, D] fp16
    stats: np.ndarray       # [N, L, 4, D] fp16
    labels: np.ndarray      # [N] int64
    speakers: np.ndarray    # [N] str
    sessions: np.ndarray    # [N] str
    uids: list[str]
    label_names: list[str]
    prosody: np.ndarray | None = None

    @property
    def n(self) -> int:
        return len(self.labels)

    @property
    def n_layers(self) -> int:
        return self.tokens.shape[1]

    @property
    def token_pool(self) -> int:
        return self.tokens.shape[2]

    @property
    def dim(self) -> int:
        return self.tokens.shape[3]


def build_store(
    ds: str, meta: dict, tokens: np.ndarray, stats: np.ndarray, prosody: np.ndarray | None = None
) -> FeatureStore:
    classes = list(DATASETS[ds]["classes"])
    l2i = {c: i for i, c in enumerate(classes)}
    labels = np.asarray([l2i[l] for l in meta["labels"]], dtype=np.int64)
    return FeatureStore(
        tokens=tokens,
        stats=stats,
        labels=labels,
        speakers=np.asarray(meta["speakers"]),
        sessions=np.asarray(meta["sessions"]),
        uids=meta["uids"],
        label_names=classes,
        prosody=prosody,
    )


# ---------------------------------------------------------------------------
# Batches
# ---------------------------------------------------------------------------
def make_batch(
    store: FeatureStore,
    idx: np.ndarray,
    device: torch.device,
    stats_mu: torch.Tensor | None = None,
    stats_sd: torch.Tensor | None = None,
    with_labels: bool = True,
    prosody_mu: torch.Tensor | None = None,
    prosody_sd: torch.Tensor | None = None,
    with_tokens: bool = True,
):
    tok = torch.from_numpy(store.tokens[idx].astype(np.float32)).to(device) if with_tokens else None
    st = torch.from_numpy(store.stats[idx].astype(np.float32)).to(device)
    if stats_mu is not None:
        st = (st - stats_mu.to(device)) / stats_sd.to(device)
    out = {
        "tokens": tok,
        "stats": st,
        "idx": torch.as_tensor(idx, dtype=torch.long, device=device),
    }
    if store.prosody is not None:
        p = torch.from_numpy(store.prosody[idx].astype(np.float32)).to(device)
        if prosody_mu is not None:
            p = (p - prosody_mu.to(device)) / prosody_sd.to(device)
        out["prosody"] = p.clamp(-5.0, 5.0)
    if with_labels:
        out["y"] = torch.as_tensor(store.labels[idx], dtype=torch.long, device=device)
    return out


def stats_norm_params(store: FeatureStore, train_idx: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    x = store.stats[train_idx].astype(np.float32)
    mu = x.mean(axis=0)
    sd = x.std(axis=0) + 1e-6
    return torch.from_numpy(mu), torch.from_numpy(sd)


def prosody_norm_params(store: FeatureStore, train_idx: np.ndarray):
    if store.prosody is None:
        return None, None
    x = store.prosody[train_idx].astype(np.float32)
    mu = x.mean(axis=0)
    sd = x.std(axis=0) + 1e-3
    return torch.from_numpy(mu), torch.from_numpy(sd)


# ---------------------------------------------------------------------------
# Class- and speaker-balanced batch sampler
# ---------------------------------------------------------------------------
class BalancedBatchSampler:
    """Every batch contains all classes; within a class, speakers are uniform.

    Sampling groups are (speaker, class) pairs, so a speaker with 50 samples does
    not dominate a speaker with 1 sample.  Duplicates inside one batch are
    avoided while possible.
    """

    def __init__(
        self,
        labels: np.ndarray,
        speakers: np.ndarray,
        batch_size: int,
        seed: int = 0,
        speaker_balanced: bool = True,
    ):
        self.labels = labels
        self.speakers = speakers
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)
        self.speaker_balanced = speaker_balanced
        self.classes = np.unique(labels)
        self.groups: dict[int, list[np.ndarray]] = {}
        for c in self.classes:
            if speaker_balanced:
                keys = sorted(set(speakers[labels == c].tolist()))
                self.groups[int(c)] = [np.where((labels == c) & (speakers == k))[0] for k in keys]
            else:
                self.groups[int(c)] = [np.where(labels == c)[0]]
        self.n = len(labels)
        self.steps = int(np.ceil(self.n / batch_size))

    def __len__(self):
        return self.steps

    def __iter__(self):
        C = len(self.classes)
        for _ in range(self.steps):
            alloc = np.full(C, self.batch_size // C, dtype=int)
            alloc[: self.batch_size % C] += 1
            order = self.rng.permutation(C)
            batch: list[int] = []
            for ci in order:
                c = int(self.classes[ci])
                groups = self.groups[c]
                picks: list[int] = []
                tries = 0
                while len(picks) < alloc[ci] and tries < 50:
                    g = groups[int(self.rng.integers(len(groups)))]
                    cand = int(g[int(self.rng.integers(len(g)))])
                    if cand not in picks:
                        picks.append(cand)
                    tries += 1
                # Fill any remaining slots with replacement.
                while len(picks) < alloc[ci]:
                    g = groups[int(self.rng.integers(len(groups)))]
                    picks.append(int(g[int(self.rng.integers(len(g)))]))
                batch.extend(picks)
            self.rng.shuffle(batch)
            yield np.asarray(batch, dtype=np.int64)


def sequential_batches(n: int, batch_size: int, seed: int = 0, shuffle: bool = False):
    rng = np.random.default_rng(seed)
    order = rng.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, batch_size):
        yield order[i : i + batch_size]


# ---------------------------------------------------------------------------
# Augmentations (on token tensors [B, L, T, D])
# ---------------------------------------------------------------------------
def spec_augment(tokens: torch.Tensor, p_time=0.5, p_feat=0.5, max_time_frac=0.2, max_feat=128):
    B, L, T, D = tokens.shape
    out = tokens.clone()
    for b in range(B):
        if torch.rand(1).item() < p_time:
            n = int(torch.randint(1, 3, (1,)).item())
            for _ in range(n):
                w = int(torch.randint(1, max(2, int(T * max_time_frac)), (1,)).item())
                s = int(torch.randint(0, max(1, T - w), (1,)).item())
                out[b, :, s : s + w, :] = 0.0
        if torch.rand(1).item() < p_feat:
            n = int(torch.randint(1, 4, (1,)).item())
            for _ in range(n):
                w = int(torch.randint(16, max_feat, (1,)).item())
                s = int(torch.randint(0, max(1, D - w), (1,)).item())
                out[b, :, :, s : s + w] = 0.0
    return out


def mixstyle_tokens(tokens: torch.Tensor, p: float = 0.5, alpha: float = 0.2) -> torch.Tensor:
    """Counterfactual style intervention: swap per-utterance temporal mean/std.

    tokens: [B,L,T,D].  Statistics are computed over time for each layer and
    feature; a random permutation supplies the "other speaker" style.
    """
    if torch.rand(1).item() > p:
        return tokens
    B, L, T, D = tokens.shape
    mu = tokens.mean(dim=2, keepdim=True)
    sd = tokens.std(dim=2, keepdim=True) + 1e-5
    perm = torch.randperm(B, device=tokens.device)
    mu2, sd2 = mu[perm], sd[perm]
    beta = torch.distributions.Beta(
        torch.tensor(alpha, device=tokens.device), torch.tensor(alpha, device=tokens.device)
    )
    lam = beta.sample((B, 1, 1, 1)).to(tokens.device)
    mu_mix = lam * mu + (1 - lam) * mu2
    sd_mix = lam * sd + (1 - lam) * sd2
    return ((tokens - mu) / sd) * sd_mix + mu_mix


def tta_views(tokens: torch.Tensor, n_views: int = 3) -> list[torch.Tensor]:
    """Cheap test-time augmentation: full view + endpoint crops, resampled to T."""
    B, L, T, D = tokens.shape
    views = [tokens]
    if n_views >= 2:
        w = max(2, int(T * 0.85))
        for start in (0, T - w):
            crop = tokens[:, :, start : start + w, :]
            x = crop.permute(0, 1, 3, 2).reshape(B * L, D, w)
            x = F.interpolate(x, size=T, mode="linear", align_corners=False)
            views.append(x.reshape(B, L, D, T).permute(0, 1, 3, 2))
    return views[:n_views]


def warp_tokens(tokens: torch.Tensor, p: float = 0.3, max_stretch: float = 0.15) -> torch.Tensor:
    """Random speaking-rate augmentation in the pooled token sequence."""
    B, L, T, D = tokens.shape
    out = tokens.clone()
    lo = max(4, int(T * (1 - max_stretch)))
    hi = max(lo + 1, int(T * (1 + max_stretch)))
    for b in range(B):
        if torch.rand(1).item() > p:
            continue
        new_t = int(torch.randint(lo, hi + 1, (1,)).item())
        x = tokens[b].permute(0, 2, 1)  # [L,D,T]
        x = F.interpolate(x, size=new_t, mode="linear", align_corners=False)
        x = F.interpolate(x, size=T, mode="linear", align_corners=False)
        out[b] = x.permute(0, 2, 1)
    return out


def build_fused_store(ds: str, all_streams: bool = False) -> FeatureStore:
    """One-model view: Whisper tokens + (Whisper stats || padded WavLM stats).

    Both feature caches are in manifest order, so utterance i is the same file.
    WavLM stats are zero-padded from 1024 to 1280 so a single d_in=1280 model
    can consume both statistics streams.
    """
    from .extract import load_features
    from .extract_wavlm import load_wavlm_features

    wtok, wst, _, wmeta = load_features(ds, kind="whisper")
    ltok, lst, _, lmeta = load_wavlm_features(ds)
    assert wmeta["uids"] == lmeta["uids"], "feature caches are not aligned"
    N, L, S, D = wst.shape
    pad = np.zeros((N, L, S, D - lst.shape[-1]), dtype=lst.dtype)
    stats = np.concatenate([wst, np.concatenate([lst, pad], axis=-1)], axis=1)
    if all_streams:
        _, LT, T, _ = ltok.shape
        tpad = np.zeros((N, LT, T, D - ltok.shape[-1]), dtype=ltok.dtype)
        tok = np.concatenate([wtok, np.concatenate([ltok, tpad], axis=-1)], axis=1)
    else:
        tok = wtok
    return build_store(ds, wmeta, tok, stats, prosody=None)


class GroupBatchSampler:
    """Yield complete (speaker, sentence) groups, one utterance per class.

    Each group must have exactly group_size utterances (CASIA/BodEMODB: 6).
    Yields positions into the provided index list, grouped contiguously.
    """

    def __init__(self, group_keys, batch_groups: int = 10, group_size: int = 6, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        groups: dict[str, list[int]] = {}
        for i, k in enumerate(group_keys):
            groups.setdefault(str(k), []).append(i)
        self.groups = [np.asarray(v) for v in groups.values() if len(v) == group_size]
        assert self.groups, "no complete groups found; check group keys"
        self.group_size = group_size
        self.batch_groups = batch_groups
        self.steps = max(1, int(np.ceil(len(self.groups) / batch_groups)))

    def __len__(self):
        return self.steps

    def __iter__(self):
        for _ in range(self.steps):
            n = min(self.batch_groups, len(self.groups))
            pick = self.rng.choice(len(self.groups), size=n, replace=False)
            batch = np.concatenate([self.groups[i] for i in pick])
            yield batch
