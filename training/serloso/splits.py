"""Strict LOSO split construction with an inner validation split.

Protocol
--------
Outer loop: every speaker is the test set
exactly once.  No utterance, speaker, or session of the test group is ever seen
during training or validation.

Inner loop: one group of the *remaining* speakers is held out for early
stopping.  For corpora with very few speakers (CASIA has 4) holding out a whole
speaker leaves only 2 speakers (600 utterances) for training, so we instead use
a stratified 15% utterance split from the training speakers; the test speaker
is still completely unseen.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Fold:
    dataset: str
    fold: int
    test_group: str
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    train_speakers: list[str]
    val_speakers: list[str]
    test_speakers: list[str]

    def summary(self) -> dict:
        return {
            "dataset": self.dataset,
            "fold": self.fold,
            "test_group": self.test_group,
            "n_train": int(len(self.train_idx)),
            "n_val": int(len(self.val_idx)),
            "n_test": int(len(self.test_idx)),
            "train_speakers": self.train_speakers,
            "val_speakers": self.val_speakers,
            "test_speakers": self.test_speakers,
        }


def _stratified_val(train_idx: np.ndarray, labels: np.ndarray, speakers: np.ndarray, frac=0.15, seed=0):
    rng = np.random.default_rng(seed)
    val = []
    # stratify by (speaker, label) so every speaker/class is represented
    keys = np.array([f"{s}|{l}" for s, l in zip(speakers[train_idx], labels[train_idx])])
    uniq = np.unique(keys)
    for k in uniq:
        pool = train_idx[keys == k]
        n_val = max(1, int(round(len(pool) * frac)))
        n_val = min(n_val, max(1, len(pool) - 1))
        pick = rng.choice(pool, size=n_val, replace=False)
        val.extend(pick.tolist())
    val = np.array(sorted(set(val)), dtype=np.int64)
    tr = np.setdiff1d(train_idx, val)
    return tr, val


def make_folds(
    dataset: str,
    labels: np.ndarray,
    speakers: np.ndarray,
    sessions: np.ndarray,
    split_by: str = "speaker",
    inner_val: str = "speaker",
    val_frac: float = 0.15,
    seed: int = 0,
) -> list[Fold]:
    """Build outer LOSO folds.

    split_by: 'speaker' or 'session'.
    inner_val: 'speaker' (hold out one training speaker) or 'stratified'.
    """
    groups = sessions if split_by == "session" else speakers
    if len(groups) != len(labels):
        raise ValueError("group array length mismatch")
    uniq_groups = sorted(set(groups.tolist()))
    folds: list[Fold] = []
    for k, test_group in enumerate(uniq_groups):
        test_idx = np.where(groups == test_group)[0]
        outer_train = np.where(groups != test_group)[0]
        train_spk = sorted(set(speakers[outer_train].tolist()))
        test_spk = sorted(set(speakers[test_idx].tolist()))

        held_out_speaker = False
        if inner_val == "speaker" and len(train_spk) >= 5:
            val_spk = train_spk[k % len(train_spk)]
            val_idx = np.where(speakers == val_spk)[0]
            train_idx = np.setdiff1d(outer_train, val_idx)
            held_out_speaker = True
        else:
            train_idx, val_idx = _stratified_val(
                outer_train, labels, speakers, frac=val_frac, seed=seed + 17 * k
            )
            val_spk = sorted(set(speakers[val_idx].tolist()))

        # Strict leak checks.  The test speaker is never in train or val.
        assert not (set(train_idx.tolist()) & set(test_idx.tolist()))
        assert not (set(val_idx.tolist()) & set(test_idx.tolist()))
        assert not (set(train_idx.tolist()) & set(val_idx.tolist()))
        assert set(speakers[train_idx].tolist()).isdisjoint(test_spk)
        assert set(speakers[val_idx].tolist()).isdisjoint(test_spk)
        if held_out_speaker:
            assert set(speakers[train_idx].tolist()).isdisjoint({val_spk})
        assert len(train_idx) > 0 and len(val_idx) > 0 and len(test_idx) > 0

        folds.append(
            Fold(
                dataset=dataset,
                fold=k,
                test_group=test_group,
                train_idx=train_idx,
                val_idx=val_idx,
                test_idx=test_idx,
                train_speakers=sorted(set(speakers[train_idx].tolist())),
                val_speakers=sorted(set(speakers[val_idx].tolist())),
                test_speakers=test_spk,
            )
        )
    return folds


def make_random_folds(
    dataset: str,
    labels: np.ndarray,
    speakers: np.ndarray,
    n_folds: int = 5,
    seed: int = 0,
    val_frac: float = 0.15,
) -> list[Fold]:
    """CONTROL ONLY: utterance-level random splits (speakers overlap).

    This is the protocol used by many papers that report near-ceiling SER
    numbers.  It is intentionally speaker-leaky and must never be presented as
    LOSO.  We use it solely to quantify how much of the reported performance is
    speaker-identity leakage.
    """
    from sklearn.model_selection import StratifiedKFold

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = []
    for k, (tv, te) in enumerate(skf.split(np.zeros(len(labels)), labels)):
        tr, va = _stratified_val(tv, labels, speakers, frac=val_frac, seed=seed + 17 * k)
        folds.append(
            Fold(
                dataset=dataset,
                fold=k,
                test_group=f"random{k}",
                train_idx=tr,
                val_idx=va,
                test_idx=te,
                train_speakers=sorted(set(speakers[tr].tolist())),
                val_speakers=sorted(set(speakers[va].tolist())),
                test_speakers=sorted(set(speakers[te].tolist())),
            )
        )
    return folds
