"""Build a single, leak-free manifest for the three corpora."""
from __future__ import annotations

import csv
import re
from pathlib import Path

import soundfile as sf

from .config import DATASETS, DATASET_ORDER, MANIFEST_PATH, ROOT

FIELDS = [
    "uid",
    "dataset",
    "path",
    "speaker",
    "session",
    "label",
    "lang",
    "duration",
    "n_frames",
]

_BOD_RE = re.compile(r"^(?P<spk>\d{2})(?P<sex>[MF])(?P<snt>\d{2})(?P<emo>An|Fe|Ha|Ne|Sa|Su)\.wav$")
_EMO_RE = re.compile(r"^(?P<spk>\d{2})(?P<snt>[a-z])(?P<sent>\d{2})(?P<emo>[A-Z])(?P<rep>[a-z])\.wav$")

_BOD_EMO = {"An": "anger", "Fe": "fear", "Ha": "happiness", "Ne": "neutral", "Sa": "sadness", "Su": "surprise"}


def _canonical_label(dataset: str, folder: str) -> str:
    lm = DATASETS[dataset]["label_map"]
    key = folder.lower()
    if key not in lm:
        raise ValueError(f"unknown emotion folder {folder!r} in {dataset}")
    return lm[key]


def scan_bodemodb() -> list[dict]:
    base = ROOT / "BodEMODB"
    rows = []
    for path in sorted(base.glob("*/*.wav")):
        m = _BOD_RE.match(path.name)
        if not m:
            raise ValueError(f"unexpected BodEMODB filename {path.name}")
        spk = f"BodEMODB_{m['spk']}{m['sex']}"
        rows.append(
            dict(
                uid=f"BodEMODB/{m['spk']}{m['sex']}/{path.stem}",
                dataset="BodEMODB",
                path=str(path.relative_to(ROOT)),
                speaker=spk,
                session=spk,
                label=_BOD_EMO[m["emo"]],
                lang="bo",
            )
        )
    return rows


def scan_emodb() -> list[dict]:
    base = ROOT / "EmoDB"
    rows = []
    for path in sorted(base.glob("*/*.wav")):
        m = _EMO_RE.match(path.name)
        if not m:
            raise ValueError(f"unexpected EmoDB filename {path.name}")
        spk = f"EmoDB_{m['spk']}"
        rows.append(
            dict(
                uid=f"EmoDB/{m['spk']}/{path.stem}",
                dataset="EmoDB",
                path=str(path.relative_to(ROOT)),
                speaker=spk,
                session=spk,
                label=_canonical_label("EmoDB", path.parent.name),
                lang="de",
            )
        )
    return rows


def scan_casia() -> list[dict]:
    base = ROOT / "CASIA"
    rows = []
    for path in sorted(base.glob("*/*/*.wav")):
        speaker_dir = path.parent.parent.name
        spk = f"CASIA_{speaker_dir}"
        label = _canonical_label("CASIA", path.parent.name)
        rows.append(
            dict(
                uid=f"CASIA/{speaker_dir}/{label}/{path.stem}",
                dataset="CASIA",
                path=str(path.relative_to(ROOT)),
                speaker=spk,
                session=spk,
                label=_canonical_label("CASIA", path.parent.name),
                lang="zh",
            )
        )
    return rows


_SCANNERS = {
    "BodEMODB": scan_bodemodb,
    "EmoDB": scan_emodb,
    "CASIA": scan_casia,
}


def build_manifest(save: bool = True) -> list[dict]:
    rows: list[dict] = []
    for ds in DATASET_ORDER:
        ds_rows = _SCANNERS[ds]()
        for r in ds_rows:
            info = sf.info(ROOT / r["path"])
            r["duration"] = round(info.frames / info.samplerate, 3)
            r["n_frames"] = int(info.frames)
            r["samplerate"] = int(info.samplerate)
            r["channels"] = int(info.channels)
        rows.extend(ds_rows)

    # Hard sanity checks: unique uid, unique path, valid labels.
    uids = [r["uid"] for r in rows]
    paths = [r["path"] for r in rows]
    assert len(uids) == len(set(uids)), "duplicate uid in manifest"
    assert len(paths) == len(set(paths)), "duplicate path in manifest"
    for r in rows:
        assert r["label"] in DATASETS[r["dataset"]]["classes"], r

    if save:
        with open(MANIFEST_PATH, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            for r in rows:
                w.writerow({k: r[k] for k in FIELDS})
    return rows


def load_manifest(path: Path = MANIFEST_PATH) -> list[dict]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["duration"] = float(r["duration"])
        r["n_frames"] = int(r["n_frames"])
    return rows


if __name__ == "__main__":
    rows = build_manifest()
    from collections import Counter

    print("total", len(rows))
    for ds in DATASET_ORDER:
        sub = [r for r in rows if r["dataset"] == ds]
        print(
            ds,
            "n=", len(sub),
            "spk=", len({r["speaker"] for r in sub}),
            "sessions=", len({r["session"] for r in sub}),
            "labels=", dict(Counter(r["label"] for r in sub)),
        )
    print("saved", MANIFEST_PATH)
