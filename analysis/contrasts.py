"""Compute paired differences only after matching each speaker and decision rule."""
import csv
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parents[1] / "results"
TEMPORAL = "fused_all_nostats"
DUAL = "fused_all"
WARP = "fused_all_warp"
RULES = ("independent", "counts", "block_25", "block_10", "block_5", "block_2", "prompt")


def rows(name, corpus, run=None, folder=RESULTS):
    with (folder / (name + ".csv")).open(newline="") as stream:
        return [r for r in csv.DictReader(stream) if r["corpus"] == corpus
                and (run is None or r["run"] == run)]


def contrasts(corpus, folder=RESULTS):
    systems = []
    n = {"CASIA": 4, "BodEMODB": 10}[corpus]
    for run in [TEMPORAL, DUAL]:
        data = [dict() for _ in range(n)]
        for table in ["decoding", "matched"]:
            entries = rows(table, corpus, run, folder)
            assert sorted(int(r["fold"]) for r in entries) == list(range(n))
            for item in entries:
                data[int(item["fold"])].update(item)
        systems.append(data)
    for key in RULES:
        a, b = [[float(row[key]) for row in model] for model in systems]
        paired = [v - u for u, v in zip(a, b)]
        yield dict(rule=key, temporal=mean(a), dual=mean(b), effect=mean(paired),
                   low=min(paired), high=max(paired), improved=sum(x > 1e-7 for x in paired))
