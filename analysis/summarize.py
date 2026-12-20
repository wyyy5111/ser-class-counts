"""Reduce locally recomputed tables to group-level statistics and model contrasts."""
import argparse
import csv
from pathlib import Path
from statistics import mean
from collections import defaultdict


def summarize(source, probe, dest):
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise ValueError("Use an empty destination.")

    def read(name):
        path = probe if name == "layer_probe" else source / (name + ".csv")
        with path.open(newline="") as stream:
            return list(csv.DictReader(stream))

    def write(name, rows):
        with (dest / (name + ".csv")).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: f"{x:.8f}" if isinstance(x, float) else x for k, x in row.items()})

    def select(table, fields):
        write(table, [{k: r[k] for k in fields.split()} for r in read(table)])

    def average(table, keys, fields):
        data = defaultdict(list)
        for r in read(table):
            data[tuple(r[k] for k in keys)].append(r)
        write(table, [dict(zip(keys, key), **{k: mean(float(row[k]) for row in group)
                                             for k in fields}) for key, group in data.items()])

    select("decoding", "corpus run fold independent counts prompt exact_ind exact_prompt fixed broken")
    select("center", "corpus run fold scope uar")
    select("by_head", "corpus run independent counts prompt")
    select("ordering", "corpus run fold n_pairs pairs_correct all_pairs exact speaker_centered prompt_centered")
    select("transitions", "corpus fold pair_gains pair_losses newly_exact newly_exact_with_prior_inversion "
           "no_longer_exact lost_with_new_inversion both_exact neither_exact independent_correct_delta prompt_correct_delta")
    select("acoustic", "corpus run folds n mean sd acc f1")
    select("layer_probe", "dataset variant dim uar_mean uar_std war_mean n_folds")
    select("negative", "corpus mean sd lo hi theoretical_ceiling")
    average("subsets", ["corpus", "m"], ["uar"])
    blocks = ["block_25", "block_10", "block_5", "block_2"]
    average("controls", ["corpus"], blocks + ["label_informed_diagnostic"])
    average("matched", ["corpus", "run", "fold"], blocks)
    penalty = defaultdict(list)
    for row in read("relax"):
        key = (row["corpus"], "intact" if row["rep"] == "-1" else "shuffled", row["factor"])
        penalty[key].append(float(row["uar"]))
    write("relax", [dict(corpus=d, grouping=g, factor=f, uar=mean(y)) for (d, g, f), y in penalty.items()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", required=True, type=Path)
    parser.add_argument("--probe", required=True, type=Path)
    parser.add_argument("--dest", required=True, type=Path)
    args = parser.parse_args()
    summarize(args.tables, args.probe, args.dest)
