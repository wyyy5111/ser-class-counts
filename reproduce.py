"""Run the synthetic decoder tests and recompute the contrasts from group summaries."""
from statistics import mean
from math import comb
import numpy as np
from analysis.contrasts import contrasts, rows, WARP, DUAL, TEMPORAL
from analysis.decisions import assign, audit_solver
from analysis.group_controls import group_controls
from analysis.ordering import diagnose

def demo():
    # Synthetic class probabilities. The reference sequence is used only for scoring.
    reference = np.array([0, 1, 2])
    a = np.array([[.50, .48, .02], [.51, .35, .14], [.02, .01, .97]])
    b = np.array([[.91, .05, .04], [.48, .47, .05], [.47, .08, .45]])
    results = []
    for p in (a, b):
        assert np.allclose(p.sum(axis=1), 1)
        out = assign(-np.log(p))
        results.append(((p.argmax(1) == reference).sum(), (out == reference).sum()))
    assert results == [(2, 1), (1, 3)], results
    # Exercise the same 50 x 6 layout used for the matched partitions.
    rng = np.random.default_rng(173)
    g = np.arange(300).reshape(50, 6)
    y = np.concatenate([rng.permutation(6) for _ in g])
    cost = rng.normal(size=(300, 6))
    local = np.concatenate([assign(cost[i]) for i in g])
    assert diagnose(cost, y, g, local)["n_pairs"] == 750
    grouped = group_controls(g, cost, y, 827, repetitions=3, diagnostic=False)
    shifted = group_controls(g, cost + rng.normal(size=6), y, 827, repetitions=3, diagnostic=False)
    assert grouped == shifted
    print("Synthetic test. Correct out of three, independent / assigned: A 2 / 1, B 1 / 3.")

def main():
    if not __debug__:
        raise SystemExit("Checks require assertions. Run without -O.")
    audit_solver()
    demo()
    cap = 100 * (1 - comb(250, 6) / comb(300, 6))
    for d, n in (("BodEMODB", 10), ("CASIA", 4)):
        model_scores = rows("by_head", d)
        assert len(model_scores) == 5
        for item in model_scores:
            fold_rows = rows("decoding", d, item["run"])
            assert len(fold_rows) == n
            for key in ("independent", "counts", "prompt"):
                assert abs(mean(float(r[key]) for r in fold_rows) - float(item[key])) < 1e-7
        main_rows = rows("decoding", d, WARP)
        gains = [float(r["prompt"]) - float(r["counts"]) for r in main_rows]
        assert min(gains) > 0
        print(f"\n{d} • prompt minus speaker UAR {mean(gains):+.2f} pp")
        assert abs(float(rows("negative", d)[0]["theoretical_ceiling"]) - cap) < 1e-7
        print("Rule             Temporal     Dual    Change      Range (pp)    Improved")
        c = list(contrasts(d))
        for r in c:
            print("{rule:<14}    {temporal:6.2f}   {dual:6.2f}   {effect:+6.2f} "
                  " [{low:+6.2f}, {high:+6.2f}]    {improved}".format(**r))
        trans = rows("transitions", d)
        for j, key in [(0, "independent_correct_delta"), (-1, "prompt_correct_delta")]:
            assert abs(sum(int(r[key]) for r in trans) / (3*n) - c[j]["effect"]) < 1e-7
        for name, col in (("pairs_correct", "pair"), ("exact", "prompt")):
            change = sum(int(r[name]) for r in rows("ordering", d, DUAL))
            change -= sum(int(r[name]) for r in rows("ordering", d, TEMPORAL))
            gain, loss = (("pair_gains", "pair_losses") if col == "pair" else
                          ("newly_exact", "no_longer_exact"))
            assert change == sum(int(r[gain])-int(r[loss]) for r in trans)
        if d == "CASIA":
            assert round(c[-1]["effect"] - c[0]["effect"], 2) == 12.25
            assert [r["improved"] for r in c] == [0, 3, 3, 3, 4, 4, 4]
            a, b = (sum(int(r[k]) for r in trans) for k in
                    ("newly_exact_with_prior_inversion", "newly_exact"))
            assert (a,b) == (37,41)
            print(f"Newly exact prompts with a previous pair inversion: {a} of {b}")
    print(f"\nExpected ceiling for randomly formed groups: {cap:.2f}%")
    print("PASS. Synthetic solver tests and aggregate comparisons agree.")

if __name__ == "__main__":
    main()
