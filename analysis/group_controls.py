"""Two diagnostics for separating prompt identity and quota granularity.

Whole prompts can be pooled without reference labels. A second, explicitly
label-informed control breaks prompt matching while preserving label diversity.
It is strictly a retrospective diagnostic, never a test-time method. Its rows
and reference labels are not made available to any primary analysis.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


def group_controls(prompt_groups, cost, truth, seed, repetitions=100, diagnostic=True):
    rng = np.random.default_rng(seed)

    def allocate(groups, slots):
        out = np.empty_like(truth)
        for ids in groups:
            rr, cc = linear_sum_assignment(np.repeat(cost[ids], slots, axis=1))
            out[ids[rr]] = cc // slots
        return out

    scores = []
    for rep in range(repetitions):
        block_order = prompt_groups[rng.permutation(50)]
        r = {"rep": rep}
        for size in [2, 5, 10, 25]:
            h = allocate(block_order.reshape(-1, size * 6), size)
            r["block_" + str(size)] = 100 * np.mean(h == truth)
        scores.append(r)
    if not diagnostic:
        return scores
    # Retrospective label-informed control. Sort only for construction.
    # Each column has a separate offset in a common random prompt ordering.
    # Every group spans 6 different prompts. Permute rows within each sextet
    # before scoring to remove any tie-breaking information in the ordering.
    rng = np.random.default_rng(seed + 1000)
    iy = np.argsort(truth[prompt_groups], axis=1)
    per_class = np.take_along_axis(prompt_groups, iy, axis=1)
    assert np.all(truth[per_class] == np.arange(6))
    for rep in range(repetitions):
        shifts = rng.choice(50, 6, replace=False)
        prom = rng.permutation(50)[(np.arange(50)[:, None] + shifts[None, :]) % 50]
        assert np.all(np.diff(np.sort(prom, axis=1), axis=1) > 0)
        mixed = rng.permuted(per_class[prom, np.arange(6)], axis=1)
        assert np.array_equal(np.sort(mixed.ravel()), np.arange(len(truth)))
        assert np.all(np.sort(truth[mixed], axis=1) == np.arange(6))
        h = allocate(mixed, 1)
        scores[rep]["label_informed_diagnostic"] = 100 * np.mean(h == truth)
    return scores
