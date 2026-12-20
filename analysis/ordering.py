"""Post hoc diagnostics of score ordering. Each group is defined before consulting labels."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def diagnose(cost, labels, groups, local):
    """Compute independent decisions after centering and score true vs swapped pairs.

    The log score matrix serves only for checking properties of an existing system.
    No reference label enters the centering or the assignment.
    """
    assert groups.shape == (50, 6)
    observed = cost[groups]
    centered = observed - observed.mean(axis=1, keepdims=True)
    speaker_centered = cost - cost.mean(axis=0, keepdims=True)
    for block, ids in zip(centered, groups, strict=True):
        rows, cols = linear_sum_assignment(block)
        assert np.array_equal(cols, local[ids[rows]])
    # Use the two reference classes only to evaluate the ordering.
    a, b = np.triu_indices(6, k=1)
    i, j = groups[:, a], groups[:, b]
    ci, cj = labels[i], labels[j]
    assert (ci != cj).all()
    gap = (cost[i, cj] - cost[i, ci]) + (cost[j, ci] - cost[j, cj])
    assert gap.shape == (50, 15)
    assert not np.any(np.abs(gap) < 1e-10)
    paired = gap > 0
    all_pairs = paired.all(axis=1)
    exact = (local[groups] == labels[groups]).all(axis=1)
    assert np.all(~exact | all_pairs)
    return dict(
        n_pairs=gap.size,
        pairs_correct=int(paired.sum()),
        ordering=100 * paired.mean(),
        all_pairs=int(all_pairs.sum()),
        exact=int(exact.sum()),
        speaker_centered=100 * (speaker_centered.argmin(1) == labels).mean(),
        prompt_centered=100 * (centered.argmin(2) == labels[groups]).mean(),
    )


def transitions(y, groups, temporal, dual):
    """Pair the same prompt and recording IDs across two models, after decoding."""
    def profile(p):
        x = -np.log(p)
        local = np.empty_like(y)
        for ix in groups:
            i, j = linear_sum_assignment(x[ix])
            local[ix[i]] = j
        a, b = np.triu_indices(6, k=1)
        i, j = groups[:, a], groups[:, b]
        gap = (x[i, y[j]] - x[i, y[i]]) + (x[j, y[i]] - x[j, y[j]])
        return gap > 0, (local[groups] == y[groups]).sum(1), (p.argmax(1)[groups] == y[groups]).sum(1)

    t, it, st = profile(temporal)
    d, idual, sd = profile(dual)
    exact_gain, exact_loss = (it < 6) & (idual == 6), (it == 6) & (idual < 6)
    gained = exact_gain & ~t.all(1)
    lost = exact_loss & ~d.all(1)
    neither = (it < 6) & (idual < 6)
    assert np.all(d[exact_gain]) and np.all(t[exact_loss])
    assert (idual - it).sum() == (6 - it[exact_gain]).sum() - (6 - idual[exact_loss]).sum() + (idual - it)[neither].sum()
    return dict(
        pair_gains=(~t & d).sum(), pair_losses=(t & ~d).sum(),
        newly_exact=exact_gain.sum(), newly_exact_with_prior_inversion=gained.sum(),
        no_longer_exact=exact_loss.sum(), lost_with_new_inversion=lost.sum(),
        both_exact=((it == 6) & (idual == 6)).sum(), neither_exact=neither.sum(),
        new_exact_correct_delta=(6 - it[exact_gain]).sum(),
        lost_exact_correct_delta=-(6 - idual[exact_loss]).sum(),
        neither_exact_correct_delta=(idual - it)[neither].sum(),
        independent_correct_delta=(sd - st).sum(), prompt_correct_delta=(idual - it).sum(),
    )
