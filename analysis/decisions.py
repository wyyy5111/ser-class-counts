"""Exact and penalized assignment used in all analyses."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def assign(cost, quota=1):
    """Injective assignment if n < C, exact counts if n == C * quota."""
    slots = np.repeat(np.arange(cost.shape[1]), quota)
    a, b = linear_sum_assignment(cost[:, slots])
    assert np.array_equal(a, np.arange(len(cost)))
    return slots[b]


def relax(cost, factor):
    """Charge log(factor) per use after the first. Solve independent groups."""
    if factor == 1:
        return cost.argmin(1)
    if factor == np.inf:
        return assign(cost)
    n, c = cost.shape
    slots = np.tile(np.arange(c), n)
    fees = np.repeat([0.0] + [np.log(factor)] * (n - 1), c)
    r, cols = linear_sum_assignment(cost[:, slots] + fees)
    assert np.array_equal(r, np.arange(n))
    return slots[cols]


def audit_solver():
    rng = np.random.default_rng(128)
    # Brute force on small arbitrary matrices, then a separate all-tied case.
    from itertools import product

    for n in (2, 3, 4):
        for _ in range(20):
            x = rng.normal(size=(n, n))
            for ratio in (1, 2, 4, 8, 16, np.inf):

                def energy(h, x=x, n=n, ratio=ratio):
                    v = x[np.arange(n), list(h)].sum()
                    return v if len(set(h)) == n else v + np.log(ratio) * (n - len(set(h)))

                assert np.isclose(
                    energy(relax(x, ratio)), min(map(energy, product(range(n), repeat=n)))
                )
            # A constant class cost vector preserves exact permutations.
            assert np.array_equal(assign(x), assign(x + rng.normal(size=n)))
        assert len(set(relax(np.zeros((n, n)), 2))) == n
