"""Check duplicate handling, temporal order and a brute-force observation filter."""

from copy import deepcopy
from itertools import product

from calibrate50 import RATES, Calibrated, counterfactual
from evidence50 import CELLS, COUNTS, STEP, Credence, Pair, np, rng
from run50 import simulate


def filter_reference():
    # For one observation at each step enumerate all hidden worlds, all 6 fixed pulse rates.
    learner = Calibrated()
    before = np.array([1, -1, 1, 1, 0, -1, 1, -1])
    for signal in before:
        learner.predict()
        learner.update(np.full(CELLS, signal))
    mass = np.zeros((len(RATES), 2))
    for path in product((0, 1), repeat=len(before) + 1):
        weight = np.full(len(RATES), 0.5 / len(RATES))
        for t, obs in enumerate(before):
            same = path[t] == path[t + 1]
            pa, pb = ({1: (0.05, 0.9), 0: (0.05, 0.05), -1: (0.9, 0.05)})[obs]
            prob = (pa, pb)
            weight *= ((1 - RATES) * prob[path[t]] + RATES * prob[1 - path[t]]) * (
                1 - STEP if same else STEP
            )
        mass[:, path[-1]] += weight
    np.testing.assert_allclose(learner.mass[0, 0], mass / mass.sum(), atol=1e-12)


def isolates():
    # Alter only a suffix that the first m observers should never receive.
    g = rng(57834, 6)
    a = Calibrated()
    for _ in range(80):
        a.predict()
        a.update(g.integers(-1, 2, size=CELLS))
    for i, m in enumerate(COUNTS[:-1]):
        b = deepcopy(a)
        c = deepcopy(a)
        b.predict()
        c.predict()
        first = g.integers(-1, 2, size=CELLS)
        second = first.copy()
        first[m:] = 1
        second[m:] = -1
        b.update(first)
        c.update(second)
        assert np.array_equal(b.mass[:, : i + 1], c.mass[:, : i + 1])
        assert np.array_equal(b.odds[:, : i + 1], c.odds[:, : i + 1])
        assert not np.array_equal(b.mass[:, -1], c.mass[:, -1])
    original = Credence()
    original.predict()
    votes = np.r_[np.ones(1), np.zeros(CELLS - 1)]
    original.update(votes)
    assert original.odds[0, 0] > original.odds[1, 0]
    try:
        original.update(votes)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Double application")


def branches():
    seed = 5120
    net = Pair(seed)
    net.train(seed)
    weights = net.enc.w.copy()
    chain = []

    def audit(i, who, u, r, pred, arrived, evidence):
        if i:
            assert np.array_equal(chain[-1], u)
        chain.append(arrived.copy())

    first = simulate(seed, net, "coherent", steps=1024, probe=audit)
    second = simulate(seed, net, "coherent", steps=1024, factory=Calibrated)
    for k in first[1]:
        assert np.array_equal(first[1][k][:, [1, 3, 4]], second[1][k][:, [1, 3, 4]])
    assert np.array_equal(first[-1], second[-1])
    records = list(counterfactual(seed, net))
    assert all(r["short_correct"] + r["long_correct"] == 1 for r in records if r["wait"] == 0)
    assert np.array_equal(weights, net.enc.w)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    filter_reference()
    isolates()
    branches()
    print("All 512 law paths per rate, unavailable observations, prefix identity and controls passed.")
