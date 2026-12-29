"""Spot-check exact timing, adaptive resets and operation of the repair conditions."""

from copy import deepcopy

from adapt49 import Adaptive, B, fit, simulate
from cubes49 import np, rng
from run49 import CELLS, neighbors
from run49 import simulate as original


def run():
    if not __debug__:
        raise RuntimeError("Run without -O")
    g = rng(32041, 7)
    x = neighbors(g.integers(3, size=(B, CELLS)))
    known = np.arange(CELLS) % 3
    row = fit(known, (known + 1) % 3)
    assert row.argmax(-1).tolist() == [1, 2, 0]
    assert fit(known, np.zeros_like(known)) is None
    # Make an established encoder, and force a bad decode on the executed row.
    net = Adaptive(4926)
    net.enc[:] = 0
    net.enc[:, 13, :] = [-7.0, 0.0, 7.0]
    net.enc[:, -1, 1] = 3.0
    net.dec[:] = np.eye(3) * 2
    net.armed[:] = True
    net.predict(x, 0)
    sent = np.zeros(B, dtype=np.int64)
    pred = net.commit(sent)
    baseline = pred.copy()
    y = (pred + 1) % 3
    hits, flags, _, _ = net.learn(y)
    assert not hits.any() and np.array_equal(baseline, pred)
    assert flags[2].tolist() == [0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0]
    assert flags[3].tolist() == [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    assert not flags[4].any()
    assert net.age[4] == 1
    # Check a saved encoder on one true transition. The displaced copy should fail.
    saved = (net.enc[8].copy(), net.dec[8].copy())
    for i in range(8, 12):
        net.armed[i] = True
        net.archive[i] = [deepcopy(saved)]
        net.enc[i] = 0
    net.predict(x, 0)
    snapshot = net.commit(sent).copy()
    hits, flags, _, _ = net.learn(y)
    assert flags[4, 8:12].tolist() == [1, 1, 0, 0]
    assert flags[2, 8:12].tolist() == [0, 0, 1, 1]
    assert (hits == (snapshot == y).sum(-1)).all()
    # Against the unmodified marginal model, same program and actual history.
    for seed in (4925, 4928):
        m = simulate(seed, "field", steps=230)
        ref = original(seed, "field", steps=230)
        assert (m[:, 0, 0] == ref["actual"][:, 0, 0]).all()
        assert (m[:, 1, 0] == ref["goal"][:, 0, 0]).all()
        assert not m[:, 3:8, :4].any()
    print(
        "Repair, reset, displacement, intact predictions and equivalence to the first version passed."
    )


if __name__ == "__main__":
    run()
