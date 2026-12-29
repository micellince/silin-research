"""Cross-check reference implementation, swap symmetry, missing feedback and causal timing."""

import sys
from pathlib import Path

from memory54 import Beliefs, Forecast, Phys, World, np
from run54 import SHIFT, SITES, inspect

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "53"))
try:
    from connect53 import Match, Reader
    from world53 import SHIFT as original
finally:
    sys.path.pop(0)


def compare():
    np.testing.assert_array_equal(SHIFT, original)
    seed = 657
    world = World(seed)
    a = Phys(seed, world.obs)
    reader = Reader(Forecast(seed, world.obs))
    bank = Beliefs(2)
    m = Match()
    for t in range(75):
        a.predict(world.obs)
        _, fixed, _ = reader.propose(world.obs, t)
        all_sites = a.sensor(SITES)
        np.testing.assert_allclose(all_sites[t], fixed, atol=1e-11)
        p = bank.forecast(all_sites[[t]])
        np.testing.assert_allclose(p[0, 0, 0], m.evaluate(fixed[None])[0])
        np.testing.assert_allclose(p.sum(-1), 1.0)
        if t in (0, 19, 74):
            rows = list(inspect(world, bank.repeat(3), all_sites, seed, t))
            assert len(rows) == 18
        a.commit(1, t % 3)
        reader.commit(1, t % 3)
        obs, y, _ = world.step(t % 3, t, 0)
        a.observe(obs)
        reader.receive(obs, t, y)
        base = [x[1].copy() for x in vars(bank).values()]
        bank.observe(obs[t], np.array([y, -1]))
        for x, z in zip(vars(bank).values(), base):
            np.testing.assert_array_equal(x[1], z)
        m.observe(obs[t], y)
        np.testing.assert_allclose(bank.flat[0], m.weights.ravel())
        np.testing.assert_allclose((bank.active + bank.idle).sum(1), 1)
        np.testing.assert_allclose(a.model.w.w, reader.model.w.w[2:], rtol=1e-10, atol=1e-10)


def swap():
    w = World(35)
    g = np.random.default_rng(74)
    options = g.dirichlet([0.05, 0.05, 0.05], size=(729, 3, 12))
    belief = Beliefs(6)
    for v in range(11):
        belief.observe(w.obs[v], g.integers(3, size=6))
    rows = list(inspect(w, belief, options, 35, 0))
    p = belief.forecast(options)
    for r in rows:
        sel = ("missing", "noise", "personal").index(r["world"]) * 2 + r["person"]
        truth = w.naming[r["person"]]
        c = 0
        d = 0
        arm = ("flat", "pause", "keep").index(r["arm"])
        for f in range(729):
            h = w.hidden[r["person"], SHIFT[f]]
            for chosen in range(3):
                expected = truth[w.rule[r["person"], chosen, h]]
                c += p[arm, sel, f, :, expected].argmax() == chosen
                d += p[arm, sel ^ 1, f, :, expected].argmax() == chosen
        assert r["own"] == c and r["swap"] == d
    twins = belief.repeat(2)
    twins.active[1, 0] += 1
    assert twins.active[7, 0] != twins.active[1, 0] and twins.active[7, 0] == belief.active[1, 0]


if __name__ == "__main__":
    compare()
    swap()
    print("Physical model and flat posterior match 53. Exhaustive test and swaps OK")
