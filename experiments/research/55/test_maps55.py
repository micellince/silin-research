"""Check causality and the scope of the proposal maps with held-out toy examples."""

from copy import deepcopy

from cycle55 import ARMS, Executor, Loop, np
from maps55 import ALL, NAMES, PATTERNS, Alternate
from run55 import Inputs, World


def histories():
    assert sorted(map(len, map(set, ALL))) == [1] * 3 + [2] * 18 + [3] * 6
    np.testing.assert_allclose(PATTERNS.sum(-1), 1.0)
    np.testing.assert_array_equal(PATTERNS[:-1].argmax(-1), ALL)
    standard = Executor()
    programs = [Alternate(n) for n in NAMES]
    u = Inputs(115)
    for i, old in enumerate(u.free):
        for a in programs:
            m = a.transition("rows")
            if a.name in ARMS:
                np.testing.assert_array_equal(m, standard.transition(a.name))
            np.testing.assert_allclose(m.sum(-1), np.ones(3))
            assert (m >= 0).all()
            a.record(old, old)
        standard.record(old, old)
    for row in ALL:
        a, b = deepcopy(programs[2:])
        for p in (2, 1, 0) * 5:
            a.record(p, row[p])
            b.record(p, row[p])
        for driver in [a, b]:
            np.testing.assert_array_equal(driver.transition("rows").argmax(-1), row)


def causal():
    e = World(144)
    a = Loop(144, e.obs)
    u = Inputs(144)
    for i in range(48):
        f = u.focus[i]
        g = u.goals[i]
        before = a.actuator.transition("rows")
        plan, pred = a.predict(i + 1, f, g, u.orders[i])
        cond = a.conditional.copy()
        np.testing.assert_allclose(pred, before[plan] @ cond)
        assert (before @ cond)[plan, g] >= (before @ cond)[:, g].max() - 1.0e-11
        pred[:] = 0
        assert abs(a.prior[plan].sum() - 1) < 1.0e-8
        for r in range(3):
            b = deepcopy(a)
            post = b.execute(i + 1, r)
            np.testing.assert_array_equal(cond[r], post)
            assert b.finished == i and b.net.steps == i and b.actuator.steps == i + 1
        r = (plan + 1) % 3
        a.execute(i + 1, r)
        y, label, _ = e.step(r, f, u.person)
        a.observe(i + 1, y, label)
        assert a.finished == a.net.steps == a.actuator.steps == i + 1
        np.testing.assert_array_equal(y, a.world)
        assert not np.shares_memory(a.world, y)


if __name__ == "__main__":
    histories()
    causal()
    print("All 27 maps, actuator histories and ordering checks passed")
