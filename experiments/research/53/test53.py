"""Independent checks of permissions between the evaluator, predictions and actual feedback."""

from connect53 import Forecast, Match, Reader, discover
from run53 import choose, reference, simulate
from world53 import EYE, PERMS, SHIFT, World, np, rng


def check_match():
    g = rng(0, 0)
    m = Match()
    sensors = g.dirichlet([1, 1, 1], size=(2, 3, 12))
    for i in range(24):
        predicted = m.evaluate(sensors)
        target = np.full((2, 3, 3), m.unknown / 3.0)
        for j in range(12):
            for s, p in enumerate(PERMS):
                for value in range(3):
                    chance = 0.1 + 0.7 * EYE[p[value]]
                    target += m.weights[j, s] * sensors[:, :, j, value, None] * chance
        np.testing.assert_allclose(predicted, target)
        np.testing.assert_allclose(predicted.sum(-1), 1)
        digit = g.integers(3)
        obs = g.integers(3, size=12)
        before = m.weights.copy()
        total = m.unknown / 3
        for j in range(12):
            for s, p in enumerate(PERMS):
                before[j, s] *= 0.8 if p[obs[j]] == digit else 0.1
                total += before[j, s]
        m.observe(obs, digit)
        np.testing.assert_allclose(m.weights, 0.995 * before / total + 0.005 * m.init)


def check_scene():
    m = World(42)
    b = World(42)
    a = Reader(Forecast(42, m.obs))
    alt = Reader(Forecast(42, b.obs))
    assert a.model.components == discover(m.obs)[2]
    for t in range(32):
        act = t % 3
        for i in range(2):
            k, remap = m.reference(i)
            assert m.assignment[k] == i
            np.testing.assert_array_equal(remap[m.views[k]], m.naming[i])
        # Same actual actions and measurements, different relevance.
        _, signal, _ = a.propose(m.obs, t)
        _, other, _ = alt.propose(b.obs, t)
        np.testing.assert_array_equal(signal, other)
        np.testing.assert_allclose(signal.sum(-1), 1)
        reference1 = reference(signal, m.reference(0))
        np.testing.assert_allclose(reference1.sum(-1), 1)
        for y in (a, alt):
            y.commit(0, act)
        expected = m.naming[0, m.rule[0, :, m.hidden[0, SHIFT[t]]]]
        f, d, truth = m.step(act, t, 0)
        h, x, _ = b.step(act, t, 1)
        np.testing.assert_array_equal(expected, truth)
        np.testing.assert_array_equal(f, h)
        a.receive(f, t, d)
        alt.receive(h, t, x)
        np.testing.assert_array_equal(a.model.teacher, alt.model.teacher)
        np.testing.assert_array_equal(a.mapping, alt.mapping)
    assert not np.array_equal(a.match.weights, alt.match.weights)
    np.testing.assert_array_equal(a.model.w.w * a.model.mask, a.model.w.w)


def paths():
    def inspect(t, m, reader, u, z, plan, act):
        assert reader.match.steps == m.w.step == m.d.step == t
        assert m.pending[-1] == act
        assert z.shape == (4, 729) and u.shape == (7, 3, 3)
        np.testing.assert_allclose(u.sum(-1), 1)
        assert np.isin(z, [0, 1, 2]).all()
        assert np.all(u[-2] == 1 / 3)

    for control in ["split", "two", "vote", "table", "no_hint", "one"]:
        rows = list(simulate(12, control, (0, 1, 6, 41), inspect))
        assert all((r["goal"] != "") == (r["arm"] == control) for r in rows)
    assert (choose(np.full((7, 3, 3), 1 / 3), 2, np.array([2, 0, 1])) == 1).all()


if __name__ == "__main__":
    check_match()
    check_scene()
    paths()
    print("Source posterior, independent worlds on same events, and action timing OK")
