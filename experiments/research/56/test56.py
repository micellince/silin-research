"""Small held-out worlds: exact equivalences, timing and alternative explanations."""

from copy import deepcopy

from implicit56 import ARMS, CELLS, Decoder, M, SingleTables, direction, np
from run56 import WARM, Decision, Inputs, World, prompt, session, start


def math():
    g = np.random.default_rng(440)
    for i in [0, 1, 363, 364, 365, 728]:
        assert sum(direction(i, j) for j in range(CELLS) if j != i) == 364
        assert all(direction(i, j) != direction(j, i) for j in range(CELLS) if j != i)
    for arm in ARMS:
        d = Decoder(arm)
        probs = g.dirichlet([1] * 3, (3, 12))
        for i in range(20):
            r = g.integers(3, size=12)
            p = d.p.copy()
            f = i % 2 == 0
            d.learn(r, f)
            expected = np.zeros_like(p)
            for k in range(2 * M):
                match = r[(k % M) // 3] == k % 3
                expected[k] = p[k] * (0.75 if (bool(match) == (k < M)) == f else 0.25)
            expected[-1] = p[-1] * 0.5
            expected = 0.995 * expected / expected.sum() + 0.005 * d.init
            np.testing.assert_allclose(p if arm == "blind" else expected, d.p)
            matches, forward = d.score(probs)
            for a in range(3):
                m = d.p[-1] / 3
                up = d.p[-1] / 2
                for k, w in enumerate(d.p[:-1]):
                    y = probs[a, (k % M) // 3, k % 3]
                    m += w * y
                    up += w * ((0.25 + 0.5 * y) if k < M else (0.75 - 0.5 * y))
                np.testing.assert_allclose([m, up], [matches[a], forward[a]])
    table = SingleTables()
    x = g.integers(3, size=(CELLS, 12))
    table.predict(x)
    old = table.state.copy()
    table.commit(0, 2)
    table.observe(x)
    for j in range(12):
        expected = np.ones((3, 3))
        for p, q in zip(old[:, j], x[:, j]):
            expected[p, q] += 1
        np.testing.assert_array_equal(expected, table.tab[2, j])
        assert (table.tab[0, j] == 1).all()


def warm_check():
    seed = 943
    u, w, a, seen = start(seed)
    z = World(seed)
    agent = Decision(seed, z.obs, u.first, "fixed")
    for t in range(WARM):
        p = agent.predict(u.ranks[t], u.free[t])
        r = u.reply(t, p)
        agent.execute(r)
        x, j, _, _ = prompt(t, u, z, agent.i, r, "same")
        agent.receive(x, j)
    np.testing.assert_array_equal(agent.lens.p, a["fixed"].lens.p)
    np.testing.assert_array_equal(agent.physical.model.w.w, a["fixed"].physical.model.w.w)
    np.testing.assert_array_equal(z.obs, w.obs)
    assert len(seen) > 100
    for arm in ARMS:
        s = (u, w, a, seen)
        ta, tb = [], []
        rows = [r for r in session(seed, s, "same", arm, (0, 64), ta) if r["case"] == "decoy"]
        other = list(session(seed, s, "decoy", arm, (0, 64), tb))
        assert ta == tb and rows == other
        # A future rule change cannot affect the already committed forecast.
        tc = []
        list(session(seed, s, "switch", arm, (0, 2), tc))
        assert ta[0][:4] == tc[0][:4]


def order():
    u = Inputs(71)
    env = World(71)
    a = Decision(71, env.obs, u.first, "both")
    original = deepcopy(a.lens)
    a.predict(u.ranks[0])
    a.execute(2)
    assert a.lens.steps == a.physical.steps == 0
    y, j, _, _ = prompt(0, u, env, a.i, 2, "same")
    original.learn(y[a.i], direction(a.i, j))
    a.receive(y, j)
    assert a.lens.steps == a.physical.steps == 1 and a.i == j
    np.testing.assert_array_equal(y, a.reading)
    np.testing.assert_array_equal(original.p, a.lens.p)
    for call in (lambda: a.execute(2), lambda: a.receive(y, j)):
        try:
            call()
        except RuntimeError:
            pass
        else:
            raise AssertionError("replayed event")
    np.testing.assert_array_equal(original.p, a.lens.p)


if __name__ == "__main__":
    math()
    warm_check()
    order()
    print("Posterior enumeration, common prefix, hidden objectives and exact timing passed")
