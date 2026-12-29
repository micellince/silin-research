"""Causal interventions on the inputs, slot bookkeeping and a scalar Bayes reference."""

from copy import deepcopy

from learn47 import CHANGE, NOISE, Learners, M, np
from run47 import SEEDS, episodes, simulation


def learner_checks():
    generator = np.random.default_rng(70279)
    n = 4
    start = generator.integers(3, size=(n, 9))
    agents = Learners(start)
    prob = np.full((len(NOISE), 9, 3), 1 / 3)
    weights = np.ones(len(NOISE)) / len(NOISE)
    for step in range(600):
        # All inputs and executed actions are generated independently here.
        table = (np.arange(9) // 3 + np.arange(9) % 3 + step // 120) % 3
        key = np.broadcast_to(generator.integers(9, size=n), (M, n))
        y = table[key]
        k = int(key[3, 0])
        v = y[3, 0]
        prior = weights.copy()
        for i, (noise, change) in enumerate(zip(NOISE, CHANGE)):
            evidence = 0
            for b in range(3):
                prob[i, k, b] *= noise / 3 + (1 - noise) * (b == v)
                evidence += prob[i, k, b]
            weights[i] = prior[i] * evidence
            prob[i, k] = (1 - change) * prob[i, k] / evidence + change / 3
        weights = 0.998 * weights / weights.sum() + 0.002 / len(weights)
        agents.learn(key, y)
        np.testing.assert_allclose(weights, agents.mass[0], atol=1e-12)
        np.testing.assert_allclose(prob.transpose(1, 0, 2), agents.belief[0], atol=1e-12)
        if step % 32 == 0:
            agents.verify()
            before = agents.predict()
            np.testing.assert_array_equal(before, agents.predict())
            np.testing.assert_allclose(agents.mass[:n], agents.mass[-n:])
            assert np.array_equal(agents.members[:n, :, agents.shifter], agents.members[n:])
    assert agents.size.min() >= 2
    original = agents.predict()
    copy = deepcopy(agents)
    copy.members[:] = np.roll(copy.members, 1, axis=2)
    assert (original[:4] == copy.predict()[:4]).all()
    # No rewrites in other individuals after one receives a different input.
    solo = deepcopy(agents)
    perturb = y.copy()
    perturb[:, 0] = (perturb[:, 0] + 1) % 3
    agents.learn(key, y)
    solo.learn(key, perturb)
    assert np.array_equal(agents.predict()[:, 1:], solo.predict()[:, 1:])
    assert (agents.predict()[0, 0] != solo.predict()[0, 0]).any()


def time_checks():
    seeds = SEEDS[:4]
    f = episodes(seeds, "repeat")
    other = deepcopy(f)
    other.tables = (f.tables + 1) % 3
    other.replace[:333] = False
    f.replace[:333] = False
    other.tables[:, 0] = f.tables[:, 0]
    other.tables[:, 1] = (f.tables[:, 0] + 1) % 3
    other.phase[231:] = 1
    a, b = (simulation(w, length=333) for w in (f, other))
    for key in ("u", "snap", "executed", "proposed"):
        assert np.array_equal(a[key][:232], b[key][:232])
    assert np.all(a["y"][231] != b["y"][231])
    assert np.any(a["snap"][232] != b["snap"][232])
    replay = simulation(f, {k: v[:, 3] for k, v in a.items()}, length=333)
    assert (replay["u"] == a["u"][:, 3:4]).all()
    assert (replay["executed"] == a["executed"][:, 3:4]).all()
    assert np.array_equal(replay["snap"][:96, 3], replay["snap"][:96, 4])
    for s in range(4):
        assert np.array_equal(f.tables[s, :2], episodes(seeds, "fresh").tables[s, :2])


def restart_checks():
    from restart47 import NEW, Restart, challenges

    for kind in ("mixed", "bursts"):
        case = challenges(NEW[:4], kind)
        # Keep the first five conditions intact after introducing the sixth.
        old = simulation(case, length=320)
        new = simulation(case, length=320, factory=Restart)
        for k in old:
            assert np.array_equal(old[k][:, :5], new[k][:, :5])
        replay = simulation(case, {k: v[:, 3] for k, v in new.items()}, length=320, factory=Restart)
        for k in ("u", "executed", "y", "saved", "bank"):
            assert (replay[k][:, 4] == replay[k][:, 5]).all()
        direct = Restart(case.start)
        for i in range(320):
            values = direct.predict()
            assert (values == new["snap"][i]).all()
            key = 3 * new["u"][i] + new["executed"][i]
            direct.learn(key, new["y"][i])
            if direct.steps % 4 == 0:
                assert np.all(direct.scratch[:, (direct.steps // 4) % 8] == 1 / 3)
        direct.verify()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    learner_checks()
    time_checks()
    restart_checks()
    print(
        "Passed scalar update, independent states, memory displacement, intervention and replay checks."
    )
