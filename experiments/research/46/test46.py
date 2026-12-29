"""Structural tests. Exercises the original two PyTorch cubes and the optimized local step."""

from copy import deepcopy

from core46 import (
    ARMS,
    NEAR,
    OFFSETS,
    SEEDS,
    Learners,
    N,
    direction,
    initial,
    laws,
    np,
    run,
    stimuli,
    t,
    trits,
)
from variants46 import NEW, produce


@t.no_grad()
def reference():
    # A full 9x9x9 pass from the original network. Use a mixture of all nine combinations.
    seeds = SEEDS + NEW
    models = Learners(seeds)
    generator = np.random.default_rng(17831)
    answers = [initial(s)[0] for s in seeds]
    for i in range(34):
        if i in (0, 1, 33):
            guesses = models.predict()
            for j, net in enumerate(answers):
                w = t.tensor(models.W[0, j])
                net.inner[-1].weight.copy_(w[:-1].T)
                net.inner[-1].bias.copy_(w[-1])
                code = t.arange(N).roll(i + j) % 9
                a, b = (code // 3 - 1)[None].double(), (code % 3 - 1)[None].double()
                zero = t.zeros_like(a)
                logit, hidden = net(a, b, zero, zero)
                step = NEAR[:, OFFSETS.index(direction(seeds[j]))]
                assert t.equal(trits(logit)[0] + 1, t.from_numpy(guesses[0, j])[code[step[step]]])
                assert (hidden.abs() <= 1).all()
                # The active address follows the two-hop direction and becomes the following input.
                destination = 0
                for _ in range(12):
                    following = int(t.where(step[step] == destination)[0].item())
                    assert int(step[step[following]]) == destination
                    destination = following
        samples = generator.integers(3, size=(4, len(ARMS), len(seeds)))
        before = models.W.copy()
        models.observe(*samples)
        assert np.array_equal(before[2], models.W[2])
        # Independent single-row calculation of the online adjustment.
        u, _, r, y = samples[:, 0, 0]
        h = models.h[0]
        x = h[3 * u + r]
        v = np.linalg.solve(h.T @ h + 0.02 * np.eye(25), x)
        expected = before[0, 0] + 0.6 * np.outer(v, (models.readout[0] == y) - x @ before[0, 0]) / (
            v @ x
        )
        np.testing.assert_allclose(expected, models.W[0, 0], atol=1e-11)
    print("192 full PyTorch cubes match, including updated hidden-to-code weights.")


def causality():
    seeds = SEEDS[:5]
    stream = stimuli(seeds)
    law = laws(seeds)
    baseline, net, u = run(seeds, stream, law, stop=350)
    # Change an outcome that has not arrived. Earlier forecasts, including the current one, must be identical.
    rival = law.copy()
    rival[1] = (rival[0] + 1) % 3
    alternative, _, _ = run(seeds, stream, rival, stop=350, epochs=lambda t: int(t >= 210))
    for name in ("u", "guess", "plan", "execute"):
        assert np.array_equal(baseline[name][:211], alternative[name][:211])
    assert np.all(baseline["following"][210] != alternative["following"][210])
    assert np.any(baseline["guess"][211, 0] != alternative["guess"][211, 0])
    assert np.array_equal(baseline["guess"][:, 2], alternative["guess"][:, 2])
    # Identical initial states and same feedback. A different signal about the plan alone
    # may affect the deliberately flawed planned control only.
    twin = deepcopy(net)
    plan = np.zeros_like(u)
    net.observe(u, plan, plan, u)
    twin.observe(u, plan + 1, plan, u)
    assert np.flatnonzero((twin.W != net.W).any(axis=(1, 2, 3))).tolist() == [ARMS.index("planned")]
    # Restore weights, last event, pending updates, and live input at a shift boundary.
    whole, whole_net, terminal = run(seeds, stream, law, stop=3261)
    first, prefix, at = run(seeds, stream, law, stop=2999)
    rest, final, end = run(
        seeds, stream, law, agent=deepcopy(prefix), start=2999, checkpoint=at, stop=3261
    )
    for k in whole:
        assert np.array_equal(whole[k], np.concatenate((first[k], rest[k])))
    assert np.array_equal(whole_net.W, final.W) and np.array_equal(terminal, end)
    # Re-execute the same events one by one with a different set of learners.
    details, _, _, _, _ = produce(seeds=seeds, until=3261)
    for a in ("u", "guess", "plan"):
        assert np.array_equal(details[a][:3261, 0], whole[a][:, 0])
    print(
        "Future edits, plan versus execution, pause and resume, and independent implementations agree."
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    reference()
    causality()
