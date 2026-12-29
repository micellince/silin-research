"""New tests for skewed observations and mixtures."""

from latent52 import EYE, SHIFT, Future
from skew52 import WORLDS, Alternate, World, np, one


def check():
    for a, b in zip(WORLDS[:2], WORLDS[2:]):
        s = World(112, a)
        z = World(112, b)
        init = z.big
        for t in range(300):
            s.advance(t % 3)
            z.advance(t % 3)
            assert z.big == init
            np.testing.assert_array_equal(s.hidden == s.big, z.hidden == z.big)
    model = Alternate(81)
    scene = World(81, "rotating")
    original = Future(81)
    for t in range(64):
        before = model.history.copy()
        _, _, a = model.predict(scene.current)
        _, _, b = original.predict(scene.current)
        np.testing.assert_array_equal(before, model.history)
        for k in ("plain", "sharp", "balance", "direct"):
            np.testing.assert_array_equal(a[model.arms.index(k)], b[original.arms.index(k)])
        model.commit(1, t % 3)
        original.commit(1, t % 3)
        y = scene.advance(t % 3)
        model.receive(y, None)
        original.receive(y, SHIFT)
    np.testing.assert_allclose(model.history.sum(1), 1)
    m = Alternate(80)
    target = m.targets(scene.current, None)
    np.testing.assert_allclose(target[5], 0.75 * target[2] + 0.25 * EYE[scene.current[:, 0]])
    np.testing.assert_allclose(target.sum(-1), 1)
    for k in WORLDS:
        r = list(one(17, k, (0, 1, 2)))
        assert len(r) == 14
    print("Common switch paths, identical base procedures, hidden frequencies and balances OK")


if __name__ == "__main__":
    check()
