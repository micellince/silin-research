"""Compare training gradients against autodiff, and verify commitment and target timing."""

from latent52 import CELLS, SHIFT, Future, Scene, encode, gradients, np, rng, softmax
from run52 import one


def compare():
    import torch

    torch.set_num_threads(1)
    g = rng(5, 7)
    for size in [11, 729]:
        x = encode(g.integers(3, size=(size, 12)))
        w = g.normal(size=(4, 36, 3))
        h = g.normal(size=(4, 3, 3))
        for t in (np.eye(3)[g.integers(3, size=(4, size))], softmax(g.normal(size=(4, size, 3)))):
            gw, gh, loss = gradients(x, softmax(x @ w), h, t)
            tw = torch.tensor(w, requires_grad=True)
            th = torch.tensor(h, requires_grad=True)
            prob = torch.softmax(torch.tensor(x) @ tw, -1) @ torch.softmax(th, -1)
            value = -(torch.tensor(t) * torch.log(prob)).sum(-1).mean(-1)
            value.sum().backward()
            np.testing.assert_allclose(gw, tw.grad.numpy(), rtol=1e-9, atol=1e-11)
            np.testing.assert_allclose(gh, th.grad.numpy(), rtol=1e-9, atol=1e-11)
            np.testing.assert_allclose(loss, value.detach().numpy(), rtol=1e-9, atol=1e-11)


def refused(fn):
    try:
        fn()
    except RuntimeError:
        return
    raise AssertionError("invalid action accepted")


def timing():
    scene = Scene(85, 3)
    model = Future(85)
    fixed = model.teacher[0].copy()
    for i in range(18):
        old = model.teacher.copy()
        refused(lambda: model.commit(0, 1))
        a, b, c = model.predict(scene.current)
        assert a.shape == (8, CELLS) and b.shape == c.shape == (8, 3, CELLS)
        assert all(np.isin(k, [0, 1, 2]).all() for k in (a, b, c))
        refused(lambda: model.predict(scene.current))
        refused(lambda: model.receive(scene.current, SHIFT))
        model.commit(1, 0)
        refused(lambda: model.commit(1, 0))
        y = scene.advance(0)
        np.testing.assert_array_equal(old, model.teacher)
        assert model.w.step == i
        balance = model.arms.index("balance")
        scrambled = model.arms.index("scramble")
        if i == 0:
            targets = model.targets(y, SHIFT)
            np.testing.assert_allclose(targets[balance, SHIFT], targets[scrambled])
            np.testing.assert_allclose(targets.sum(-1), 1)
        model.receive(y, SHIFT)
        refused(lambda y=y: model.receive(y, SHIFT))
        np.testing.assert_array_equal(fixed, model.w.w[0])
        np.testing.assert_array_equal(fixed, model.teacher[0])
        np.testing.assert_allclose(model.teacher[1:], 0.99 * old[1:] + 0.01 * model.w.w[1:])
    # Feedback to the diagnostic readout never feeds the predictor.
    s = Scene(8, 1)
    m = Future(8)
    z = Future(8)
    for t in range(24):
        z.readout[:] = np.arange(9).reshape(3, 3)
        for e in (m, z):
            e.predict(s.current)
            e.commit(0, t % 3)
        y = s.advance(t % 3)
        for e in (m, z):
            e.receive(y, SHIFT)
        np.testing.assert_array_equal(m.w.w, z.w.w)
        np.testing.assert_array_equal(m.d.w, z.d.w)
    assert sorted(SHIFT.tolist()) == list(range(CELLS))
    for j in [0, 1, 3, 6]:
        env = Scene(8, j)
        assert env.keep.sum() == j and bool(env.keep[0]) == bool(j)
        for perm in env.effect.T:
            assert sorted(perm) == [0, 1, 2]
        rec = list(one(8, j, (0, 1, 4)))
        assert len(rec) == 16 and len({r["hit"] for r in rec[:8]}) == 1


if __name__ == "__main__":
    compare()
    timing()
    print(
        "Numerical gradient, future-only target, three symbols, no readout leakage and world controls OK"
    )
