"""Verify both gradient rules against PyTorch, indexing, state flow and action credit."""

from copy import deepcopy

from cubes49 import AA, NEAR, OFFSETS, SEEDS, N, loss_grad, np, rng, softmax
from run49 import neighbors, once, response, rules, simulate


def gradients():
    import torch as t
    import torch.nn.functional as F

    t.set_num_threads(1)
    g = rng(49, 11)
    for c in (1, 27, 729):
        x = g.normal(size=(2, c, N))
        q = g.normal(size=(2, N, 3))
        d = g.normal(size=(2, 3, 3))
        y = g.integers(3, size=(2, c))
        for st in (True, False):
            de, dd = loss_grad(x, softmax(x @ q), d, y, hard=st)
            tx = t.tensor(x)
            te = t.tensor(q, requires_grad=True)
            td = t.tensor(d, requires_grad=True)
            prob = (tx @ te).softmax(-1)
            if st:
                hard = F.one_hot(prob.argmax(-1), 3).double()
                prob = hard + prob - prob.detach()
                pred = (prob @ td).softmax(-1)
            else:
                pred = prob @ td.softmax(-1)
            p = pred.gather(-1, t.tensor(y).unsqueeze(-1))
            (-p.log().sum() / c).backward()
            np.testing.assert_allclose(de, te.grad.numpy(), atol=1e-12)
            np.testing.assert_allclose(dd, td.grad.numpy(), atol=1e-12)
    print("All 12 analytical gradient arrays agree with independent autograd.")


def geometry():
    for i, offset in enumerate(OFFSETS):
        for site in (0, 1, 8, 64, 80, 115, 389, 720, 728):
            a, b, c = site // 81, (site // 9) % 9, site % 9
            dx, dy, dz = offset
            assert NEAR[site, i] == 81 * ((a + dx) % 9) + 9 * ((b + dy) % 9) + (c + dz) % 9
    g = rng(129, 3)
    f = g.integers(3, size=(AA, 2, 729), dtype=np.int8)
    sent = g.integers(3, size=(AA, 2))
    x = neighbors(f)
    for seed in SEEDS:
        w, p = rules(seed, "both")
        assert all(np.count_nonzero(m) == 13 and m[-1] == 0 for m in w)
        assert abs(w[0] @ w[1]) <= 2 and (p[0] != p[1]).sum() == 6
        for i in (0, 1):
            z, y = response(x, sent, p[i], w[i])
            for j in range(AA):
                for t in (0, 77, 728):
                    raw = sum(w[i, k] * (int(f[j, 0, NEAR[t, k]]) - 1) for k in range(27))
                    level = 0 if raw < -1 else 2 if raw > 1 else 1
                    assert z[j, 0, t] == level
                    assert y[j, 0, t] == p[i, sent[j, 0], level]
    unique = once(np.array([[4, 4, 2, 9], [2, 1, 7, 4]]))
    assert unique.tolist() == [[False, False, False, True], [False, True, True, False]]


def trace():
    prev = None
    snapshots = []

    def probe(t, model, x, options, plan, sent, guess, code, y, scene):
        nonlocal prev
        assert model.enc.step == t and model.direct.step == t
        if t:
            assert np.array_equal(x[..., OFFSETS.index((0, 0, 0))], prev - 1)
        assert np.array_equal(guess[0, 0], guess[0, 1]) and np.all(y[:, 1] == y[0, 0])
        assert (code >= 0).all() and (code <= 2).all()
        assert (
            options[np.arange(AA)[:, None], np.arange(2), sent] == guess[:, :, scene.sample[t, 0]]
        ).all()
        if t == 52:
            a, b = deepcopy(model), deepcopy(model)
            points = np.tile(scene.sample[t], (2, 1))
            a.learn(plan, y, points)
            b.learn((plan + 1) % 3, y, points)
            assert np.flatnonzero((a.dec.w != b.dec.w).any((1, 2, 3, 4))).tolist() == [4]
            assert np.array_equal(a.direct.w, b.direct.w)
            assert np.array_equal(a.enc.w[5], model.enc.w[5])
            c = deepcopy(model)
            y2 = y.copy()
            y2[:, :, scene.sample[t, 27 - 1]] = (y2[:, :, scene.sample[t, 27 - 1]] + 1) % 3
            c.learn(plan, y2, points)
            assert np.array_equal(a.enc.w[1], c.enc.w[1])
            assert not np.array_equal(a.enc.w[2], c.enc.w[2])
        snapshots.append((guess.copy(), sent.copy(), y.copy()))
        prev = y

    simulate(SEEDS[0], "both", steps=64, on_step=probe, swap_at=56)
    before = snapshots
    snapshots = []
    simulate(SEEDS[0], "field", steps=64, on_step=probe, swap_at=60)
    assert all(np.array_equal(x, y) for a, b in zip(before[:56], snapshots[:56]) for x, y in zip(a, b))
    assert all(np.array_equal(a, b) for a, b in zip(before[56][:2], snapshots[56][:2]))
    assert not np.array_equal(before[56][2], snapshots[56][2])
    print("Neighbor geometry, history, timing, credit, feedback density and frozen weights verified.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    gradients()
    geometry()
    trace()
