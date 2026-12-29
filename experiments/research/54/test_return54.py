"""The zero-reset branch must be identical to pause under any sequence of observations."""

from return54 import SEEDS, Routing, np, random, schedule


def test():
    g = random(9, 1)
    router = Routing()
    for t in range(1024):
        sensor = g.dirichlet([0.3, 0.3, 0.3], size=(3, 12))
        answer = router.predict(sensor)
        ref = router.base.forecast(sensor[None])[:2, :, 0]
        np.testing.assert_allclose(answer[:, :2], ref.transpose(1, 0, 2, 3), atol=1e-11)
        np.testing.assert_allclose(answer.sum(-1), 1)
        np.testing.assert_allclose(
            answer[:, -1], (answer[:, 1:-1] * router.model[:, :, None, None]).sum(1)
        )
        new = g.integers(3, size=12)
        outcome = g.integers(3, size=4)
        router.update(new, outcome)
        np.testing.assert_allclose(router.a[:, 0], router.base.active, atol=1e-11)
        np.testing.assert_allclose(router.wait[:, 0], router.base.idle, atol=1e-11)
    for seed in SEEDS:
        parts = list(schedule(seed))
        assert len(parts) == 145
        old = parts[0][3]
        for i in range(24):
            batch = parts[1 + 6 * i : 7 + 6 * i]
            sw = batch[0][4]
            assert not sw[0] and sw[1]
            assert sum(u[2] for u in batch) == batch[0][5]
            for j, u in enumerate(batch):
                assert u[0] == i and u[1] == j
                if j <= 1:
                    assert u[3] is None
                else:
                    np.testing.assert_array_equal(old ^ sw, u[3])
            old = batch[-1][3]
    print("Full output agreement with 54, mixtures and 768 hidden schedules OK")


if __name__ == "__main__":
    test()
