"""Exact enumeration of latent paths checks before-action probabilities and model mixing."""

from itertools import permutations, product

from clock51 import Bank, histories, np


def count_path(xs, rs, ys):
    n = len(xs)
    weights = np.zeros((4, 2, 6))
    for seq in product(range(2), repeat=n + 1):
        for k, perm in enumerate(permutations(range(3))):
            values = np.full(4, 1 / 12)
            for t, (x, r, y) in enumerate(zip(xs, rs, ys)):
                if perm[(x, r)[seq[t]]] == y:
                    values *= 0.9
                else:
                    values *= 0.05
                switches = np.array([0, 0.005, 0.005 * (x != r), 0.05 * (x != r)])
                values *= switches if seq[t] != seq[t + 1] else (1 - switches)
            weights[:, seq[-1], k] += values
    return weights


def check():
    net = Bank(1)
    x = [1, 2, 0, 1, 1, 2, 1]
    r = [1, 2, 2, 1, 1, 0, 2]
    y = [0, 1, 0, 0, 1, 2, 0]
    for n in range(len(x)):
        w = count_path(x[:n], r[:n], y[:n])
        joint = w.sum((1, 2))
        truth = joint / joint.sum()
        np.testing.assert_allclose(net.model[:, 0], truth)
        np.testing.assert_allclose(net.mass[:, 0], w / joint[:, None, None])
        forecast, belief, _ = net.forecast(np.array([x[n]]))
        np.testing.assert_allclose(forecast.sum(-1), 1)
        np.testing.assert_allclose(belief[-1, 0], w[:, 1].sum() / joint.sum())
        np.testing.assert_allclose(forecast[-1, 0], (forecast[:4, 0] * truth[:, None, None]).sum(0))
        net.commit(np.array([r[n]]))
        net.observe(np.array([y[n]]))
    v = histories([3, 5], 20, steps=2048)
    assert (v[:2, :, :, :, 0].sum((0, 1)) == 2048).all()
    print("Exact switch paths, predictive mixtures and periods OK")


if __name__ == "__main__":
    check()
