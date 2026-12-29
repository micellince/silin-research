"""Check the batched code against independent enumeration on a known short history."""

from itertools import permutations, product

from run51 import CASES, Filter, np, sample, simulate


def refusal(call):
    try:
        call()
    except RuntimeError:
        return
    raise AssertionError("bad transition accepted")


def enumerate_history():
    modes = list(product(range(5), permutations(range(3))))
    h = [1, 2, 0]
    y = 2
    m = Filter(np.array([h]), np.array([y]))
    u = np.array([1])
    refusal(lambda: m.commit(u))
    refusal(lambda: m.receive(u))
    for x, chosen, next_y in zip([2, 2, 1, 1, 1, 0, 2], [2, 2, 0, 2, 1, 1, 0], [2, 1, 0, 0, 2, 1, 2]):
        prior = m.w[:, 0, :].copy()
        d, p = m.predict(np.array([x]))
        refusal(lambda: m.predict(u))
        refusal(lambda: m.receive(u))
        for a in range(3):
            np.testing.assert_allclose(p[a, 0], sum(prior[a, :6]))
            for r in range(3):
                for future in range(3):
                    terms = [
                        0.9 if perm[(r, x, h[0], h[2], y)[kind]] == future else 0.05
                        for kind, perm in modes
                    ] + [1 / 3]
                    np.testing.assert_allclose(
                        d[a, 0, r, future], sum(t * w for t, w in zip(terms, prior[a]))
                    )
        m.commit(np.array([chosen]))
        refusal(lambda: m.commit(u))
        np.testing.assert_array_equal(prior, m.w[:, 0])
        m.receive(np.array([next_y]))
        refusal(lambda: m.receive(u))
        for a in range(3):
            weight = [
                0.9 if perm[(chosen, x, h[0], h[2], y)[kind]] == next_y else 0.05
                for kind, perm in modes
            ] + [1 / 3]
            post = weight * prior[a]
            post /= sum(post)
            if a == 2:
                post = post * 0.995 + np.array([1 / 36] * 30 + [1 / 6]) * 0.005
            np.testing.assert_allclose(m.w[a, 0], post)
        h = [chosen] + h[:2]
        y = next_y


def audit_stream():
    steps = 3110
    key, h, x, edit, off, noise, random = sample(9, steps)
    sent = (x + off * (edit < 250)) % 3
    history = list(h[:3])[::-1] + list(sent)
    last = np.full(7, h[3])

    def inspect(t, net, cue, prob, confidence, r, clean, y):
        np.testing.assert_allclose(prob.sum(-1), 1, atol=1e-12)
        np.testing.assert_array_equal(net.last, last)
        np.testing.assert_array_equal(r, sent[t])
        assert net.steps == t
        for j, k in enumerate(CASES):
            c = j if k != "switch" else (0, 1, 3, 0)[t // 1024]
            if c == 5:
                assert y[j] == random[t]
                continue
            for act in range(3):
                source = [act, x[t], history[t + 2], history[t], last[j]][c]
                assert clean[j, act] == key[source]
            assert y[j] == (random[t] if noise[t] else clean[j, sent[t]])
        last[:] = y

    _, ev = simulate((9,), 250, steps, inspect)
    for j, k in enumerate([1, 2, 3, 4, 8, 16], start=1):
        assert (ev[j, :, :, 1] == np.flatnonzero(sent != x)[k - 1] + 1).all()


if __name__ == "__main__":
    enumerate_history()
    audit_stream()
    simulate((33, 34), 0, 200)
    print(
        "All 31 likelihood terms, timing, history, source changes, alternate scoring and paired twins OK"
    )
