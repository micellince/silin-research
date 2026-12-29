"""Verify the update from an objection or its absence separately from grid training."""

from silence56 import CELLS, RATES, WARM, Evidence, N, Timing, np, signal, start, stream, trial


def one_step():
    gen = stream(614, 17)
    frame = gen.integers(3, size=(CELLS, 12))
    for label in ("approve", "skip", "calibrated", "uncertain"):
        model = Evidence(label, 1 if label == "calibrated" else None)
        expected = model.p.copy()
        for i in range(128):
            seen = i % 7 == 0
            j = (i + (2 if seen else 77)) % CELLS
            model.next(i, frame, j)
            if not seen and label == "skip":
                np.testing.assert_allclose(expected, model.p)
                continue
            for k in range(3):
                for ix in range(36):
                    good = frame[i, ix // 3] == ix % 3
                    if label in ("approve", "skip"):
                        q = 0.2 if good else 0.8
                    else:
                        weight = 0.9 if good else 0.05
                        q = weight * RATES[k, 0] + (1 - weight) * RATES[k, 1]
                    expected[k, ix] *= q if seen else 1 - q
            expected /= expected.sum()
            if label in ("approve", "skip"):
                expected = expected * 0.995 + 0.005 / 108
            np.testing.assert_allclose(expected, model.p)
            assert abs(model.totals.sum() - 1) < 1.0e-12
    x = Evidence("calibrated", 2)
    for i in range(100):
        x.next(i, frame, i + (2 if i % 8 == 0 else 4))
    np.testing.assert_allclose(x.totals, np.full(36, 1 / 36))


def silent():
    s = 1380
    st = start(s)
    u, w, base, _ = st
    v = Timing(s)
    draws = np.ones(N)
    a = list(trial(s, st, v, draws, 0, "skip", (0, 128)))[0]
    b = list(trial(s, st, v, draws, 2, "calibrated", (0, 128)))[0]
    assert a["updates"] == 0 and b["updates"] == 128
    assert a["goal"] == b["goal"] and a["square"] == b["square"]
    assert a["missed"] + a["goal"] == 128 and a["events"] == 0
    assert base["both"].physical.steps == w.actions == WARM
    for outcome in (True, False):
        g, j, success, event = signal(u, v, np.full(N, 0 if outcome else 1), WARM, w, 44, 0, 1)
        assert event == outcome
        assert (abs(j - 44) in (2, CELLS - 2)) == outcome


if __name__ == "__main__":
    one_step()
    silent()
    print("Omission evidence, exogenous signals and count identities passed")
