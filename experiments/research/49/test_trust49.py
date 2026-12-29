"""Check that backups and challengers are only used after they make a forecast."""

from trust49 import (
    ARMS,
    CELLS,
    TEST,
    TOTAL,
    WARM,
    Learners,
    Parameters,
    case,
    mapping,
    neighbors,
    np,
    rng,
    stimuli,
    warm,
)


def units():
    z = np.arange(CELLS) % 3
    assert np.array_equal(mapping(z, (z + 2) % 3, 0.40, True).argmax(-1), [2, 0, 1])
    # A mapping that holds on just one half must not pass.
    partial = z.copy()
    partial[1::2] = (z[1::2] + 1) % 3
    assert mapping(z, partial, 0.40, True) is None
    start = Parameters(91)
    a = Learners(91, start)
    n = len(ARMS)
    x = neighbors(rng(1, 7).integers(3, size=(n, CELLS)))
    actions = np.zeros(n, dtype=int)
    for step in range(3):
        p = np.tile(z, (n, 1))
        y = rng(step, 1).integers(3, size=(n, CELLS))
        flags = a.receive(x, actions, p, p, y)
        if step < 2:
            assert not flags[:, 3:].any()
        else:
            assert flags[0, 3] and flags[3, 4]
    assert a.challenger is not None
    for step in range(8):
        v = a.challenger
        code = v.encode(x[-1:])[0]
        target = v.d[0, 0].argmax(-1)[code]
        y[-1] = target
        p[-1] = (target + 1) % 3
        flags = a.receive(x, actions, p, p, y)
        assert bool(flags[4, 4]) == (step == 7)
    assert a.challenger is None and a.online.age[4] == 9


def intact():
    seed = 4951
    scene = stimuli(seed, WARM + TOTAL)
    trained, state = warm(seed, scene)
    before = trained.w.copy()
    data = []

    def probe(t, x, r, z, pred, y):
        if t == 0:
            data.append((x.copy(), r.copy(), z.copy(), pred.copy(), y.copy()))

    mask = rng(seed, 99).random((TEST, CELLS))
    for kind in ("noise60", "code"):
        case(seed, kind, scene, trained, state, mask, probe)
    assert np.array_equal(trained.w, before)
    assert all(np.array_equal(left, right) for left, right in zip(data[0][:-1], data[1][:-1]))
    assert not np.array_equal(data[0][-1], data[1][-1])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    units()
    intact()
    print("Cross-check, switch timing, unchanged prefix and frozen archive agree.")
