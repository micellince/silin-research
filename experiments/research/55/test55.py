"""Compare uninterrupted and migrated execution, including feedback not yet received."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from cycle55 import ARMS, Loop, np
from run55 import Inputs, World, step
from snapshot55 import dump, load, save


def reject(a, call):
    before = dump(a)
    try:
        call()
    except (RuntimeError, ValueError):
        pass
    else:
        raise AssertionError("invalid event accepted")
    assert before == dump(a)


def transitions():
    env = World(11)
    a = Loop(11, env.obs)
    reject(a, lambda: a.execute(1, 1))
    reject(a, lambda: a.observe(0, env.obs, 0))
    reject(a, lambda: a.predict(2, 4, 2, [1, 0, 2]))
    reject(a, lambda: a.predict(1, 4, 2, [1, 1, 2]))
    a.predict(1, 4, 2, [1, 0, 2])
    reject(a, lambda: a.observe(1, env.obs, 2))
    reject(a, lambda: a.execute(1, 6))
    reject(a, lambda: a.predict(1, 0, 1, [0, 1, 2]))
    w = a.net.model.w.w.copy()
    d = a.net.model.d.w.copy()
    b = a.belief.flat.copy()
    a.execute(1, (a.plan + 1) % 3)
    np.testing.assert_array_equal(w, a.net.model.w.w)
    np.testing.assert_array_equal(d, a.net.model.d.w)
    np.testing.assert_array_equal(b, a.belief.flat)
    assert a.actuator.steps == 1 and a.finished == a.net.steps == 0
    reject(a, lambda: a.execute(1, 2))
    reject(a, lambda: a.observe(1, env.obs[:100], 2))
    reject(a, lambda: a.observe(1, env.obs, 4))
    reject(a, lambda: a.observe(2, env.obs, 2))
    new, _, _ = env.step(a.sent, 4, 0)
    a.observe(1, new, None)
    assert a.net.steps == a.finished == 1 and not a.belief.steps[0]
    np.testing.assert_array_equal(b, a.belief.flat)
    assert not np.array_equal(w, a.net.model.w.w)
    reject(a, lambda: a.observe(1, new, None))
    reject(a, lambda: a.predict(1, 0, 1, [0, 1, 2]))
    with TemporaryDirectory() as tmp:
        dest = Path(tmp) / "state"
        save(a, dest)
        assert dump(load(dest.read_bytes())) == dump(a)
        assert list(Path(tmp).iterdir()) == [dest]


def migrations():
    def resume(x):
        blob = dump(x)
        z = load(blob)
        assert blob == dump(z)
        return z

    sizes = {}
    for j, arm in enumerate(ARMS):
        seed = 220 + j
        u = Inputs(seed)
        x = World(seed)
        y = deepcopy(x)
        a = Loop(seed, x.obs, arm)
        clone = load(dump(a))
        for t in range(35):
            # Force alternating executions in this short test.
            u.act = lambda name, t, p: (p + t % 3) % 3
            a, r = step(t, "stable", u, x, a)
            clone, s = step(t, "stable", u, y, clone, position=resume)
            assert r == s and dump(clone) == dump(a)
        sizes[arm] = len(dump(a))
    print("No state change on invalid events, 420 exact checkpoint round trips, bytes", sizes)


if __name__ == "__main__":
    transitions()
    migrations()
