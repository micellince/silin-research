"""Finite differences, original control trajectories and a future intervention."""

from copy import deepcopy

from connect48 import LR, SEEDS, Gate, M, Restart, Sources, challenges, np, simulation
from run48 import simulate


def gradient():
    seeds = SEEDS[:3]
    network = Gate(seeds)
    npg = np.random.default_rng(2049)
    synth = Sources(npg.integers(3, size=(len(seeds), 9)))
    for turn in range(38):
        f = synth.forecast()
        key = npg.integers(9, size=(M, len(seeds)))
        y = npg.integers(3, size=key.shape)
        if turn == 37:
            base = deepcopy(network)
        p, _ = network.forecast(f)
        if turn == 37:
            np.testing.assert_allclose(
                f.prior,
                f.base[..., None, None] * f.short + (1 - f.base[..., None, None]) * f.long,
                atol=1e-14,
            )
            np.testing.assert_allclose(p.sum(-1), 1, atol=1e-12)
        network.update(key, y)
        synth.update(key, y)
    eps = 1e-5
    for param, index in [
        ("w", (3, 1, 0, 4)),
        ("v", (3, 1, 4)),
        ("b", (2, 1)),
        ("b", (3, 1)),
        ("b", (4, 1)),
        ("b", (5, 1)),
    ]:
        a, i = index[:2]
        label = y[a, i] if a != 5 else key[a, i] % 3
        loss = []
        for delta in (eps, -eps):
            alt = deepcopy(base)
            getattr(alt, param)[index] += delta
            probabilities = alt.forecast(f)[0]
            loss.append(-np.log(probabilities[a, i, key[a, i], label]))
        expect = (loss[0] - loss[1]) / (eps * 2)
        value = (getattr(base, param)[index] - getattr(network, param)[index]) / LR
        assert abs(expect) > 1e-12
        np.testing.assert_allclose(value, expect, atol=2e-9)
    assert np.array_equal(network.w[:3], base.w[:3])
    assert (network.w[3] != base.w[3]).any()
    for method, args in ((network.update, (key, y)),):
        try:
            method(*args)
        except RuntimeError:
            pass
        else:
            raise AssertionError("Duplicate outcome accepted")


def closed_loop():
    seeds = SEEDS[:3]
    scene = challenges(seeds, "mixed")
    scene.replace[:222] = False
    other = deepcopy(scene)
    other.tables[:, 1] = (other.tables[:, 0] + 1) % 3
    other.phase[213:] = 1
    log = []

    def probe(tick, snap, p, g, u, proposal, sent, y, gate, control):
        assert tick == gate.updates
        log.append((snap.copy(), proposal.copy(), sent.copy(), y.copy(), u.copy(), control.copy()))

    simulate(seeds, scene, steps=384, probe=probe)
    array = [np.stack(v) for v in zip(*log)]
    assert (array[3][:-1] == array[4][1:]).all()
    old = simulation(scene, length=384, factory=Restart)
    for i, k in enumerate(("snap", "proposed", "executed", "y", "u")):
        assert np.array_equal(array[i][:, :2], old[k][:, 4:])
    log.clear()
    simulate(seeds, other, steps=222, probe=probe)
    after = [np.stack(v) for v in zip(*log)]
    for i in (0, 1, 2, 4, 5):
        assert np.array_equal(array[i][:214], after[i][:214])
    assert (array[3][213] != after[3][213]).all()
    assert (array[0][214:][0:8] != after[0][214:]).any()
    print("Matched 47 actions and outcomes. Changed futures have no retroactive effect.")


def compare_variants():
    from split48 import Split

    seeds = SEEDS[:3]
    scene = challenges(seeds, "repeat")
    a = simulate(seeds, scene, steps=280)
    b = simulate(seeds, scene, steps=280, factory=Split)
    for k in a:
        assert np.array_equal(a[k].counts[:, :, [0, 1, 3]], b[k].counts[:, :, [0, 1, 3]])
    print("Same controls under the follow-up. Both active and matched conditions agree.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    gradient()
    print("Six finite differences match, including echo and direct.")
    closed_loop()
    compare_variants()
