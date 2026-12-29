"""No reference label other than the next actual observation goes into Sources or Gate."""

import sys
from argparse import ArgumentParser
from pathlib import Path

from connect48 import ARMS, SEEDS, STEPS, WORLDS, Gate, M, Sources, challenges, np, ternary

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from feedback_save import write
finally:
    sys.path.pop(0)

SCALE = 1000000
FIELDS = ("grid", "actual", "goal", "loss", "short", "edited", "changed")
PARTS = ("early", "rest")
MODES = ("live", "matched")


class Counts:
    """Hidden grid labels and desired values used strictly for scoring."""

    def __init__(self, n):
        self.ids = np.arange(n)
        self.arms = np.arange(M)[:, None]
        self.counts = np.zeros((24, 2, M, n, len(FIELDS)), np.int64)

    def add(self, scene, t, forecast, p, g, key, y, plan, truth, mode):
        n = self.ids
        a = self.arms
        logits = p[a, n, key, y]
        original = forecast[a, n, key]
        phase = scene.phase[t]
        goal = (scene.goals[t] == y) if mode == "live" else np.zeros_like(y)
        score = np.stack(
            (
                (forecast == truth).sum(-1),
                original == y,
                goal,
                np.rint(-SCALE * np.log(logits)).astype(np.int64),
                np.rint(SCALE * g).astype(np.int64),
                plan != key % 3,
                (forecast != forecast[1:2]).sum(-1),
            ),
            2,
        )
        self.counts[phase, (scene.relative[t] >= 64).astype(int), a, n] += score

    def rows(self, seeds, world, mode, scene, names=ARMS):
        for block in range(24):
            for j, s in enumerate(seeds):
                for a, arm in enumerate(names):
                    record = dict(
                        seed=s,
                        world=world,
                        mode=mode,
                        block=block + 1,
                        arm=arm,
                        width=scene.lengths[j, block],
                        noise=scene.rates[j, block],
                    )
                    for part, title in enumerate(PARTS):
                        for i, name in enumerate(FIELDS):
                            record[title + "_" + name] = (
                                self.counts[block, part, a, j, i]
                                if mode == "live" or name != "goal"
                                else ""
                            )
                    yield record


def simulate(seeds, scene, steps=STEPS, probe=None, factory=Gate):
    sources = Sources(scene.start)
    live = factory(seeds)
    shared = factory(seeds)
    n = len(seeds)
    people = np.arange(n)
    a = np.arange(M)[:, None]
    u = np.broadcast_to(scene.first, (M, n))
    counts = {mode: Counts(n) for mode in MODES}
    for tick in range(steps):
        f = sources.forecast()
        p, g = live.forecast(f)
        sp, sg = shared.forecast(f.shared())
        snap = ternary(p, scene.start)
        control = ternary(sp, scene.start)
        option = snap.reshape(M, n, 3, 3)[a, people, u]
        proposed = (scene.order[tick] + 3 * (option != scene.goals[tick, :, None])).argmin(-1)
        sent = (proposed + scene.edits[tick]) % 3
        key = 3 * u + sent
        table = scene.tables[people, scene.phase[tick]]
        y = np.where(scene.replace[tick], scene.random[tick], table[people, key])
        shared_key, shared_y, shared_plan = (
            np.broadcast_to(z[1], key.shape) for z in (key, y, proposed)
        )
        counts["live"].add(scene, tick, snap, p, g, key, y, proposed, table, "live")
        counts["matched"].add(
            scene, tick, control, sp, sg, shared_key, shared_y, shared_plan, table, "matched"
        )
        if probe is not None:
            probe(tick, snap, p, g, u, proposed, sent, y, live, control)
        live.update(key, y)
        shared.update(shared_key, shared_y)
        sources.update(key, y)
        u = y
        if tick % 2048 == 0 or tick == steps - 1:
            np.testing.assert_allclose(p.sum(-1), 1, atol=1e-10)
            assert np.array_equal(snap[1], control[1])
            for gate in (live, shared):
                gate.verify()
                assert gate.updates == tick + 1
            sources.pool.verify()
    return counts


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--world", choices=WORLDS)
    args = parser.parse_args()
    for world in WORLDS if args.world is None else (args.world,):
        scene = challenges(SEEDS, world)
        results = simulate(SEEDS, scene)
        for k, v in results.items():
            write(args.out / (world + "-" + k + ".csv"), v.rows(SEEDS, world, k, scene))
        print(world, "done", flush=True)
