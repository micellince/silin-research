"""The world knows the hidden tables. The observer records pre-action decisions only."""

import sys
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path

from learn47 import ARMS, Learners, M, np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from feedback_save import write
finally:
    sys.path.pop(0)

SEEDS = tuple(range(4701, 4749))
WORLDS = ("quiet", "local", "repeat", "fresh")
BLOCKS = 24
STEPS = 24000
BOTH = ("live", "matched")


def rng(s, j):
    return np.random.default_rng([s, j])


def rules(s, kind):
    g = rng(s, 87)
    now = np.stack([g.permutation(3) for _ in range(3)])
    history = [now]
    for step in range(1, BLOCKS):
        if kind == "quiet":
            new = now
        elif kind == "repeat" and step > 1:
            new = history[step % 2]
        else:
            while True:
                new = now.copy()
                for row in [g.integers(3)] if kind == "local" else range(3):
                    i, j = g.permutation(3)[:2]
                    new[row, [i, j]] = new[row, [j, i]]
                if kind != "fresh" or not any(np.array_equal(new, a) for a in history):
                    break
        now = new
        history.append(now)
    data = np.stack(history).reshape(BLOCKS, 9)
    assert ((data[1:] != data[:-1]).sum(-1) == dict(quiet=0, local=2, repeat=6, fresh=6)[kind]).all()
    return data


@dataclass
class Episodes:
    tables: np.ndarray
    lengths: np.ndarray
    rates: np.ndarray
    phase: np.ndarray
    relative: np.ndarray
    start: np.ndarray
    first: np.ndarray
    goals: np.ndarray
    order: np.ndarray
    edits: np.ndarray
    replace: np.ndarray
    random: np.ndarray


def episodes(seeds, kind):
    offsets = np.stack([rng(s, 51).integers(0, 481, size=BLOCKS // 2) for s in seeds])
    widths = np.stack(
        [rng(s, 52).permutation(np.r_[1000 + d, 1000 - d]) for s, d in zip(seeds, offsets)]
    )
    rates = np.stack([rng(s, 53).permutation([0, 10, 30, 60] * 6) for s in seeds])
    phase = np.stack([np.repeat(np.arange(BLOCKS), w) for w in widths], 1)
    starts = widths.cumsum(1) - widths
    j = np.arange(len(seeds))
    rel = np.arange(STEPS)[:, None] - starts[j, phase]
    return Episodes(
        np.stack([rules(s, kind) for s in seeds]),
        widths,
        rates,
        phase,
        rel,
        np.stack([rng(s, 54).integers(3, size=9) for s in seeds]),
        np.array([rng(s, 55).integers(3) for s in seeds]),
        np.stack([rng(s, 56).integers(3, size=STEPS) for s in seeds], 1),
        np.stack([rng(s, 57).random((STEPS, 3)).argsort(-1) for s in seeds], 1),
        np.stack([rng(s, 58).choice([0, 1, 2], p=[0.75, 0.125, 0.125], size=STEPS) for s in seeds], 1),
        np.stack([rng(s, 59).integers(100, size=STEPS) for s in seeds], 1) < rates[j, phase],
        np.stack([rng(s, 60).integers(3, size=STEPS) for s in seeds], 1),
    )


def simulation(scene, observed=None, length=STEPS, factory=Learners):
    n = len(scene.first)
    j = np.arange(n)
    a = np.arange(M)[:, None]
    agent = factory(scene.start)
    u = np.broadcast_to(scene.first, (M, n))
    item = (length, M, n)
    log = {
        k: np.empty(item, dtype="uint8") for k in ("u", "proposed", "executed", "y", "bank", "saved")
    }
    log["snap"] = np.empty((*item, 9), dtype="uint8")
    for t in range(length):
        snap = agent.predict()
        phase = scene.phase[t]
        log["u"][t], log["snap"][t] = u, snap
        log["bank"][t, :4] = 0
        log["bank"][t, 4:] = agent.vote[:, 0].reshape(2, n) < 0.5
        if observed is None:
            candidate = snap.reshape(M, n, 3, 3)[a, j, u]
            proposal = (
                scene.order[t, None] + 3 * (candidate != scene.goals[t, None, :, None])
            ).argmin(2)
            sent = (proposal + scene.edits[t]) % 3
        else:
            proposal, sent = (
                np.broadcast_to(observed[k][t], u.shape) for k in ("proposed", "executed")
            )
        key = 3 * u + sent
        clean = scene.tables[j, phase, key]
        y = np.where(scene.replace[t], scene.random[t], clean)
        if observed is not None:
            assert (y == observed["y"][t]).all()
        log["proposed"][t], log["executed"][t], log["y"][t] = proposal, sent, y
        log["saved"][t, :4] = 0
        log["saved"][t, 4:] = agent.learn(key, y)
        u = y
        if (t + 1) % 2000 == 0:
            agent.verify()
    agent.verify()
    assert (log["y"][:-1] == log["u"][1:]).all()
    assert (log["snap"][0] == scene.start).all()
    if observed is not None:
        for field in observed:
            assert np.array_equal(log[field][:, 3], observed[field][:length])
    return log


def rows(seeds, world, scene, data, protocol, names=ARMS):
    # Use a segmented sum per seed to count pre-action evidence on touched vs untouched entries.
    for j, s in enumerate(seeds):
        start = 0
        for block, width in enumerate(scene.lengths[j]):
            cut = slice(start, start + width)
            snap = data["snap"][cut, :, j]
            table = scene.tables[j, block]
            key = data["u"][cut, :, j] * 3 + data["executed"][cut, :, j]
            y = data["y"][cut, :, j]
            ideal = table[key]
            assert (
                np.where(scene.replace[cut, j, None], scene.random[cut, j, None], ideal) == y
            ).all()
            correct = snap == table
            hits = correct.sum(-1)
            chosen = np.take_along_axis(snap, key[..., None], 2)[..., 0]
            obs = chosen == y
            win = y == scene.goals[cut, j, None]
            changed = data["proposed"][cut, :, j] != data["executed"][cut, :, j]
            assert (changed == (scene.edits[cut, j, None] != 0)).all()
            first = key[:64, :, None] == np.arange(9)
            pending = (first.cumsum(0) - first) == 0
            assert pending[0].all()
            for a, name in enumerate(names):
                params = dict(
                    seed=s,
                    world=world,
                    kind=protocol,
                    block=block + 1,
                    arm=name,
                    width=width,
                    noise=scene.rates[j, block],
                    replaced=scene.replace[cut, j].sum(),
                    changed=changed[:, a].sum(),
                    table="".join("NZP"[x] for x in table),
                    first=hits[0, a],
                    early=hits[:64, a].sum(),
                    tail=hits[64:, a].sum(),
                    remaining=pending[:, a].sum(),
                    retained=(pending[:, a] & correct[:64, a]).sum(),
                    observed=obs[:, a].sum(),
                    observed64=obs[:64, a].sum(),
                    goal=win[:, a].sum() if protocol == "live" else "",
                    goal64=win[:64, a].sum() if protocol == "live" else "",
                    recalled=data["bank"][cut, a, j].sum(),
                    recalled64=data["bank"][cut, a, j][:64].sum(),
                    saved=data["saved"][cut, a, j].sum(),
                )
                yield params
            start += width
        assert start == STEPS


def process(kind, out, seeds=SEEDS, build=episodes, runner=simulation, names=ARMS):
    scene = build(seeds, kind)
    data = runner(scene)
    observer = {k: v[:, 3].copy() for k, v in data.items()}
    write(out / (kind + "-live.csv"), rows(seeds, kind, scene, data, "live", names))
    del data
    print(kind, "active loop complete", flush=True)
    data = runner(scene, observed=observer)
    write(out / (kind + "-matched.csv"), rows(seeds, kind, scene, data, "matched", names))
    print(kind, "fixed experience complete", flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    p = ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--world", choices=WORLDS)
    args = p.parse_args()
    for item in WORLDS if args.world is None else (args.world,):
        process(item, args.out)
