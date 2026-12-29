"""Two rolling 9^3 snapshots. One global action and one returned grid per turn."""

import sys
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path

from cubes49 import AA, ARMS, CELLS, NEAR, SEEDS, Models, N, np, rng

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from feedback_save import write
finally:
    sys.path.pop(0)

STEPS = 6000
SIZE = 2000
WORLDS = ("field", "code", "both", "independent")
SLICES = ((0, 1), (1, 16), (16, 64), (64, 128), (128, 1744), (1744, 2000))
FIELD = np.array([3**i for i in range(27)], np.int64)
OFF = np.arange(AA - 1)[:, None, None] * 18 + np.arange(2)[None, :, None] * 9
BATCH = np.arange(AA)[:, None]
PEOPLE = np.arange(2)


def filter13(g):
    w = np.zeros(N)
    w[g.permutation(27)[:13]] = g.choice([-1, 1], size=13)
    return w


def rules(seed, world):
    g = rng(seed, 1)
    a = filter13(g)
    b = filter13(g)
    while abs(a @ b) > 2:
        b = filter13(g)
    first = g.permutation(3)[(g.permutation(3)[:, None] + g.permutation(3)[None, :]) % 3]
    last = first.copy()
    i, j = g.permutation(3)[:2]
    last[[i, j]] = last[[j, i]]
    return np.stack((a, b if world in ("field", "both") else a)), np.stack(
        (first, last if world in ("code", "both") else first)
    )


@dataclass
class Stimuli:
    initial: np.ndarray
    sample: np.ndarray
    goals: np.ndarray
    preference: np.ndarray
    offsets: np.ndarray
    random: np.ndarray
    masked: np.ndarray


def stimuli(seed, steps=STEPS):
    g = rng(seed, 2)
    return Stimuli(
        rng(seed, 3).integers(3, size=CELLS, dtype=np.int8),
        np.stack([g.choice(CELLS, 27, replace=False) for _ in range(steps)]),
        rng(seed, 4).integers(3, size=steps),
        rng(seed, 5).random((steps, 3)).argsort(-1),
        rng(seed, 6).choice([0, 1, 2], p=[0.75, 0.125, 0.125], size=steps),
        rng(seed, 7).integers(3, size=(steps, CELLS), dtype=np.int8),
        rng(seed, 8).integers(100, size=(steps, CELLS), dtype=np.int8) < 15,
    )


def neighbors(grid):
    x = np.empty((*grid.shape, N))
    x[..., :27] = grid[..., NEAR] - 1
    x[..., -1] = 1.0
    return x


def response(x, actions, rule, w):
    value = x @ w
    latent = (value > 1).astype(np.int8) - (value < -1).astype(np.int8) + 1
    clean = rule[actions[..., None], latent]
    return latent, clean


def choose(offer, goal, order):
    return (order + 3 * (offer != goal)).argmin(-1)


def simulate(seed, world, steps=STEPS, on_step=None, swap_at=SIZE, model_class=Models):
    scene = stimuli(seed, steps)
    model = model_class((seed, seed))
    states = np.broadcast_to(scene.initial, (AA, 2, CELLS)).copy()
    filters, codebook = rules(seed, world)
    # Log small sufficient statistics only. Exact reuse is evaluated separately for marginal.
    log = {
        key: np.empty((steps, AA, 2), dtype=np.int16)
        for key in ("actual", "clean", "goal", "plan", "action", "point")
    }
    log["pairs"] = np.empty((steps, AA - 1, 2, 3, 3), np.int16)
    log["keys"] = np.empty((steps, CELLS), np.int64)
    log["correct"] = np.empty((steps, CELLS), np.uint8)
    for t in range(steps):
        b = int(swap_at <= t < 2 * SIZE)
        x = neighbors(states)
        focus = scene.sample[t, 0]
        offered = model.forecast(x, np.full(2, focus))
        intent = choose(offered, scene.goals[t], scene.preference[t])
        intent[:, 1] = intent[0, 0]
        sent = (intent + scene.offsets[t]) % 3
        guess, code = model.commit(sent)
        latent, clean = response(x, sent, codebook[b], filters[b])
        y = np.where(scene.masked[t] if world != "independent" else True, scene.random[t], clean)
        correct = guess == y
        log["actual"][t] = correct.sum(-1)
        log["clean"][t] = (guess == clean).sum(-1)
        log["goal"][t] = y[:, :, focus] == scene.goals[t]
        log["point"][t] = correct[:, :, focus]
        log["plan"][t], log["action"][t] = intent, sent
        pair = OFF + 3 * latent[:-1] + code
        log["pairs"][t] = np.bincount(pair.ravel(), minlength=(AA - 1) * 2 * 9).reshape(
            AA - 1, 2, 3, 3
        )
        log["keys"][t] = (states[0, 0, NEAR] @ FIELD) * 3 + sent[0, 0]
        log["correct"][t] = correct[0, 0]
        if on_step is not None:
            on_step(t, model, x, offered, intent, sent, guess, code, y, scene)
        # Only one real outcome. No truth, latent class, errors or signal-to-noise ratio passed in.
        model.learn(intent, y, np.broadcast_to(scene.sample[t], (2, 27)))
        states = y
        if t % 500 == 0:
            assert (states[:, 1] == states[0, 0]).all()
            assert (offered[BATCH, PEOPLE, sent] == guess[:, :, focus]).all()
            model.verify()
    model.verify()
    for key in ("actual", "clean", "point", "pairs", "goal", "plan", "action"):
        assert np.array_equal(log[key][:, 0, 0], log[key][:, 0, 1])
    return log


def once(keys):
    # True iff the entire (neighborhood,action) pair occurs only once in the trajectory.
    # More conservative than scoring just its first occurrence.
    k = keys.ravel()
    idx = np.argsort(k, kind="stable")
    ordered = k[idx]
    equal = ordered[1:] == ordered[:-1]
    unique = np.ones(len(k), bool)
    unique[idx[1:][equal]] = False
    unique[idx[:-1][equal]] = False
    return unique.reshape(keys.shape)


def segments(seed, world, log):
    unique = once(log["keys"])
    for phase in range(3):
        for begin, end in SLICES:
            sl = slice(phase * SIZE + begin, phase * SIZE + end)
            totals = {
                key: log[key][sl].sum(0) for key in ("actual", "clean", "goal", "point", "pairs")
            }
            mask = unique[sl]
            exams = mask.sum()
            right = (mask & log["correct"][sl]).sum()
            for a, name in enumerate(ARMS):
                for j, kind in enumerate(("live", "matched")):
                    vec = totals["pairs"][a, j] if a < AA - 1 and world != "independent" else None
                    yield dict(
                        seed=seed,
                        world=world,
                        arm=name,
                        mode=kind,
                        phase=phase + 1,
                        begin=begin + 1,
                        end=end,
                        count=end - begin,
                        actual=totals["actual"][a, j],
                        clean=totals["clean"][a, j] if world != "independent" else "",
                        point=totals["point"][a, j],
                        goal=totals["goal"][a, j] if not j else "",
                        edited=(log["plan"][sl, a, j] != log["action"][sl, a, j]).sum(),
                        codes=" ".join(map(str, vec.ravel())) if vec is not None else "",
                        unique=exams if a == 0 and not j else "",
                        unique_hit=right if a == 0 and not j else "",
                    )


def execute(seed, world, out):
    log = simulate(seed, world)
    write(out / world / (str(seed) + ".csv"), segments(seed, world, log))
    print(world, seed, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    ap = ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--world", choices=WORLDS)
    args = ap.parse_args()
    assert 0 <= args.shard < args.parts
    for name in WORLDS if args.world is None else (args.world,):
        for s in SEEDS[args.shard :: args.parts]:
            execute(s, name, args.out)
