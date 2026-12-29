"""Evaluate only after the sequence has ended. No score is returned to the predictor."""

import csv
import io
from pathlib import Path

from core46 import ARMS, EPOCHS, SEEDS, TURNS, WAIT, M, laws, np, run, schedule, stimuli

DIGITS = "NZP"


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = iter(rows)
    first = next(rows)
    file = io.StringIO(newline="")
    writer = csv.DictWriter(file, list(first), lineterminator="\n")
    writer.writeheader()
    writer.writerow(first)
    writer.writerows(rows)
    data = file.getvalue().encode("utf8")
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"{path} already exists and differs. Use --out to a new folder.")
    else:
        path.write_bytes(data)


def symbols(row):
    return "".join(DIGITS[n] for n in row)


def elapsed(v, window=32):
    # Number of real feedback arrivals BEFORE the start of the first perfect run.
    wins = np.lib.stride_tricks.sliding_window_view(v == 9, window, axis=0).all(-1)
    return np.where(wins.any(0), wins.argmax(0), -1)


def scores(data, stream, world, epochs=schedule):
    n = len(data["u"])
    aim = world[np.array([epochs(i) for i in range(n)])]
    digits = data["guess"]
    keys = 3 * data["u"] + data["execute"]
    # Check the recorded, actually executed path against the environment.
    select = np.arange(aim.shape[1])[None, None, :]
    assert (aim[np.arange(n)[:, None, None], select, keys] == data["following"]).all()
    chosen = np.take_along_axis(digits, keys[..., None], axis=-1)[..., 0]
    hit = digits == aim[:, None, :, :]
    balanced = hit.sum(-1, dtype=np.uint8)
    return dict(
        grid=balanced,
        observed=(chosen == data["following"]),
        achieved=(data["following"] == stream.goals[:n, None, :]),
        redirected=(data["plan"] != data["execute"]),
        good_plan=(
            aim[np.arange(n)[:, None, None], select, 3 * data["u"] + data["plan"]]
            == stream.goals[:n, None, :]
        ),
        updates=np.broadcast_to(data["used"][:, :, None], balanced.shape),
        changed=data["changed"],
    )


def count_rows(data, stream, world, mode, cohort=SEEDS):
    live = mode == "live"
    metric = scores(data, stream, world)
    for phase, begin, end in EPOCHS:
        total = {k: v[begin:end].sum(0) for k, v in metric.items()}
        early = {k: v[begin : begin + 64].sum(0) for k, v in metric.items()}
        late = {k: v[end - 256 : end].sum(0) for k, v in metric.items()}
        recovery = elapsed(metric["grid"][begin:end])
        for index, name in enumerate(ARMS):
            for j, seed in enumerate(cohort):
                i = (index, j)
                row = dict(
                    mode=mode,
                    seed=seed,
                    arm=name,
                    phase=phase,
                    turns=end - begin,
                    initial=int(metric["grid"][begin][i]),
                    wait=int(recovery[i]) if recovery[i] >= 0 else "",
                )
                for k in metric:
                    if k in ("achieved", "redirected", "good_plan") and not live:
                        continue
                    if k in ("grid", "observed", "achieved"):
                        row[k + "_64"] = int(early[k][i])
                        row[k + "_256"] = int(late[k][i])
                    row[k] = int(total[k][i])
                yield row


def trace(data, stream, world, seed_i=0, arm=0, seeds=SEEDS):
    for step in range(len(data["u"])):
        record = {
            n: int(data[n][step, arm, seed_i])
            for n in ("u", "plan", "execute", "following", "changed")
        }
        key = 3 * record["u"] + record["execute"]
        guess = data["guess"][step, arm, seed_i]
        law = world[schedule(step), seed_i]
        yield dict(
            seed=seeds[seed_i],
            arm=ARMS[arm],
            step=step + 1,
            u=DIGITS[record["u"]],
            goal=DIGITS[stream.goals[step, seed_i]],
            before=symbols(guess),
            plan=DIGITS[record["plan"]],
            execute=DIGITS[record["execute"]],
            prediction=DIGITS[guess[key]],
            following=DIGITS[record["following"]],
            learned=int(data["used"][step, arm]),
            changed=record["changed"],
            hits=int((guess == law).sum()),
        )


def curve(data, stream, world):
    counts = scores(data, stream, world)
    for phase, s, e in EPOCHS:
        for i in range(s, s + 128):
            for k, arm in enumerate(ARMS):
                yield dict(
                    phase=phase,
                    step=i + 1,
                    arm=arm,
                    grid=int(counts["grid"][i, k].sum()),
                    observed=int(counts["observed"][i, k].sum()),
                    achieved=int(counts["achieved"][i, k].sum()),
                )


def verify_stream(live, matched):
    assert live["guess"].shape == (TURNS, M, len(SEEDS), 9)
    for key in live:
        assert np.array_equal(live[key][:, 0], matched[key][:, 0])
    for log in (live, matched):
        assert (log["u"][1:] == log["following"][:-1]).all()
        assert log["used"].sum(0).tolist() == [
            TURNS,
            TURNS,
            0,
            TURNS,
            TURNS - 1,
            TURNS,
            TURNS - WAIT,
            TURNS,
        ]
        i = ARMS.index("frozen")
        assert (log["guess"][:, i] == log["guess"][0, i]).all()
        assert not log["changed"][:, i].any()
        assert (log["guess"][0] == log["guess"][0, 0]).all()
    for k in ("u", "plan", "execute", "following"):
        assert (matched[k] == matched[k][:, :1]).all()


def main_data():
    stream = stimuli(SEEDS)
    world = laws(SEEDS)
    live, _, _ = run(SEEDS, stream, world)
    matched, _, _ = run(SEEDS, stream, None, recorded=live)
    return stream, world, live, matched


def save_main(out, stream, world, live, matched):
    verify_stream(live, matched)
    for mode, log in [("live", live), ("matched", matched)]:
        write_csv(out / (mode + ".csv"), count_rows(log, stream, world, mode))
    write_csv(out / "trajectory.csv", trace(live, stream, world))
    write_csv(out / "curve.csv", curve(live, stream, world))
    write_csv(
        out / "rules.csv",
        [
            dict(seed=s, a=symbols(world[0, i]), b=symbols(world[1, i]), c=symbols(world[2, i]))
            for i, s in enumerate(SEEDS)
        ],
    )
