"""Move the *learner* between replies. No future environment, simulator or RNG stream is saved."""

import os
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

from cycle55 import ARMS, Loop, np, require

PHASES = ("ready", "proposed", "sent")
LAYOUT = 1


def arrays(a):
    n = a.net
    m = n.model
    data = dict(
        world=a.world,
        mask=n.mask,
        links=n.links,
        quality=n.quality,
        teacher=m.teacher,
        readout=m.readout,
        table=a.actuator.table,
        executor_probability=a.actuator.mass,
    )
    for k, t in [("encoder", m.w), ("predictor", m.d)]:
        for v in ("w", "m", "v"):
            data[k + "_" + v] = getattr(t, v)
    for k, v in vars(a.belief).items():
        data["feedback_" + k] = v
    return data


def dump(a):
    n = a.finished
    if not (
        a.net.steps == a.net.model.w.step == a.net.model.d.step == n
        and a.actuator.steps == n + int(a.stage == "sent")
        and (a.net.pending is None) == (a.stage == "ready")
    ):
        raise ValueError("inconsistent step counters")
    header = np.array(
        [LAYOUT, a.seed, ARMS.index(a.arm), n, PHASES.index(a.stage), a.focus, a.plan, a.sent],
        dtype=np.int64,
    )
    data = arrays(a)
    if a.stage != "ready":
        data.update(before=a.prior, conditional=a.conditional)
    f = BytesIO()
    np.savez(f, header=header, **data)
    return f.getvalue()


def load(blob):
    with np.load(BytesIO(blob), allow_pickle=False) as d:
        h = d["header"]
        if h.dtype != np.int64 or h.shape != (8,):
            raise ValueError("bad header")
        version, seed, arm, n, stage, f, p, r = map(int, h)
        if version != LAYOUT or n < 0 or seed < 0:
            raise ValueError("bad layout")
        a = Loop(seed, d["world"], ARMS[require(arm, len(ARMS))])
        phase = PHASES[require(stage, len(PHASES))]
        data = arrays(a)
        if phase != "ready":
            a.prior = np.empty((3, 3))
            a.conditional = np.empty((3, 3))
            data.update(before=a.prior, conditional=a.conditional)
        if set(d.files) != set(data) | {"header"}:
            raise ValueError("fields mismatch")
        for k, z in data.items():
            value = d[k]
            if value.shape != z.shape or value.dtype != z.dtype or not np.isfinite(value).all():
                raise ValueError(k)
            z[:] = value
        a.finished = a.net.steps = a.net.model.w.step = a.net.model.d.step = n
        if not 0 <= a.belief.steps[0] <= n:
            raise ValueError("invalid feedback count")
        a.actuator.steps = n + int(phase == "sent")
        a.stage = phase
        if phase == "ready":
            if (f, p, r) != (-1, -1, -1):
                raise ValueError("unexpected open decision")
        else:
            a.focus = require(f, 729)
            a.plan = require(p)
            prior, conditional = a.prior, a.conditional
            a._forecast()
            if not np.allclose(conditional, a.conditional, atol=1e-12, rtol=1e-12):
                raise ValueError("inconsistent open forecast")
            a.prior = prior
            a.conditional = conditional
            if phase == "sent":
                a.sent = require(r)
                # Restore a pending network update, never call execute() twice.
                a.net.commit(a.plan, a.plan if a.arm == "plan" else a.sent)
            elif r != -1:
                raise ValueError("premature action")
        return a


def save(a, path):
    """Write a private local checkpoint. Caller provides the destination and owns ordering."""
    data = dump(a)
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
