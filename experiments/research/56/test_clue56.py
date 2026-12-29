"""A cue cannot change a decision already made. A silent interval cannot move the mixture."""

from clue56 import CELLS, NAMES, Pair, Timing, next_turn, np, read_distance, start, trial


def verify():
    for i in (0, 365, CELLS - 1):
        for d in (1, 2, 3, 55, 364):
            for sign in (-1, 1):
                assert read_distance(i, (i + d * sign) % CELLS) == {1: True, 2: False}.get(d)
    seed = 110
    state = start(seed)
    v = Timing(seed)
    v.occur[:] = 1000
    baselines = {}
    for a in NAMES:
        for c in ("same", "decoy"):
            history = []
            rows = list(trial(seed, state, v, c, 2, a, (0, 65), history))
            assert len(rows) == 1 and rows[0]["clues"] == 0
            assert all(t[4] == 0.5 for t in history)
            if c == "same":
                baselines[a] = [r[:-1] for r in history]
            else:
                assert baselines[a] == [r[:-1] for r in history]
    assert baselines["merged"] == baselines["motion"] == baselines["mix"]
    # A genuine change in the observation at this step must not affect its action.
    u, w, base, _ = state
    i = base["both"].i
    m = Pair(base["both"], "mix")
    v.occur[:] = 0
    v.error[:] = False
    count = 0
    for t in range(512, 572):
        p = m.propose(u.ranks[t])
        r = u.reply(t, p)
        m.commit(p, r)
        x, j, met, _ = next_turn(t, u, v, w, i, r, "decoy", 2)
        assert read_distance(i, j) == met
        old = m.share
        row = m.motion.p
        ll = np.where(np.arange(3) == x[i, :, None], 0.8, 0.2).ravel()
        if not met:
            ll = 1 - ll
        likelihood = 0
        for k, o in enumerate(ll):
            likelihood += o * (row[k] + row[k + 36] + row[-1] / 36)
        q = old * likelihood
        want = 0.005 + 0.99 * q / (q + (1 - old) * (ll @ m.rare))
        m.observe(x, j)
        i = j
        assert abs(m.share - want) < 1.0e-12 and abs(m.weights().sum() - 1) < 1.0e-12
        count += 1
    assert count == m.count
    print("No-cue observations, sparse code, order and mixture arithmetic passed")


if __name__ == "__main__":
    verify()
