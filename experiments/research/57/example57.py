"""One predetermined window, not a representative seed. Only the live plan is executed."""

import csv
import sys
from copy import deepcopy

from probe57 import proposal
from run57 import WARM, World, warmup
from split57 import Split, Switch


def example():
    seed = 6101
    u, w = Switch(seed, "stable"), World(seed)
    a, links = warmup(seed, u, w, ("note",), ("split",), Split)
    a.binding = deepcopy(links["note", "split"])
    last = None
    for k in range(1, 2081):
        t = k - 1 + WARM
        bit, slot = a.binding.choice()
        p, loc = a.suggest(t + 1, u.rank[t])
        assert loc == bit and p == proposal(a, slot, u.rank[t])
        held = proposal(a, last, u.rank[t]) if last is not None else None
        actual = u.emit(t, p)
        a.execute(t + 1, actual)
        new_x, outcome = u.outcome(w, t, p, actual)
        bits = u.bits(t, "note", *outcome)
        a.receive(t + 1, new_x, u.focus[t + 1], bits)
        if k >= 2048:
            assert slot >= 0 and bit >= 0
            yield {
                "step": k,
                "wanted": "B" if k == 2048 else "A",
                "bit": bit,
                "sensor": slot // 3,
                "value": slot % 3,
                "held_plan": held,
                "plan": p,
                "sent": actual,
                "new_bits": "".join(str(int(b)) for b in bits),
                "hit": int(outcome[0]),
                "other": int(outcome[1]),
                "learned_steps": a.done,
            }
        last = slot


if __name__ == "__main__":
    rows = list(example())
    writer = csv.DictWriter(sys.stdout, rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
