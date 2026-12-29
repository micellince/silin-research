"""Replay each real path. Alternative recommendations cannot affect its history."""

from copy import deepcopy

from binding57 import np
from run57 import WARM, World, launch, warmup
from split57 import ARMS, CUTS, SCENES, SEEDS, Split, Switch


def proposal(agent, slot, ranks):
    p = agent.mapping @ agent.q[:, slot] if slot >= 0 else np.zeros(3)
    return int((p.round(12) - ranks * 1e-14).argmax())


def replay(seed, u, w, a, scene, arm):
    previous = []
    for first in range(0, CUTS[-1], 32):
        row = {
            "seed": seed,
            "case": scene,
            "arm": arm,
            "begin": first + 1,
            "end": first + 32,
            "goal": 0,
            "other": 0,
            "match": 0,
            "foil": 0,
            "blank": 0,
            "edits": 0,
            "guess": 0,
            "paired1": 0,
            "changed1": 0,
            "selected1": 0,
            "paired64": 0,
            "changed64": 0,
        }
        for k in range(first, first + 32):
            t = k + WARM
            ticket = t + 1
            bit, slot = a.binding.choice()
            p, location = a.suggest(ticket, u.rank[t])
            assert location == bit and p == proposal(a, slot, u.rank[t])
            assert a.focus == u.focus[t]
            if k:
                row["paired1"] += 1
                row["selected1"] += int(slot != previous[-1])
                row["changed1"] += int(p != proposal(a, previous[-1], u.rank[t]))
            if k >= 64:
                row["paired64"] += 1
                row["changed64"] += int(p != proposal(a, previous[-64], u.rank[t]))
            previous.append(slot)
            sent = u.emit(t, p)
            a.execute(ticket, sent)
            row["guess"] += int(a.mapping[p].argmax() == sent)
            row["edits"] += int(sent != p)
            row["match"] += int(bit == u.target_bit(t))
            row["foil"] += int(bit == u.b)
            row["blank"] += int(bit < 0)
            frame, outcome = u.outcome(w, t, p, sent)
            a.receive(ticket, frame, u.focus[t + 1], u.bits(t, "note", *outcome))
            row["goal"] += int(outcome[0])
            row["other"] += int(outcome[1])
        assert a.done == a.network.steps == a.binding.steps == w.actions == WARM + first + 32
        yield row


def run(seed):
    w = World(seed)
    shared, links = warmup(seed, Switch(seed, "stable"), w, ("note",), ARMS, Split)
    for scene in SCENES:
        u = Switch(seed, scene)
        for (_, method), link in links.items():
            a = deepcopy(shared)
            a.binding = deepcopy(link)
            yield from replay(seed, u, deepcopy(w), a, scene, method)


if __name__ == "__main__":
    launch(run, SEEDS, "probe")
