"""Transfer the inner and outer halves without assuming the signs mean the same thing."""

from itertools import permutations, product

from cubes import NEAR, OFFSETS, SEEDS, F, build, direction, frames, source, t
from score45 import symbols

PERMS = tuple(permutations(range(3)))


def pair_codes(net):
    trials = t.tensor(list(product((-1.0, 0.0, 1.0), repeat=2)))
    # Given route: one selected neighbor, third input is zero in move.
    return net.inner(t.cat([trials, t.zeros(9, 1)], -1)).argmax(-1)


def align(donor, receiver):
    # No reference to predicted answers or task labels, only the two inner codes.
    def hits(perm):
        return int((t.tensor(perm)[donor] == receiver).sum())

    return max(PERMS, key=hits)


def read_protocol(outer):
    # output id for each transmitted sign and each switch
    row = []
    for cue in (1.0, -1.0):
        x = t.cat((t.eye(3), t.full((3, 1), cue)), dim=1)
        row.append(outer(x).argmax(-1))
    return t.stack(row, 1)


def score_volume(receiver, table, codes, q, step, actual):
    observed = receiver.read(F.one_hot(codes, 3).float(), q).argmax(-1) - 1
    direct = table[codes[:, step], (q < 0).long()] - 1
    assert t.equal(observed, direct)
    return int((observed == actual).sum())


@t.no_grad()
def swap_bank(models, seeds):
    nets = {}
    for seed in seeds:
        path = (
            models / f"{seed}-given-move.pt"
            if seed in SEEDS
            else models / f"{seed}-given-move-straight.pt"
        )
        state = t.load(path, map_location="cpu", weights_only=True)
        net = build(seed, "given").eval()
        net.load_state_dict(state["state"])
        nets[seed] = net
    codes = {s: pair_codes(n) for s, n in nets.items()}
    answers = {s: read_protocol(n.outer) for s, n in nets.items()}
    gold = t.tensor([0, 1, 2]).repeat_interleave(6)
    # A new full volume for each receiver. Spatial paths are held in receiver coordinates.
    for rid, receiver in nets.items():
        a, b, q = frames(600000 + rid, 1)
        src = source(direction(rid))
        step = NEAR[:, OFFSETS.index(direction(rid))]
        actual = a[:, src].long()
        address = ((a + 1) * 3 + b + 1).long()
        for did, donor in nets.items():
            perm = align(codes[did], codes[rid])
            mapped = t.tensor(perm)
            # Route the donor's local MLP using the receiver's known spatial coordinate.
            raw = donor.inner(t.stack((a[:, step], b[:, step], t.zeros_like(q)), 2)).argmax(-1)
            assert t.equal(raw, codes[did][address[:, step]])
            g = answers[rid][codes[did]].flatten()
            fixed = answers[rid][mapped[codes[did]]].flatten()
            yield dict(
                donor=did,
                receiver=rid,
                inside=symbols(codes[did] - 1),
                outside=symbols(answers[rid].flatten() - 1),
                perm=symbols(mapped - 1),
                before=int((g == gold).sum()),
                after=int((fixed == gold).sum()),
                frame_before=score_volume(receiver, answers[rid], raw, q, step, actual),
                frame_after=score_volume(receiver, answers[rid], mapped[raw], q, step, actual),
            )
