"""Post-hoc nulls. Same projected inputs, no training or long history in either arm."""
from box33 import Box, OUT, SIZES, SEEDS, inputs, probes, data, np, t, write, json
from run33 import lock
from audit33 import measure


@t.no_grad()
def run():
    assert lock() == json.loads((OUT/'inputs.json').read_text())
    raw = data()
    rows = {}
    for n in SIZES:
        net = Box(n).eval()
        _, ref, live, ack, filler = inputs(n, raw)
        for x in (ref, live, ack):
            assert t.equal(x[::2], x[1::2])
        def collect():
            return [probes(net, net.blank(), x, ack, filler)[0] for x in (ref, live)]
        r, q = collect()
        assert all(np.array_equal(x[::2], x[1::2]) for x in (r,q))
        identical = measure(r, q)
        assert identical['ties'] == identical['n']
        # Change ONLY the second member's random initial weights. Both now
        # see the same code and the same two statements, starting from zero.
        # Pairs share seeds across the cycle, so are not independent draws.
        for p in net.parameters():
            p[1::2].copy_(p[::2].roll(-1, dims=0))
        r2, q2 = collect()
        assert np.array_equal(r[::2], r2[::2]) and np.array_equal(q[::2], q2[::2])
        diff = measure(r2, q2)
        rows[str(n)] = dict(same_seed_blank=identical, other_seed_blank=diff)
        print(n, 'same/other seed', identical['identity'], diff['identity'],
              'other seed fraction changed', diff['cell_difference'], flush=True)
    dest = OUT/'controls.json'
    if dest.exists():
        assert json.loads(dest.read_text()) == rows
    else:
        write(dest, rows)


if __name__ == '__main__':
    run()
