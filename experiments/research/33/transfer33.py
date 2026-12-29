"""Post-hoc transfer. Keep the input codebook. Change both twins' initial weights.

A given pair of histories is learned by another pair of identical twins.
Reference means come from the original pair and reference topics only.
All reference and test probes start at zero, removing history-buffer carryover.
"""
from box33 import Box, SEEDS, OUT, SIZES, inputs, probes, data, np, t, write, json, fit
from run33 import lock
from audit33 import measure


def run():
    assert lock() == json.loads((OUT/'inputs.json').read_text())
    raw = data()
    rows = {}
    for n in SIZES:
        history, ref, live, ack, filler = inputs(n, raw)
        with np.load(OUT/f'n{n}.npz') as original:
            anchor = original['zero_ref']
            old = original['zero_live']
            assert np.array_equal(original['projected'], live.numpy())
        # Held-out initialization seeds, not shifts of the input encoding.
        # Grid & Online look up box33.SEEDS at construction time only.
        import box33
        other = tuple(s + 40000 for s in SEEDS)
        try:
            box33.SEEDS = other
            net = Box(n)
        finally:
            box33.SEEDS = SEEDS
        assert all(t.equal(p[::2],p[1::2]) for p in net.parameters())
        pre = probes(net, net.blank(), live, ack, filler)[0]
        assert np.array_equal(pre[::2], pre[1::2])
        fit(net, history)
        net.requires_grad_(False).eval()
        q = probes(net, net.blank(), live, ack, filler)[0]
        row = dict(before=measure(anchor,pre), within=measure(anchor,old), transfer=measure(anchor,q))
        assert row['before']['identity'] == .5
        # Matched same-prompt distances after changing only the weight seed.
        same = (old != q).mean(axis=(1,2))
        switched = (old != q[np.arange(len(q)) ^ 1]).mean(axis=(1,2))
        row.update(same_history=float(same.mean()),other_history=float(switched.mean()),
                   distance_gap_by_pair=(switched-same).reshape(-1,2).mean(1).tolist())
        rows[str(n)] = row
        print(n, 'within/transfer', row['within']['identity'], row['transfer']['identity'],
              'same/different', same.mean(), switched.mean(),flush=True)
        path = OUT/f'transfer{n}.npz'
        if path.exists():
            with np.load(path) as z:
                assert np.array_equal(z['snapshots'], q)
        else:
            np.savez_compressed(path, snapshots=q)
    dest = OUT/'transfer.json'
    if dest.exists():
        assert json.loads(dest.read_text()) == rows
    else:
        write(dest, rows)


if __name__ == '__main__':
    run()
