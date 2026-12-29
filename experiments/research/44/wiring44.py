"""Incoming links for the one sparse term of Silin 35. No model imports."""
import numpy as np

N, FAN = 1024, 12
LAYOUTS = ('original', 'reshape', 'reciprocal', 'ring', 'plane', 'volume',
           'five', 'seven_same', 'ten_same', 'ten_new', 'off')
SEEDS = (19, 71, 233, 509, 997, *range(1000, 1011), *range(2000, 2016))


def axial(shape):
    """Each row names the previous-state sites read at this point."""
    assert np.prod(shape) == N and FAN % (2 * len(shape)) == 0
    cells = np.arange(N).reshape(shape)
    cols = []
    for axis in range(len(shape)):
        for distance in range(1, FAN // (2 * len(shape)) + 1):
            for direction in (1, -1):
                cols.append(np.roll(cells, direction * distance, axis).ravel())
    return np.stack(cols, axis=1)


def gray_grid(axes4, shortcuts):
    """Build neighborhoods in product coordinates, label vertices in bits.

    Each four-cycle is cut along two bit axes in Gray order. Binary axes
    have only ONE neighbor each: a +1 step is also the -1 step there.
    """
    shape = (4,) * axes4 + (2,) * (10 - 2 * axes4)
    ids = np.arange(N)
    label = np.zeros(N, dtype=np.int64)
    for coord, radix in zip(np.unravel_index(ids, shape), shape):
        label = label * radix + (coord ^ (coord >> 1))
    assert np.array_equal(np.sort(label), ids)
    grid = label.reshape(shape)
    columns = []
    for i, radix in enumerate(shape):
        for step in ((-1, 1) if radix == 4 else (1,)):
            columns.append(np.roll(grid, step, axis=i).ravel())
    columns.extend(label ^ mask for mask in shortcuts)
    graph = np.empty((N, FAN), dtype=np.int64)
    graph[label] = np.stack(columns, axis=1)
    return graph


def reciprocal(seed):
    """Union of disjoint random perfect matchings, not a uniform graph draw."""
    rng = np.random.default_rng(seed + 44400)
    graph = np.empty((N, FAN), dtype=np.int64)
    for port in range(FAN):
        for _ in range(20000):
            a, b = rng.permutation(N).reshape(2, -1)
            if not (graph[a, :port] == b[:, None]).any():
                graph[a, port], graph[b, port] = b, a
                break
        else:
            raise RuntimeError('Matching budget exhausted')
    return graph


def check(g, symmetric=True):
    assert g.shape == (N, FAN) and g.min() >= 0 and g.max() < N
    assert np.all(np.diff(np.sort(g, axis=1), axis=1) > 0)
    rows = np.arange(N)[:, None]
    assert not np.any(g == rows)
    if symmetric:
        assert np.all(np.bincount(g.ravel(), minlength=N) == FAN)
        assert np.array_equal(np.sort((rows*N+g).ravel()), np.sort((g*N+rows).ravel()))


def graph(name, seed, base):
    if name == 'off':
        return None
    if name in ('original', 'reshape'):
        g = base.copy()
        if name == 'reshape':
            # Re-index the *target* tensor, no change in who reads whom.
            g = g.reshape((2,)*10 + (FAN,)).copy().reshape(N, FAN)
        check(g, symmetric=False)
        return g
    if name == 'reciprocal':
        g = reciprocal(seed)
    elif name in ('ring', 'plane', 'volume'):
        g = axial({'ring': (1024,), 'plane': (32, 32), 'volume': (16, 8, 8)}[name])
    else:
        axes4 = {'five': 5, 'seven_same': 3, 'ten_same': 0, 'ten_new': 0}[name]
        cut = 5 if name == 'ten_new' else 4
        mask = (1 << cut) - 1
        g = gray_grid(axes4, (mask, 1023 ^ mask))
    # Consistent slots keep sign-to-source association fixed on shared edges.
    # Slots 10-11 hold the two shortcuts in every Gray graph.
    if name in ('five', 'seven_same', 'ten_same', 'ten_new'):
        g[:, :10] = np.sort(g[:, :10], axis=1)
    rng = np.random.default_rng(seed + 44109)
    labels = rng.permutation(N)
    ports = rng.random((N, FAN)).argsort(axis=1)
    out = np.empty_like(g)
    out[labels] = labels[np.take_along_axis(g, ports, axis=1)]
    check(out)
    return out


def reach(g, hops=3):
    """Inclusive upstream reach in the unsigned graph. Not actual activation."""
    if g is None:
        return N
    masks = [1 << i for i in range(N)]
    rows = g.tolist()
    for _ in range(hops):
        larger = masks.copy()
        for i, sources in enumerate(rows):
            for j in sources:
                larger[i] |= masks[j]
        masks = larger
    return sum(x.bit_count() for x in masks)
