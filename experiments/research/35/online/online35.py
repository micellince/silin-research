"""Online comparison using only the original frozen Silin 35 fixture."""
from pathlib import Path
import sys
import argparse
import math

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'alternate')]
from corpus35 import Bank, SEEDS, histories, np, pack, t, tri
from count35 import features, decode

ETA = .85
RIDGE = 3/17
WIDTH = 256
DIM = 1024
CAPACITY = 60
KEYS = ('x', 'pair', 'mix')
METHODS = ('delta', 'rls')
SUPPORT_FLOOR = 1/8
DTYPE = t.float64


def unit(x):
    return x / t.linalg.vector_norm(x, dim=-1, keepdim=True).clamp_min(1e-15)


def make_features(bank, seed, kind):
    tag = 'wide1024' if kind == 'x' else 'widepair1024'
    _, probes, replies, circuit = features(bank, seed, tag)
    if kind == 'mix':
        _, x, _, _ = features(bank, seed, 'wide1024')
        q = t.cat((unit(x[:, :512].double()), unit(probes[:, 512:].double())), -1)
    else:
        q = probes.double()
    q = unit(q)
    assert q.shape == (220, DIM) and t.allclose((q*q).sum(-1), t.ones(220, dtype=DTYPE))
    return q, replies, circuit


def snapshot(prediction):
    return tri(unit(prediction) * math.sqrt(WIDTH), .42).to(t.int8)


class Delta:
    """The only learned tensor here is W. k is a unit key and y is one reply."""
    def __init__(self):
        self.w = t.zeros((DIM, WIDTH), dtype=DTYPE)

    def predict(self, q):
        return q @ self.w

    def observe(self, k, y):
        residual = y - self.predict(k)
        self.w.addr_(k, residual, alpha=ETA)


class RLS(Delta):
    """Exact factored inverse. RIDGE * P = I - V.T @ V, with no forgetting."""
    def __init__(self):
        super().__init__()
        self.v = t.empty((CAPACITY, DIM), dtype=DTYPE)
        self.n = 0

    def observe(self, k, y):
        if self.n == CAPACITY:
            raise OverflowError('Increase factor storage for longer streams')
        residual = y - self.predict(k)
        v = self.v[:self.n]
        h = k - v.T @ (v @ k)
        denom = RIDGE + k @ h
        self.w.addr_(h / denom, residual)
        self.v[self.n].copy_(h / denom.sqrt())
        self.n += 1

    def support(self, q):
        return (q @ self.v[:self.n].T).square().sum(-1)


def closed_form(x, y, q):
    """Evaluation only. Solve the batch dual and sequential residual systems."""
    gram = x @ x.T
    eye = t.eye(len(x), dtype=DTYPE)
    b = t.linalg.solve(gram + RIDGE * eye, t.cat((y, x @ q.T), dim=1))
    rls = x.T @ b[:, :WIDTH]
    support = ((q @ x.T) * b[:, WIDTH:].T).sum(-1)
    residuals = t.linalg.solve_triangular(eye + ETA * gram.tril(-1), y, upper=False)
    return ETA * x.T @ residuals, rls, support


def max_error(a, b):
    return float((a-b).abs().max())


@t.no_grad()
def run_seed(bank, seed, kind):
    q, reply_codes, circuit = make_features(bank, seed, kind)
    streams, _ = histories(seed)
    data = {method: [] for method in METHODS}
    supp = []
    audits = {method: [] for method in METHODS}
    # Prepare one answer per observed turn in each world, never pass a list to
    # the model. The shuffled external archive will be made AFTER all forecasts.
    observed = circuit.content(reply_codes[streams[:, :, 1]]).double()
    for stream, y in zip(streams, observed):
        delta, rls = Delta(), RLS()
        x = q[stream[:, 0]]
        for step, (k, answer) in enumerate(zip(x, y)):
            delta.observe(k, answer)
            rls.observe(k, answer)
            if step == 0:
                assert max_error(delta.w, rls.w) < 1e-12
        outputs = delta.predict(q), rls.predict(q)
        support = rls.support(q)
        supp.append(support)
        for method, pred in zip(METHODS, outputs):
            data[method].append(snapshot(pred))
        # Batch answers never enter either online model.
        dw, rw, ref_support = closed_form(x, y, q)
        for name, obj, w, pred in zip(METHODS, (delta, rls), (dw, rw), outputs):
            ref_pred = q @ w
            errors = [max_error(obj.w, w), max_error(pred, ref_pred),
                      max_error(support, ref_support) if name == 'rls' else 0.]
            assert max(errors) < 1e-10, errors
            assert t.equal(data[name][-1], snapshot(ref_pred))
            audits[name].append(errors)
    perm = np.random.default_rng(35219 + seed).permutation(60)
    shuffled = circuit.content(reply_codes[perm]).to(t.int8)
    # Confirm that the independent training and archive paths encode equally.
    original = shuffled[np.argsort(perm)]
    assert t.equal(observed, original[streams[:, :, 1]].double())
    out = {}
    for name in METHODS:
        a = t.stack(data[name])
        scores = decode(a, shuffled)[:, :, np.argsort(perm)]
        assert t.equal(scores, decode(a, original))
        out[name] = dict(A=pack(a.numpy()), scores=scores.numpy(),
                         audit=np.asarray(audits[name], dtype=np.float64))
        if name == 'rls':
            assert (a[0:1] == a[21:41]).all() and t.equal(a[1:21], a[41:61])
            s = t.stack(supp)
            assert max_error(s, s[:1]) < 1e-10
            assert (s > 0).all() and (s <= 1).all()
            out[name]['support'] = s.numpy()
    return out


def emit(dest, rows):
    arrays = {k: np.asfortranarray(np.stack([row[k] for row in rows],
                                          axis=1 if k == 'A' else 0))
              for k in rows[0]}
    arrays.update(width=np.array(WIDTH), seeds=np.array(SEEDS))
    assert arrays['A'].shape == (2, 5, 61, 220, 32)
    assert arrays['scores'].shape == (5, 61, 220, 60)
    assert arrays['scores'].dtype == np.float32
    assert all(np.isfinite(a).all() for a in arrays.values())
    if dest.exists():
        with np.load(dest, allow_pickle=False) as z:
            assert set(z.files) == set(arrays)
            for k in z.files:
                assert np.array_equal(z[k], arrays[k]), (dest.name, k)
        status = 'identical'
    else:
        tmp = dest.with_suffix('.part')
        with tmp.open('xb') as f:
            np.savez_compressed(f, **arrays)
        tmp.rename(dest)
        status = 'saved'
    print(dest.name, status, 'max errors', arrays['audit'].max(axis=(0,1)), flush=True)


def run(out):
    from time import monotonic
    bank = Bank()
    out.mkdir(parents=True, exist_ok=True)
    start = monotonic()
    for kind in KEYS:
        rows = []
        for seed in SEEDS:
            rows.append(run_seed(bank, seed, kind))
            print(kind, seed, round(monotonic()-start, 2), 's', flush=True)
        for method in METHODS:
            emit(out / f'{method}_{kind}.npz', [r[method] for r in rows])


if __name__ == '__main__':
    t.set_num_interop_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=HERE)
    run(parser.parse_args().out)
