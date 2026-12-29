"""Single-stream CPU cost; the encoder, output candidate search and I/O are excluded."""
import argparse
import json
from pathlib import Path
import platform
from time import perf_counter_ns

from online35 import make_features, Delta, RLS, snapshot
from corpus35 import Bank, SEEDS, np, t, histories


def measure(cls, train, probes):
    net = cls()
    start = perf_counter_ns()
    for k, y in train:
        net.observe(k, y)
    update = (perf_counter_ns()-start) / 1000 / len(train)
    start = perf_counter_ns()
    for q in probes:
        snapshot(net.predict(q))
    read = (perf_counter_ns()-start) / 1000 / len(probes)
    ans = dict(update_us=update, predict_us=read)
    if isinstance(net, RLS):
        start = perf_counter_ns()
        for q in probes:
            snapshot(net.predict(q))
            net.support(q)
        ans['predict_with_support_us'] = (perf_counter_ns()-start) / 1000 / len(probes)
    ans['state_tensor_bytes'] = sum(v.numel() * v.element_size() for v in vars(net).values()
                                    if isinstance(v, t.Tensor))
    return ans


@t.no_grad()
def main():
    seed = SEEDS[0]
    q, replies, c = make_features(Bank(), seed, 'x')
    h = histories(seed)[0][0]
    train = list(zip(q[h[:, 0]], c.content(replies[h[:, 1]]).double()))
    probes = list(q)
    repeats = 15
    result = dict(seed=seed, key='x', architecture=platform.machine(), cpu_threads=t.get_num_threads(),
                  python=platform.python_version(), numpy=np.__version__, torch=t.__version__,
                  repetitions=repeats, percentiles=[25, 50, 75])
    observed = {Delta: [], RLS: []}
    for n in range(repeats+2):
        for cls in ((Delta, RLS) if n%2 == 0 else (RLS, Delta)):
            row = measure(cls, train, probes)
            if n >= 2:
                observed[cls].append(row)
    for cls, rows in observed.items():
        result[cls.__name__] = {k: np.percentile([r[k] for r in rows], [25, 50, 75]).tolist()
                                if k.endswith('_us') else rows[0][k] for k in rows[0]}
    return result


if __name__ == '__main__':
    t.set_num_interop_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument('--save', type=Path, help='optional new JSON file for this timing sample')
    dest = parser.parse_args().save
    text = json.dumps(main(), ensure_ascii=False, indent=2)
    print(text)
    if dest is not None:
        with dest.open('x', encoding='utf-8') as f:
            f.write(text+'\n')
