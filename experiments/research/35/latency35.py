"""Local cost of a single subject. Retiming is separate from accuracy audits."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import platform
import tempfile
from time import perf_counter_ns

from corpus35 import np, t, texts, save
from continuing35 import Continuing
from demo35 import InputProjection, encoder
from joint35 import material


def timing(fn, n):
    for i in range(min(12,n//2)): fn(i)
    samples = []
    for i in range(n):
        s = perf_counter_ns()
        fn(i)
        samples.append((perf_counter_ns()-s)/1e6)
    return dict(n=n, p50_ms=float(np.median(samples)), p95_ms=float(np.percentile(samples,95)))


def run(with_encoder=False):
    code, stream, _, _, extra, _ = material(19,0)
    person = Continuing(19)
    log = [(code[x],code[y]) for x,y in stream['interleaved'][0]]
    for item in log: person.commit(*item)
    assert person.sleep(log)
    q = code[120:180]
    memory = person.person.reply_codes(code[np.r_[np.arange(220,280), extra]])
    def work(x):
        return person.person.match(person.forecast(x).contribution, memory)
    stats = {**person.person._state(), **person.readouts}
    data = dict(system=platform.system(), cpu=platform.machine(),
        python=platform.python_version(), torch=t.__version__, numpy=np.__version__,
        threads=t.get_num_threads(), turn=person.turn, candidates=len(memory),
        learned_tensors_bytes={k:v.numel()*v.element_size() for k,v in stats.items()})
    data['learned_bytes'] = sum(data['learned_tensors_bytes'].values())
    data['predict'] = timing(lambda i:person.forecast(q[i%60]),500)
    data['predict_match'] = timing(lambda i:work(q[i%60]),500)
    clone = deepcopy(person)
    data['commit'] = timing(lambda i:clone.commit(*log[i%len(log)]),300)
    data['sleep_92'] = timing(lambda _:person.sleep(log),40)
    if with_encoder:
        enc = encoder()
        project = InputProjection(19)
        utterances = texts()[120:180]
        data['text_to_match'] = timing(lambda i:work(project(enc(utterances[i%60]))),240)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d)/'test.npz'
        person.save(path)
        data['saved_bytes'] = path.stat().st_size
        data['reload'] = timing(lambda _:Continuing.load(path),15)
    return data


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--with-encoder',action='store_true')
    cli.add_argument('--out',type=Path,help='Optional unused destination')
    args = cli.parse_args()
    report = run(args.with_encoder)
    if args.out: save(args.out,report)
    print(json.dumps(report,indent=2))
