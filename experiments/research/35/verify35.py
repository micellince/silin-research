"""Offline audit entry point. Every command uses the same Python interpreter."""
import argparse
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def manifest():
    base = ROOT.parents[1]
    listing = base/'FILES.sha256'
    if not listing.exists():
        return
    names = set()
    for line in listing.read_text().splitlines():
        h, rel = line.split('  ',1)
        path = (base/rel).resolve()
        assert path.is_relative_to(base) and path not in names
        assert hashlib.sha256(path.read_bytes()).hexdigest() == h, rel
        names.add(path)
    assert (ROOT/'verify35.py') in names
    print('SHA-256',len(names),'files')


def check(cmd, sub='.', reference=None):
    before = time.monotonic()
    ret = subprocess.run([sys.executable, '-B', *cmd.split()], cwd=ROOT/sub, capture_output=True)
    if ret.returncode:
        raise RuntimeError(f'{sub}/{cmd} failed\n'+(ret.stdout+ret.stderr).decode(errors='replace')[-2500:])
    if reference:
        if ret.stdout != (ROOT/sub/reference).read_bytes():
            raise AssertionError(f'{sub}/{cmd} differs from {reference}')
    print(f'{time.monotonic()-before:5.1f}s   {sub}/{cmd}', flush=True)


def checks():
    for name in ('role-plan','readout-seal','two-plan','two-source','separate-plan',
                 'forecast-plan','confidence-plan','confidence-source','confidence-third',
                 'revisit-plan','cue-plan','cue-source'):
        for line in (ROOT/(name+'.sha256')).read_text().splitlines():
            expected, leaf = line.split('  ',1)
            assert hashlib.sha256((ROOT/leaf).read_bytes()).hexdigest()==expected, leaf
    for task in ('audit35.py','ports35.py --verify','transfer35.py audit','mixed35.py --verify',
                 'inclination35.py audit','deviation35.py audit','reference35.py --verify',
                 'joint35.py --verify','rank35.py --verify','sleeptest35.py --verify',
                 'stream35.py --verify','matched35.py --verify','state35.py --verify',
                 'binding35.py --verify','role35.py score','readout35.py','timecheck35.py --verify',
                 'two35.py --verify','separate35.py --verify','null35/verify.py --source --check',
                 'forecast35.py --verify','confidence35.py --verify',
                 'forecast_check/audit.py --check','forecast_check/replay.py',
                 'revisit35.py --verify','clock_gain/run.py --verify','cue35.py --verify',
                 'binding_baseline/audit35.py','binding_baseline/lexical35.py',
                 'behavior35.py','individual_test35.py','session_test35.py',
                 'quickpack35.py --prepare','quick35.py','stress35.py --verify',
                 'challenge/audit35.py results/no_update.npz','alternate/audit35.py',
                 'online/audit_online35.py','online/support_check.py','lag/audit_lag35.py',
                 'lag/audit_adaptive35.py','plastic/audit35.py'):
        check(task)
    check('challenge/audit35.py --generator --report results/metrics.json','.','challenge/results.json')
    for d in ('delay','long','retention'):
        check('audit.py',d)
    for d, serial in {
        'context': [('audit.py --source','results.csv'),('audit_extra.py','extra.csv')],
        'crosscheck': [('archive.py','counts.json'),('boundary.py','boundary.json'),('sample.py','sample.json')],
        'contrast_audit': [('recount.py','scores.csv'),('recount.py --bias','bias.json')],
        'sleep_audit': [('audit.py','audit.json'),('audit.py --topics','topics.csv'),('routing.py','routing.json')],
        'transplant': [('audit.py --source','result.json')],
        'polarity': [('fixture.py',None),('score.py',None)],
        'binding_audit': [('audit.py','result.json'),('audit.py --topics','topics.csv')],
    }.items():
        for cmd, output in serial:
            check(cmd,d,output)


if __name__=='__main__':
    if not __debug__: raise RuntimeError('Run without -O')
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--refit', action='store_true',help='Also retrain the main experiments in temporary directories')
    args = cli.parse_args()
    os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1',
                      OPENBLAS_NUM_THREADS='1', HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    start = time.monotonic()
    manifest()
    checks()
    if args.refit:
        for name in ('core','ports','late','more','focus'):
            check('replay35.py '+name)
    print('PASS',round(time.monotonic()-start,1),'s',flush=True)
