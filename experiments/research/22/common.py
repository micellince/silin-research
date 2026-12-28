"""Reproducible, local CPU experiment utilities. No model or data downloads."""
from pathlib import Path
import argparse, json, os, random
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
import torch
from torch import nn
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
ROOT=Path(__file__).parent.resolve()
SEEDS={'dev': (31, 67), 'held': (1061, 1129, 1223, 1301, 1429, 1543, 1607, 1753)}
def setup(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
def params(net):
    return sum(t.numel() for t in net.parameters() if t.requires_grad)
def parse():
    p=argparse.ArgumentParser()
    p.add_argument('--split',choices=SEEDS,default='dev')
    p.add_argument('--out',type=Path,default=ROOT/'results')
    return p.parse_args()
def emit(path, data):
    def as_list(x):
        if isinstance(x, np.ndarray):return x.tolist()
        if isinstance(x, np.generic):return x.item()
        raise TypeError(type(x))
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(data,ensure_ascii=False,sort_keys=True,indent=1,default=as_list,allow_nan=False)+'\n')
def paired(x,y):
    # Percentile bootstrap of independent seed-level paired means, not overlapping timesteps.
    d=np.asarray(x)-np.asarray(y)
    s=np.random.default_rng(20261227).choice(d,(10000,len(d))).mean(axis=1)
    return {'delta':float(d.mean()), 'lo':float(np.quantile(s,.025)), 'hi':float(np.quantile(s,.975)), 'seeds':len(d)}
def agg(ds):
    if isinstance(ds[0],dict):return {k:agg([r[k] for r in ds]) for k in ds[0]}
    return float(np.mean(ds,dtype=np.float64))

