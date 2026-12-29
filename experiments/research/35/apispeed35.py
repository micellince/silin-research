"""Measure one full Session through BGE. No cache for incoming questions."""
import argparse
import json
import platform
from time import perf_counter_ns
from pathlib import Path
from quick35 import read
from session35 import Session, BGE_ID
from demo35 import encoder
from corpus35 import save, t
from latency35 import timing


def benchmark():
    text, cache, frame = read()
    frozen = encoder()
    book = Session(frozen, int(frame['seed']),encoder_id=BGE_ID)
    for q, r in frame['episodes']:
        book.finish(book.begin(text[q]), text[r])
    split, conditional = book.sleep()
    assert conditional
    book.finish(book.begin(text[int(frame['open'])]), text[frame['clues'][0]])
    records = [text[i] for i in frame['catalog']]
    prompts = [text[i] for i in frame['episodes'][1::2, 0]]
    started = perf_counter_ns()
    catalog = book.prepare(records)
    elapsed = (perf_counter_ns()-started)/1e6
    def read_one(i, pool=catalog):
        turn = book.begin(prompts[i % len(prompts)])
        return book.recall(turn, pool, contextual=True)
    for i in (0,1,2):
        x, y = read_one(i), read_one(i,records)
        assert x.contextual == y.contextual
        assert all(t.equal(a,b) for a,b in zip(x.result, y.result))
    counts = {'system':platform.system(), 'cpu':platform.machine(),
        'torch':str(t.__version__),'threads':t.get_num_threads(),
        'questions':len(set(prompts)), 'catalog':len(records), 'turn':book.turn,
        'split':split,'cue':conditional, 'prepare_once_ms':elapsed,
        'prepared_bytes':catalog._codes.numel()*catalog._codes.element_size(),
        'begin_only':timing(lambda i:book.begin(prompts[i%len(prompts)]),240),
        'prepared':timing(read_one,240),
        'reencode':timing(lambda i:read_one(i,records),40)}
    assert book.turn==161
    return counts


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    row=benchmark()
    print(json.dumps(row,indent=2))
    if args.out: save(args.out,row)
