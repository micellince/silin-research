"""Compare compact evidence, input locks and a paired live trace to archived values."""
import tempfile
from run35 import locked, SPECS, OUT, Path, json
from ports35 import read_ev
from metrics35 import summarize
from walk35 import build
from replay35 import record


def audit():
    assert locked() == json.loads((OUT/'inputs.json').read_text())['files']
    expected = json.loads((OUT/'metrics.json').read_text())
    tags = (*SPECS, 'old32', 'old64', 'nn81', 'nn512')
    assert set(expected) == set(tags)
    for tag in tags:
        assert summarize(read_ev(OUT/'evidence',tag)) == expected[tag], tag
    traces = json.loads((OUT/'raw-arrays.json').read_text())
    assert {'main','wide','no_update'} <= {f.stem for f in OUT.glob('*.npz')}
    for name in traces:
        path = OUT/(name+'.npz')
        if path.is_file():
            assert record(path) == traces[name], name
    with tempfile.TemporaryDirectory() as tmp:
        row = build(save_dir=Path(tmp)/'two')
        assert row == json.loads((OUT/'walk.json').read_text())
    print('Input provenance, 16 base summaries, retained raw traces and 64 individual probe records match.')


if __name__ == '__main__':
    if not __debug__: raise RuntimeError('Run without -O')
    audit()
