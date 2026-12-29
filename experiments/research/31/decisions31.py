"""Post-hoc audit. Only reads the already locked 2x2 test choices."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'results'


def summarize():
    expected = json.loads((OUT/'new.json').read_text())
    summary = {}
    with np.load(OUT/'new_scores.npz') as saved:
        for base,groups in expected.items():
            summary[base] = {}
            for group,delays in groups.items():
                results = summary[base][group] = {}
                for lag,report in delays.items():
                    s = saved[f'{base}_{group}_{lag}']
                    # individual, order (XY or YX), topic, query (now or first), option (X or Y)
                    delta = s[...,1]-s[...,0]
                    decision = (delta > 1e-6).astype('int8') - (delta < -1e-6).astype('int8')
                    strict = (decision!=0).all(axis=(1,3))
                    switches = (decision[:,0]*decision[:,1]<0).sum(-1)
                    expected_choice = np.array([[1,-1],[-1,1]])[None,:,None,:]
                    correct = (decision == expected_choice).all(axis=(1,3))
                    assert correct.sum() == report['all4']
                    # A tie in any decision is excluded from the change categories.
                    counts = [int(((switches==i)&strict).sum()) for i in range(3)]
                    assert sum(counts) + int((~strict).sum()) == report['pairs']
                    results[lag] = dict(switched_0_1_2=counts, any_tie=int((~strict).sum()),
                        same_option_all_four=int((abs(decision.sum(axis=(1,3)))==4).sum()),
                        all_correct=int(correct.sum()), topics_ever_correct=int(correct.any(0).sum()),
                        first_case_scores=s[0,:,0].tolist(), first_case_choices=decision[0,:,0].tolist())
    return summary


if __name__ == '__main__':
    result = summarize()
    target = OUT/'decisions.json'
    if target.exists():
        assert result == json.loads(target.read_text())
    else:
        target.write_text(json.dumps(result, indent=2)+'\n')
    for name, row in result['birth'].items():
        print(name, row['0']['switched_0_1_2'], row['0']['any_tie'], row['0']['first_case_choices'])
