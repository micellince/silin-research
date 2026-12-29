"""Post-training identity check. A linear mean can be folded into the two heads."""
from evaluate import (Trial, t, MODELS, doubled, data, step, B, write)
from model import MODES


@t.inference_mode()
def fold(mode):
    net = Trial('tile',mode)
    net.load_state_dict(t.load(MODELS/f'tile_{mode}.pt',map_location='cpu',weights_only=True))
    direct = Trial('direct',mode)
    direct.w.copy_(net.w)
    direct.decode.copy_(net.decode[:,net.up,:]/4)
    direct.forecast.copy_(net.forecast[:,net.up,:]/4)
    # The expansion below is just for checking algebra. In an implementation
    # that ties the four rows, one can keep only 36 independent rows per head.
    d = data('tile')
    h = t.zeros(B,144)
    errors, changed, total = [], 0, 0
    for segment,advance in [(d.code[:,:80].flatten(1,2),True),(d.code[:,80:,0],False)]:
        for z in doubled(segment).unbind(1):
            next_h,s,c,p = step(net,h,z)
            next_direct,u,q,r = step(direct,h,z)
            assert t.equal(next_h,next_direct) and t.equal(s,u)
            changed += int((q!=c).any(1).sum())
            total += len(z)
            errors.append(float((p-r).abs().max()))
            if advance:
                h = next_h
    return dict(messages=total,changed_codes=changed,max_prediction_abs_diff=max(errors))


if __name__=='__main__':
    results = {mode:fold(mode) for mode in MODES}
    print(results)
    write('fold.json',results)
