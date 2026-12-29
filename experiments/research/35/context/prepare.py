"""Optional offline regeneration of 12 cue vectors. No training or downloads."""
from pathlib import Path
import json, sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]/'28'))
from lab import Encoder, CHECKS, np

TEXT = [
    '现在讨论的是哪一套方案？',
    '用蓝色封面的那套方案。', '用橙色封面的那套方案。', '按负责人刚才口头通知的安排。',
    '这次采用蓝色封面的方案。', '这次采用橙色封面的方案。', '这次采用负责人当面交代的方案。',
    '就照那本蓝皮的来吧。', '就照那本橙皮的来吧。', '刚才领头的怎么说，咱们就怎么办。',
    '墙上的钟走得准吗？', '刚刚对过时间，走得很准。'
]

if __name__ == '__main__':
    encode = Encoder()
    raw = np.stack([encode(s).numpy() for s in TEXT])
    with np.load(ROOT.parent/'frozen.npz') as z:
        assert CHECKS == json.loads(z['checks'].item())
        assert np.array_equal(encode(str(z['texts'][1])).numpy(), z['raw'][1])
        assert set(TEXT).isdisjoint(z['texts'])
    path = ROOT/'cues.npz'
    if path.exists():
        with np.load(path) as z:
            assert np.array_equal(z['texts'], TEXT) and np.array_equal(z['raw'], raw)
    else:
        np.savez_compressed(path, texts=TEXT, raw=raw, checks=json.dumps(CHECKS))
    print('Offline cues verified:', raw.shape)
