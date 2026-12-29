"""Post-hoc repeat of the ablation at 64x64 using the already sealed code."""
from run34 import OUT, Path, argparse, run

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=OUT)
    run('off64_42',p.parse_args().out)
