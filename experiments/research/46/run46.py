"""Run the whole online learning and history experiment in a fresh output folder."""

from argparse import ArgumentParser
from pathlib import Path

from measure46 import main_data, save_main
from variants46 import supplement


def run_all():
    if not __debug__:
        raise RuntimeError("Run without -O")
    ap = ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    folder = ap.parse_args().out
    save_main(folder, *main_data())
    print("original + paired exposure", flush=True)
    supplement(folder)


if __name__ == "__main__":
    run_all()
