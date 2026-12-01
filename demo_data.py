"""Generate a small synthetic reference volume in NumPy format."""

import argparse
from pathlib import Path

import numpy as np


def demo(args):
    z, y, x = np.meshgrid(*(np.linspace(-1, 1, args.size, dtype=np.float32) for _ in range(3)),
                          indexing="ij")
    sphere = np.exp(-5 * ((x + 0.25) ** 2 + (y - 0.15) ** 2 + z ** 2))
    wave = 0.15 * np.sin(8 * x + 3 * z) * np.cos(5 * y)
    with args.output.open("xb") as stream:
        np.save(stream, (sphere + wave).astype(np.float32), allow_pickle=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.size < 1:
        parser.error("--size must be a positive integer.")
    demo(args)


if __name__ == "__main__":
    main()
