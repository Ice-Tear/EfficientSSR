"""Export EfficientSSR's mean and variance on a full-resolution grid."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from efficientssr.model import EfficientSSR
from efficientssr.volume import coordinate_batches, load_volume
from train import positive, setup


@torch.no_grad()
def infer(args):
    setup()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = state["config"]
    shape = tuple(config["shape_zyx"])
    reference = load_volume(args.reference, shape) if args.reference else None
    model = EfficientSSR(**config, fused=args.fused).cuda()
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    minimum, maximum = state["bounds"]
    data_scale = (maximum - minimum) / 2
    mse_sum = 0.0
    args.output.mkdir(parents=True, exist_ok=False)
    mean = np.lib.format.open_memmap(args.output / "mean.npy", mode="w+", dtype=np.float32, shape=shape)
    variance = np.lib.format.open_memmap(args.output / "variance.npy", mode="w+", dtype=np.float32, shape=shape)

    for index, xyz in coordinate_batches(shape, args.batch):
        actual = len(xyz)
        
        if actual < args.batch:
            xyz = torch.cat((xyz, xyz[-1:].expand(args.batch - actual, -1)))
        expectation, uncertainty = model.moments(xyz.cuda())
        signal = (expectation[:actual].flatten().cpu().numpy() + 1) * data_scale + minimum
        spread = uncertainty[:actual].flatten().cpu().numpy() * data_scale ** 2
        if not np.isfinite(signal).all() or not np.isfinite(spread).all():
            raise FloatingPointError("The predicted field contains nonfinite values.")
        mean.reshape(-1)[index] = signal
        variance.reshape(-1)[index] = spread
        if reference is not None:
            difference = signal.astype(np.float64) - reference.reshape(-1)[index]
            mse_sum += np.dot(difference, difference)

    mean.flush()
    variance.flush()
    summary = dict(shape_zyx=shape, points=math.prod(shape), files=["mean.npy", "variance.npy"])
    if reference is not None:
        mse = float(mse_sum / summary["points"])
        if mse > 0 and data_scale > 0:
            summary["psnr_db"] = 10 * math.log10((2 * data_scale) ** 2 / mse)
        summary["mse"] = mse
    (args.output / "inference.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Optional HR reference for PSNR and MSE.")
    parser.add_argument("--batch", type=positive, default=512)
    parser.add_argument("--fused", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    infer(parser.parse_args())


if __name__ == "__main__":
    main()
