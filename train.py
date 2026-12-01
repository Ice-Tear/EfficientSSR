"""Train EfficientSSR on a low-resolution or reference volume."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from efficientssr.model import EfficientSSR
from efficientssr.sugs import SpatialSampler
from efficientssr.volume import load_volume, training_data


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return number


def setup():
    if not torch.cuda.is_available():
        raise RuntimeError("EfficientSSR's hash-grid field requires a CUDA-enabled PyTorch environment.")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def train(args):
    if args.sugs and args.dropout == 0:
        raise ValueError("SUGS requires a positive dropout probability.")
    if not 0 <= args.seed < 2**64:
        raise ValueError("The training seed must be in [0, 2**64).")
    setup()
    data = load_volume(args.input, args.shape)
    xyz, values, shape, bounds = training_data(data, args.reference, args.scale)
    del data
    xyz, values = xyz.cuda(), values.cuda()
    torch.manual_seed(args.seed)
    options = dict(shape_zyx=shape, scale=args.scale, dropout=args.dropout,
                   use_ansa=not args.no_ansa)
    model = EfficientSSR(**options, fused=args.fused).cuda()
    if args.optimizer == "apex":
        from apex.optimizers import FusedAdam

        optimizer = FusedAdam(model.parameters(), lr=0.01, adam_w_mode=True)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.0, fused=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200, eta_min=0.001)
    sampler = SpatialSampler(xyz, args.seed) if args.sugs else None
    args.output.mkdir(parents=True, exist_ok=False)
    if sampler is not None and args.fused:
        sampler.enable_cuda_graph(model, xyz)
    try:
        updates, windows = fit(args, model, xyz, values, optimizer, scheduler, sampler)
        if sampler is not None and sampler.scorer is not None:
            sampler.scorer.scores()
    finally:
        if sampler is not None:
            sampler.close()

    if not all(parameter.isfinite().all() for parameter in model.parameters()):
        raise FloatingPointError("The model has nonfinite parameters.")
    torch.save(dict(config=options, seed=args.seed, bounds=bounds, model=model.state_dict()),
               args.output / "weights.pt")
    stats = dict(epochs=args.epochs, updates=updates, lr_voxels=len(xyz), sugs=args.sugs,
                 ep_refreshes=0 if sampler is None else sampler.refreshes, sugs_windows=windows,
                 parameters=sum(parameter.numel() for parameter in model.parameters()),
                 optimizer=args.optimizer)
    (args.output / "training.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats), flush=True)


def fit(args, model, xyz, values, optimizer, scheduler, sampler):
    window = None
    updates = windows = 0
    index_device = xyz.device if args.fused else "cpu"
    shuffle_rng = np.random.default_rng(args.seed)

    for index in range(args.epochs):
        model.set_epoch(index)
        if sampler is not None and index >= 50:
            half = (index - 50) % 2
            if half == 0:
                window = sampler.window()
                windows += 1
            # The guided schedule is fixed for the window. Stage each epoch
            # once so individual batches can slice the device index vector.
            order = torch.as_tensor(window[half], dtype=torch.long, device=index_device)
        else:
            order = torch.from_numpy(shuffle_rng.permutation(len(xyz)))
        for offset in range(0, len(xyz), args.batch):
            ids = order[offset:offset + args.batch].to(xyz.device)
            optimizer.zero_grad()
            loss = (model(xyz[ids]) - values[ids]).square().mean()
            loss.backward()
            optimizer.step()
            updates += 1
            if sampler is not None and index < 50:
                sampler.refresh(model, xyz)
        if sampler is not None and index >= 50 and half == 1:
            sampler.refresh(model, xyz)
        scheduler.step()
        if index == 0 or (index + 1) % 10 == 0 or index + 1 == args.epochs:
            print(f"epoch {index + 1:3d} | updates {updates:5d} | last batch MSE {float(loss):.6g}",
                  flush=True)

    return updates, windows


def config_arguments(path):
    import yaml

    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid YAML in {path}: {error}") from error
    if not isinstance(config, dict):
        raise ValueError("Expected a YAML mapping of training options.")

    arguments = []
    switches = {"reference", "no_ansa", "sugs", "fused"}
    values = {"scale", "seed", "epochs", "batch", "dropout", "optimizer"}
    for name, value in config.items():
        if not isinstance(name, str):
            raise ValueError(f"Invalid training option name: {name!r}")
        option = "--" + name.replace("_", "-")
        if name in switches:
            if not isinstance(value, bool):
                raise ValueError(f"{name} must be true or false.")
            if value:
                arguments.append(option)
        elif name in {"input", "output"}:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a file or directory path.")
            arguments.append(f"{option}={path.parent / value}")
        elif name == "shape":
            if not isinstance(value, list) or len(value) != 3 or any(type(size) is not int for size in value):
                raise ValueError("shape must be a list of three integers in ZYX order.")
            arguments.extend([option, *map(str, value)])
        elif name in values:
            if type(value) not in (str, int, float):
                raise ValueError(f"{name} must be a string or a number.")
            arguments.append(f"{option}={value}")
        else:
            raise ValueError(f"Unknown training option: {name}")
    return arguments


def main():
    config_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    config_parser.add_argument("--config", type=Path, help="Load training options from a YAML file.")
    parser = argparse.ArgumentParser(description=__doc__, parents=[config_parser], allow_abbrev=False)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--shape", type=positive, nargs=3, metavar=("Z", "Y", "X"))
    parser.add_argument("--reference", action="store_true", help="Derive LR observations by striding the input.")
    parser.add_argument("--scale", type=positive, default=4)
    parser.add_argument("--seed", type=int, default=12, help="Seed for PyTorch training and sample ordering.")
    parser.add_argument("--epochs", type=int, choices=range(1, 201), default=200,
                          metavar="[1–200]", help="Stop early without changing the 200-epoch schedule.")
    parser.add_argument("--batch", type=positive, default=8192)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--optimizer", choices=("apex", "torch"), default="apex",
                          help="Use the paper's Apex FusedAdam or PyTorch's fused AdamW.")
    parser.add_argument("--no-ansa", action="store_true")
    parser.add_argument("--sugs", action="store_true")
    parser.add_argument("--fused", action="store_true", help="Enable fused ANSA and CUDA-graph SUGS scoring.")
    parser.add_argument("--output", type=Path, required=True)
    config, command_line = config_parser.parse_known_args()
    try:
        defaults = config_arguments(config.config) if config.config is not None else []
    except (OSError, ValueError) as error:
        parser.error(str(error))
    train(parser.parse_args(defaults + command_line))


if __name__ == "__main__":
    main()
