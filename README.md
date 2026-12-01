# EfficientSSR

Core code for *Efficient Uncertainty Quantification and Spatial Super-Resolution Framework for Scientific Volume Data*. The reference field is an eight-level hash grid with a scalar readout. The training and inference entry points cover ANSA, analytic dropout uncertainty, and SUGS.

## Installation

The reference environment is Linux x86-64, Python 3.8, PyTorch 2.1.2 with CUDA 12.1, and an RTX 4090. Install a compatible NVIDIA driver, a CUDA Toolkit that matches the PyTorch CUDA version, a C++ compiler, and Git. Run from the repository root.

```bash
conda create -n efficientssr python=3.8 pip
conda activate efficientssr
python -m pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation \
  'git+https://github.com/NVlabs/tiny-cuda-nn.git@4892659e015b12bd2fce446b8a8e33e646b21746#subdirectory=bindings/torch'
```

For training with the paper's optimizer, install [NVIDIA Apex](https://github.com/NVIDIA/apex) with its C++ and CUDA extensions built against the same PyTorch environment. If using a recent Apex checkout, check compatibility with your PyTorch version. The example below uses PyTorch's fused AdamW, which does not require Apex. The installation sources are the [PyTorch version archive](https://pytorch.org/get-started/previous-versions/) and the [tiny-cuda-nn repository](https://github.com/NVlabs/tiny-cuda-nn).

Pass `--fused` to build and use the paper's K20 training and K26 inference CUDA operations. When combined with `--sugs`, it also enables the original scoring path: a CUDA Graph runs fused neighborhood aggregation, linear-readout variance, and ordered grid updates, while a background thread prepares the next probes in pinned CPU memory. The first use compiles the extensions into PyTorch's extension cache. Set `CUDA_HOME` to the Toolkit root if PyTorch cannot find it. PyTorch normally detects the architecture from the visible GPU. On an RTX 4090, an explicit setting is `TORCH_CUDA_ARCH_LIST=8.9`.

During the uncertainty-guided stage, fused training copies the fixed supervision order to the GPU once per epoch. Batches then slice that order on the GPU. The device index vector uses eight bytes per observed LR voxel. The warm-up uses the original per-batch transfer.

## Quick start

The synthetic example generates its own reference volume. Training samples every fourth voxel along each axis.

```bash
mkdir -p outputs
python demo_data.py --output outputs/demo.npy
python train.py --input outputs/demo.npy --reference --scale 4 \
  --optimizer torch --epochs 10 --output outputs/demo-model
python inf.py --checkpoint outputs/demo-model/weights.pt \
  --reference outputs/demo.npy --output outputs/demo-field
```

From the repository root, you can also use `python -m train` and `python -m inf`.

The inference command saves `mean.npy` and `variance.npy` as float32 ZYX arrays in the input's value units and squared units, respectively. The optional reference reports full-grid PSNR and MSE. Variance measures uncertainty induced by dropout at the readout, conditional on the trained field features.

For an LR-only input, omit `--reference` from training. The reconstructed ZYX shape is the LR shape multiplied by `--scale`. Inputs can be three-dimensional `.npy` files or headerless little-endian float32 files with `--shape Z Y X`. In reference mode that shape belongs to the full volume and its extrema set the normalization range.

## Full training

The Vortex example uses frame 1, a single-channel `128 × 128 × 128` float32 volume, with `4×` super-resolution, ANSA, and SUGS. Place `origin_vortex_0001.dat` at `data/vortex/origin_vortex_0001.dat` before running these commands.

```bash
python train.py --config configs/vortex.yaml
python inf.py --checkpoint outputs/vortex-x4/weights.pt --fused --output outputs/vortex-field
```

Paths inside the YAML file are relative to that file. You can pass `--input` or `--output` to override them. If Apex is unavailable, pass `--optimizer torch`.

You can also specify the training options on the command line.

```bash
python train.py --input /path/to/volume.npy --scale 4 --seed 12 \
  --epochs 200 --sugs --fused --optimizer apex --output outputs/full-model
python inf.py --checkpoint outputs/full-model/weights.pt \
  --fused --output outputs/full-field
```

Add `--reference` to the training command if this file is an HR reference from which to derive LR observations. Use `--no-ansa` to train with direct hash-grid queries. Use `--sugs` to enable uncertainty-guided sampling after 50 warm-up epochs. Both stages use the same number of training samples per epoch, and each guided two-epoch window covers all observed voxels.

Set `--seed` to control readout initialization, training dropout, ANSA sampling, and the data order. SUGS derives separate streams for allocation and asynchronous probing from the same seed. The hash grid and decoder use tiny-cuda-nn's default initialization. CUDA training may still vary slightly between runs.

Training saves the model weights, configuration, seed, and normalization bounds in `weights.pt`, which `inf.py` reads directly. Training counts are saved in `training.json`. Each run writes to a new output directory.

## Python modules

| Component | Entry point |
| --- | --- |
| Model | `efficientssr.model.EfficientSSR` |
| ANSA | `efficientssr.ansa.ANSA` |
| Linear and sinusoidal Generalized EP | `efficientssr.ep.linear`, `efficientssr.ep.sinusoidal` |
| SUGS | `efficientssr.sugs.SpatialSampler` |

The executable hash-grid model uses the linear EP readout. The sinusoidal function accepts latent features, the sinusoidal phase's affine weights and bias, the scalar readout's weights and bias, and a dropout probability. It can be used independently on compatible output heads.
