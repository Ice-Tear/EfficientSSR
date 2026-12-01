"""Build and load the optional fused CUDA paths."""

import os
from functools import lru_cache
from pathlib import Path


@lru_cache(None)
def extension(stem):
    from torch.utils.cpp_extension import load

    sources = Path(__file__).with_name("native")
    os.environ.setdefault("MAX_JOBS", "2")
    return load(
        name=f"efficientssr_{stem}",
        sources=[str(sources / (stem + suffix)) for suffix in (".cpp", ".cu")],
        extra_cflags=["-O3", "-ffp-contract=off"],
        extra_cuda_cflags=["-O3", "--fmad=false", "--prec-div=true", "--prec-sqrt=true"],
    )
