"""Where the kernels run: an NVIDIA GPU (:mod:`nvrtc`), an Apple GPU (:mod:`metal`) or the CPU (:mod:`cpu`).

The three modules have one interface (``compile_source``, ``Module``, ``Kernel``, ``DeviceArray`` and the device
queries); the engine imports it from here. An NVIDIA GPU is used when the CUDA driver is there; otherwise an Apple
GPU when PyObjC's Metal bindings are installed; otherwise the CPU (with a warning on Apple
Silicon, where that means an incomplete installation). ``SPECTMC_BACKEND=cuda``, ``metal`` or ``cpu`` chooses.
"""
from __future__ import annotations

import importlib.util
import os
import platform
import sys
import warnings

_BACKENDS = ("cuda", "metal", "cpu")


def _choose() -> str:
    want = os.environ.get("SPECTMC_BACKEND", "").strip().lower()
    if want in _BACKENDS:
        return want
    if want:
        raise ValueError(f"SPECTMC_BACKEND is one of {', '.join(_BACKENDS)}, not {want!r}")
    from . import nvrtc

    try:
        nvrtc._load_cuda()
        return "cuda"
    except OSError:
        pass
    if sys.platform == "darwin" and platform.machine() == "arm64":
        if importlib.util.find_spec("Metal") is not None:
            return "metal"
        warnings.warn("spectmc runs on the CPU, which is slow: PyObjC's Metal bindings, which it needs to use this Mac's "
                      "GPU, are not installed. Install them with: pip install pyobjc-framework-Metal "
                      "(SPECTMC_BACKEND=cpu chooses the CPU without this warning)", RuntimeWarning, stacklevel=2)
    return "cpu"


#: 'cuda', 'metal' or 'cpu'
NAME = _choose()
#: PyTorch's device for what is computed with tensors beside the kernels (the back projector)
TORCH_DEVICE = "cuda" if NAME == "cuda" else "cpu"

if NAME == "cuda":
    from .nvrtc import (DeviceArray, Kernel, Module, allocated_bytes, available, compile_source,  # noqa: F401
                        compute_capability, init, mem_info, multiprocessors, peak_bytes, synchronize)
elif NAME == "metal":
    from .metal import (DeviceArray, Kernel, Module, allocated_bytes, available, compile_source,  # noqa: F401
                        compute_capability, init, mem_info, multiprocessors, peak_bytes, synchronize)
else:
    from .cpu import (DeviceArray, Kernel, Module, allocated_bytes, available, compile_source,  # noqa: F401
                      compute_capability, init, mem_info, multiprocessors, peak_bytes, synchronize)
