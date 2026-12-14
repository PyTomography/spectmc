"""CUDA without a toolchain: NVRTC runtime compilation and the CUDA driver API through ctypes.

Why this route: PyTorch ships NVRTC (``torch/lib/nvrtc64_*.dll`` on Windows, ``libnvrtc.so`` in the CUDA wheels on
Linux) and the CUDA driver comes with the GPU driver, so the Monte Carlo kernel compiles at first use on any machine
that runs PyTorch on CUDA, without nvcc, MSVC or a C++ extension build (fragile on Windows). PyTorch itself is not
imported: a process holding only a driver context commits about 0.6 GB of host memory, against about 1.8 GB for a
PyTorch CUDA process (measured on this machine, where free commit is the binding limit; on Windows every device
allocation is also backed by host commit). The primary context is shared with PyTorch if PyTorch uses CUDA in the
same process. Compiled images are cached in ``<cache>/kernels`` (``spectmc.cache``; keyed by source, options,
architecture and NVRTC version).
"""
from __future__ import annotations

import ctypes
import glob
import hashlib
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_nvrtc = None
_cuda = None
_ctx = None
_dev = None

_allocated = 0  # bytes of device memory held by DeviceArrays
_peak = 0
_keep: list = []  # libraries NVRTC needs, kept loaded


def _torch_lib_dir() -> Path | None:
    spec = importlib.util.find_spec("torch")
    if spec is None or not spec.submodule_search_locations:
        return None
    return Path(list(spec.submodule_search_locations)[0]) / "lib"


def _load_nvrtc():
    global _nvrtc
    if _nvrtc is not None:
        return _nvrtc
    cands: list[str] = []
    lib = _torch_lib_dir()
    if sys.platform == "win32":
        if lib is not None:
            cands += sorted(glob.glob(str(lib / "nvrtc64_*.dll")), reverse=True)
        for d in os.environ.get("PATH", "").split(os.pathsep):
            cands += sorted(glob.glob(os.path.join(d, "nvrtc64_*.dll")), reverse=True)
        cands = [c for c in cands if ".alt." not in c]
        if lib is not None and hasattr(os, "add_dll_directory") and lib.is_dir():
            os.add_dll_directory(str(lib))
    else:
        if lib is not None:
            cands += sorted(glob.glob(str(lib / "libnvrtc*.so*")))
        for p in sys.path:
            cands += sorted(glob.glob(os.path.join(p, "nvidia", "cuda_nvrtc", "lib", "libnvrtc.so*")))
        cands += ["libnvrtc.so", "libnvrtc.so.12"]
    err = None
    for c in cands:
        try:
            if sys.platform == "win32" and os.path.dirname(c):
                # NVRTC opens its built-ins library by name while compiling: loaded first from its own folder, it is
                # found whatever the process's DLL search path is (python.exe, pythonw.exe, the installed runtime)
                for builtins in sorted(glob.glob(os.path.join(os.path.dirname(c), "nvrtc-builtins64_*.dll"))):
                    _keep.append(ctypes.CDLL(builtins))
            _nvrtc = ctypes.CDLL(c)
            return _nvrtc
        except OSError as e:
            err = e
    raise RuntimeError(f"NVRTC, the CUDA runtime compiler, was not found (PyTorch lib folder {lib}, PATH): {err}. "
                       "It comes with a CUDA build of PyTorch: "
                       "pip install torch --index-url https://download.pytorch.org/whl/cu128")


def _load_cuda():
    global _cuda
    if _cuda is None:
        cu = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
        vp, ui, sz = ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t
        cu.cuLaunchKernel.argtypes = [vp, ui, ui, ui, ui, ui, ui, ui, vp, vp, vp]
        cu.cuModuleLoadData.argtypes = [vp, vp]
        cu.cuModuleGetFunction.argtypes = [vp, vp, ctypes.c_char_p]
        cu.cuFuncGetAttribute.argtypes = [vp, ctypes.c_int, vp]
        cu.cuGetErrorString.argtypes = [ctypes.c_int, vp]
        cu.cuMemAlloc_v2.argtypes = [vp, sz]
        cu.cuMemFree_v2.argtypes = [ctypes.c_uint64]
        cu.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, vp, sz]
        cu.cuMemcpyDtoH_v2.argtypes = [vp, ctypes.c_uint64, sz]
        cu.cuMemsetD8_v2.argtypes = [ctypes.c_uint64, ctypes.c_ubyte, sz]
        cu.cuMemGetInfo_v2.argtypes = [vp, vp]
        cu.cuDeviceGetAttribute.argtypes = [vp, ctypes.c_int, ctypes.c_int]
        cu.cuCtxSetCurrent.argtypes = [vp]
        _cuda = cu
    return _cuda


def _cu_check(res: int, what: str) -> None:
    if res != 0:
        p = ctypes.c_char_p()
        _load_cuda().cuGetErrorString(res, ctypes.byref(p))
        raise RuntimeError(f"CUDA driver error {res} in {what}: {p.value.decode() if p.value else '?'}")


def init(device: int | None = None) -> None:
    """Retain the device's primary context (shared with PyTorch) and make it current in this thread."""
    global _ctx, _dev
    cu = _load_cuda()
    if _ctx is None:
        _cu_check(cu.cuInit(0), "cuInit")
        ordinal = int(device if device is not None else os.environ.get("SPECTMC_GPU", 0))
        dev = ctypes.c_int()
        _cu_check(cu.cuDeviceGet(ctypes.byref(dev), ordinal), "cuDeviceGet")
        ctx = ctypes.c_void_p()
        _cu_check(cu.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev), "cuDevicePrimaryCtxRetain")
        _ctx, _dev = ctx, dev
    _cu_check(cu.cuCtxSetCurrent(_ctx), "cuCtxSetCurrent")


def device_attribute(attr: int) -> int:
    init()
    v = ctypes.c_int()
    _cu_check(_load_cuda().cuDeviceGetAttribute(ctypes.byref(v), attr, _dev), "cuDeviceGetAttribute")
    return v.value


def compute_capability() -> tuple[int, int]:
    return device_attribute(75), device_attribute(76)


def multiprocessors() -> int:
    return device_attribute(16)


def mem_info() -> tuple[int, int]:
    """(free, total) device bytes."""
    init()
    f, t = ctypes.c_size_t(), ctypes.c_size_t()
    _cu_check(_load_cuda().cuMemGetInfo_v2(ctypes.byref(f), ctypes.byref(t)), "cuMemGetInfo")
    return f.value, t.value


def allocated_bytes() -> int:
    """Device memory the engine's buffers hold now (allocated through the driver, outside PyTorch's allocator:
    ``torch.cuda.max_memory_allocated`` does not count them)."""
    return _allocated


def peak_bytes(reset: bool = False) -> int:
    """The most device memory the engine's buffers held at once (since the last reset)."""
    global _peak
    peak = _peak
    if reset:
        _peak = _allocated
    return peak


def synchronize() -> None:
    _cu_check(_load_cuda().cuCtxSynchronize(), "cuCtxSynchronize")


def available() -> tuple[bool, str]:
    try:
        init()
        _load_nvrtc()
        major, minor = compute_capability()
        return True, f"CUDA device {_dev.value}, compute capability {major}.{minor}, NVRTC {nvrtc_version()}"
    except Exception as e:  # pragma: no cover - depends on the machine
        return False, str(e)


# ---------------------------------------------------------------------------------------------------------------
# NVRTC
# ---------------------------------------------------------------------------------------------------------------
def _nvrtc_check(res: int, prog=None) -> None:
    if res != 0:
        nv = _load_nvrtc()
        nv.nvrtcGetErrorString.restype = ctypes.c_char_p
        msg = nv.nvrtcGetErrorString(res).decode()
        raise RuntimeError(f"NVRTC error {res}: {msg}\n{_program_log(prog) if prog is not None else ''}")


def _program_log(prog) -> str:
    nv = _load_nvrtc()
    n = ctypes.c_size_t()
    nv.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
    buf = ctypes.create_string_buffer(n.value)
    nv.nvrtcGetProgramLog(prog, buf)
    return buf.value.decode(errors="replace")


def nvrtc_version() -> tuple[int, int]:
    nv = _load_nvrtc()
    a, b = ctypes.c_int(), ctypes.c_int()
    _nvrtc_check(nv.nvrtcVersion(ctypes.byref(a), ctypes.byref(b)))
    return a.value, b.value


def _supported_archs() -> list[int]:
    nv = _load_nvrtc()
    if not hasattr(nv, "nvrtcGetNumSupportedArchs"):
        return []
    n = ctypes.c_int()
    nv.nvrtcGetNumSupportedArchs(ctypes.byref(n))
    arr = (ctypes.c_int * n.value)()
    nv.nvrtcGetSupportedArchs(arr)
    return list(arr)


def compile_source(source: str, options: Sequence[str] = (), cache_dir: str | Path | None = None,
                   name: str = "kernel.cu") -> tuple[bytes, str]:
    """Compile CUDA C++ to a CUBIN for the current device (PTX for the newest architecture NVRTC knows, if it does
    not know the device's). Returns (image, 'cubin' | 'ptx')."""
    major, minor = compute_capability()
    arch = major * 10 + minor
    supported = _supported_archs()
    use_cubin = not supported or arch in supported
    if not use_cubin:
        arch = max(a for a in supported if a <= arch)
    opts = [f"--gpu-architecture={'sm' if use_cubin else 'compute'}_{arch}", "--std=c++17", *options]
    key = hashlib.sha256("\0".join([source, *opts, repr(nvrtc_version())]).encode()).hexdigest()[:24]
    if cache_dir:
        cache = Path(cache_dir)
    else:
        from ..cache import cache_dir as root

        cache = root() / "kernels"
    kind = "cubin" if use_cubin else "ptx"
    cfile = cache / f"{key}.{kind}"
    if cfile.is_file():
        return cfile.read_bytes(), kind
    nv = _load_nvrtc()
    prog = ctypes.c_void_p()
    _nvrtc_check(nv.nvrtcCreateProgram(ctypes.byref(prog), source.encode(), name.encode(), 0, None, None))
    try:
        copts = (ctypes.c_char_p * len(opts))(*[o.encode() for o in opts])
        res = nv.nvrtcCompileProgram(prog, len(opts), copts)
        if res != 0:
            _nvrtc_check(res, prog)
        n = ctypes.c_size_t()
        if use_cubin:
            _nvrtc_check(nv.nvrtcGetCUBINSize(prog, ctypes.byref(n)))
            buf = ctypes.create_string_buffer(n.value)
            _nvrtc_check(nv.nvrtcGetCUBIN(prog, buf))
        else:
            _nvrtc_check(nv.nvrtcGetPTXSize(prog, ctypes.byref(n)))
            buf = ctypes.create_string_buffer(n.value)
            _nvrtc_check(nv.nvrtcGetPTX(prog, buf))
        image = buf.raw
    finally:
        nv.nvrtcDestroyProgram(ctypes.byref(prog))
    try:
        cache.mkdir(parents=True, exist_ok=True)
        tmp = cfile.with_suffix(".tmp")
        tmp.write_bytes(image)
        tmp.replace(cfile)
    except OSError:
        pass
    return image, kind


# ---------------------------------------------------------------------------------------------------------------
# Device memory, modules, kernels
# ---------------------------------------------------------------------------------------------------------------
_OUT_OF_MEMORY = 2  # CUDA_ERROR_OUT_OF_MEMORY


def _release_pytorch_cache() -> bool:
    """Return to the device the memory PyTorch keeps reserved but is not using. The context is shared with PyTorch,
    whose allocator holds on to freed blocks; they are asked back only when an allocation here fails."""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available():
        return False
    torch.cuda.empty_cache()
    return True


class DeviceArray:
    """A device buffer with a NumPy dtype and shape."""

    def __init__(self, shape, dtype=np.float32, data: np.ndarray | None = None):
        init()
        self.shape = tuple(int(s) for s in (np.shape(data) if data is not None else np.atleast_1d(shape)))
        self.dtype = np.dtype(data.dtype if data is not None else dtype)
        self.nbytes = int(np.prod(self.shape, dtype=np.int64)) * self.dtype.itemsize
        cu, p = _load_cuda(), ctypes.c_uint64()
        res = cu.cuMemAlloc_v2(ctypes.byref(p), max(self.nbytes, 1))
        if res == _OUT_OF_MEMORY and _release_pytorch_cache():
            res = cu.cuMemAlloc_v2(ctypes.byref(p), max(self.nbytes, 1))
        _cu_check(res, f"cuMemAlloc({self.nbytes})")
        self.ptr = int(p.value)
        global _allocated, _peak
        _allocated += self.nbytes
        _peak = max(_peak, _allocated)
        if data is not None:
            self.upload(data)
        else:
            self.zero()

    @classmethod
    def from_numpy(cls, a: np.ndarray) -> "DeviceArray":
        return cls(None, data=np.ascontiguousarray(a))

    def upload(self, a: np.ndarray) -> None:
        a = np.ascontiguousarray(a, dtype=self.dtype)
        if a.nbytes != self.nbytes:
            raise ValueError("size mismatch")
        _cu_check(_load_cuda().cuMemcpyHtoD_v2(self.ptr, a.ctypes.data, a.nbytes), "cuMemcpyHtoD")

    def zero(self) -> None:
        _cu_check(_load_cuda().cuMemsetD8_v2(self.ptr, 0, max(self.nbytes, 1)), "cuMemsetD8")

    def numpy(self) -> np.ndarray:
        out = np.empty(self.shape, self.dtype)
        synchronize()
        _cu_check(_load_cuda().cuMemcpyDtoH_v2(out.ctypes.data, self.ptr, self.nbytes), "cuMemcpyDtoH")
        return out

    def free(self) -> None:
        if self.ptr:
            global _allocated
            _load_cuda().cuMemFree_v2(self.ptr)
            self.ptr = 0
            _allocated -= self.nbytes

    def __del__(self):  # pragma: no cover
        try:
            self.free()
        except Exception:
            pass

    def numel(self) -> int:
        return int(np.prod(self.shape))


class Module:
    def __init__(self, image: bytes):
        init()
        self._mod = ctypes.c_void_p()
        self._image = ctypes.create_string_buffer(image, len(image))
        _cu_check(_load_cuda().cuModuleLoadData(ctypes.byref(self._mod), ctypes.cast(self._image, ctypes.c_void_p)),
                  "cuModuleLoadData")
        self._funcs: dict[str, Kernel] = {}

    def function(self, name: str) -> "Kernel":
        if name not in self._funcs:
            f = ctypes.c_void_p()
            _cu_check(_load_cuda().cuModuleGetFunction(ctypes.byref(f), self._mod, name.encode()),
                      f"cuModuleGetFunction({name})")
            self._funcs[name] = Kernel(f, name)
        return self._funcs[name]


class Kernel:
    def __init__(self, func: ctypes.c_void_p, name: str):
        self.func = func
        self.name = name

    def attribute(self, attr: int) -> int:
        v = ctypes.c_int()
        _cu_check(_load_cuda().cuFuncGetAttribute(ctypes.byref(v), attr, self.func), "cuFuncGetAttribute")
        return v.value

    @property
    def num_regs(self) -> int:
        return self.attribute(4)

    @property
    def local_bytes(self) -> int:
        return self.attribute(3)

    def max_blocks_per_sm(self, block: int, shared: int = 0) -> int:
        n = ctypes.c_int()
        _cu_check(_load_cuda().cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(n), self.func, int(block),
                                                                           ctypes.c_size_t(int(shared))),
                  "cuOccupancyMaxActiveBlocksPerMultiprocessor")
        return int(n.value)

    def __call__(self, grid: int | tuple, block: int | tuple, args: Sequence[Any], shared: int = 0) -> None:
        """Launch on the default stream. ``args``: ctypes objects or DeviceArrays (passed as pointers)."""
        init()
        g = (grid, 1, 1) if isinstance(grid, int) else tuple(grid) + (1,) * (3 - len(grid))
        b = (block, 1, 1) if isinstance(block, int) else tuple(block) + (1,) * (3 - len(block))
        keep = []
        ptrs = (ctypes.c_void_p * max(len(args), 1))()
        for i, a in enumerate(args):
            if isinstance(a, DeviceArray):
                a = ctypes.c_uint64(a.ptr)
            elif isinstance(a, int):
                a = ctypes.c_int(a)
            elif isinstance(a, float):
                a = ctypes.c_float(a)
            keep.append(a)
            ptrs[i] = ctypes.cast(ctypes.byref(a), ctypes.c_void_p)
        _cu_check(_load_cuda().cuLaunchKernel(self.func, g[0], g[1], g[2], b[0], b[1], b[2], shared, None, ptrs, None),
                  f"cuLaunchKernel({self.name})")
