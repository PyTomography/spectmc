"""The kernels on an Apple GPU: the same CUDA C++ source, translated to the Metal Shading Language at first use.

For Apple Silicon. The module has the interface of :mod:`nvrtc` (``compile_source``, ``Module``, ``Kernel``,
``DeviceArray`` and the device queries); :mod:`device` chooses. It needs PyObjC's Metal bindings
(``pip install pyobjc-framework-Metal``); the compiler is the one in macOS, so no Xcode is needed.

Metal's language is C++14 with restrictions, and the translation (``translate``) is about those:

* **No global variables.** The whole source becomes the body of one struct, ``spectmc_K``, whose members are what CUDA
  has as globals (``threadIdx``, ``blockIdx``, ``blockDim``, ``gridDim`` and the block's shared memory) and whose
  member functions are the source's functions. A generated ``kernel`` function per kernel fills the struct in and
  calls the member.
* **Every pointer and reference names its address space.** References are to a thread's own variables (``thread``);
  pointers are into device memory (``device``), except the ones listed in ``_LOCAL_POINTERS`` (out-parameters and
  shared memory), which the translation checks are still there.
* **No pointers in buffers.** All device arrays live in one buffer, the heap, and a "device pointer" on the host is an
  offset into it. ``Params`` (and ``TabParams``) reach a kernel as raw bytes with offsets where the pointers are; the
  generated code copies them into the kernel's own struct, turning offsets into pointers.
* **No double.** The only doubles that matter are the statistics the blocks add their sums to: a float64 device array
  is kept as pairs of floats (a value and the rounding error of its additions), which add up exactly like a double
  would for this purpose. ``erf`` and ``cbrt`` are missing from Metal's library and are defined here.
* **No warps.** ``__activemask`` is the thread itself, so the warp-aggregated increment is a plain atomic one.

A launch waits for the GPU to finish, so ``synchronize`` has nothing to do.

Environment: ``SPECTMC_METAL_HEAP_GB`` is the size of the heap (default: a quarter of the memory, at most what one
Metal buffer may be).
"""
from __future__ import annotations

import ctypes
import os
import re
import struct
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_dev = None
_queue = None
_heap = None        # the MTLBuffer every device array lives in
_heap_view: np.ndarray | None = None
_free: list[list[int]] = []   # [offset, size] of the heap's free blocks, by offset
_allocated = 0
_peak = 0

#: Floats of ``extern __shared__`` memory a block has (MAX_WIN x N_STATS of mc.cu).
SHARED_FLOATS = 1024
_ALIGN = 256
_HEAP_START = 4096   # offset 0 is the null pointer


def _metal():
    try:
        import Metal
    except ImportError as e:
        raise RuntimeError("spectmc's Metal backend needs PyObjC's Metal bindings: "
                           "pip install pyobjc-framework-Metal") from e
    return Metal


def init(device: int | None = None) -> None:
    """The system's GPU, a command queue and the heap."""
    global _dev, _queue, _heap, _heap_view, _free
    if _dev is not None:
        return
    Metal = _metal()
    dev = Metal.MTLCreateSystemDefaultDevice()
    if dev is None:
        raise RuntimeError("no Metal device")
    try:
        ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, AttributeError):
        ram = 8 << 30
    want = float(os.environ.get("SPECTMC_METAL_HEAP_GB", 0)) * 2 ** 30 or ram / 4
    size = int(min(want, dev.maxBufferLength())) // _ALIGN * _ALIGN
    heap = dev.newBufferWithLength_options_(size, Metal.MTLResourceStorageModeShared)
    if heap is None:
        raise RuntimeError(f"could not allocate a Metal buffer of {size / 2 ** 30:.1f} GB (SPECTMC_METAL_HEAP_GB)")
    _heap_view = np.frombuffer(heap.contents().as_buffer(size), np.uint8)
    _dev, _queue, _heap = dev, dev.newCommandQueue(), heap
    _free = [[_HEAP_START, size - _HEAP_START]]


def compute_capability() -> tuple[int, int]:
    return 0, 0


def multiprocessors() -> int:
    """The engine sizes its launches from this (so many blocks of 128 threads per multiprocessor)."""
    return int(os.environ.get("SPECTMC_METAL_UNITS", 64))


def mem_info() -> tuple[int, int]:
    """(free, total) bytes of the heap."""
    init()
    return sum(s for _, s in _free), int(_heap_view.size)


def allocated_bytes() -> int:
    return _allocated


def peak_bytes(reset: bool = False) -> int:
    global _peak
    peak = _peak
    if reset:
        _peak = _allocated
    return peak


def synchronize() -> None:
    """Nothing to do: a launch returns when the GPU is done."""


def available() -> tuple[bool, str]:
    try:
        init()
    except Exception as e:  # pragma: no cover - depends on the machine
        return False, str(e)
    return True, f"Metal, {_dev.name()}, heap {_heap_view.size / 2 ** 30:.1f} GB"


def _alloc(nbytes: int) -> int:
    need = max(-(-nbytes // _ALIGN) * _ALIGN, _ALIGN)
    for i, (off, size) in enumerate(_free):
        if size >= need:
            if size == need:
                del _free[i]
            else:
                _free[i] = [off + need, size - need]
            return off
    raise MemoryError(f"spectmc's Metal heap is full: {nbytes / 2 ** 20:.0f} MB asked, "
                      f"{sum(s for _, s in _free) / 2 ** 20:.0f} MB free in pieces (SPECTMC_METAL_HEAP_GB)")


def _release(off: int, nbytes: int) -> None:
    need = max(-(-nbytes // _ALIGN) * _ALIGN, _ALIGN)
    i = 0
    while i < len(_free) and _free[i][0] < off:
        i += 1
    _free.insert(i, [off, need])
    if i + 1 < len(_free) and _free[i][0] + _free[i][1] == _free[i + 1][0]:
        _free[i][1] += _free[i + 1][1]
        del _free[i + 1]
    if i > 0 and _free[i - 1][0] + _free[i - 1][1] == _free[i][0]:
        _free[i - 1][1] += _free[i][1]
        del _free[i]


# ---------------------------------------------------------------------------------------------------------------
# CUDA C++ -> Metal Shading Language
# ---------------------------------------------------------------------------------------------------------------
_PRELUDE = r"""
#include <metal_stdlib>
using namespace metal;
// ---- spectmc Metal backend: CUDA C++ as Metal Shading Language (see _engine/metal.py) ----------------------------
#define SPECTMC_METAL 1
#define SPECTMC_NO_PTX 1
typedef uint u32;
typedef ulong u64;
#define __device__
#define __forceinline__
#define make_uint2(x, y) uint2(x, y)
#define make_uint4(x, y, z, w) uint4(x, y, z, w)
#define __ldg(p) (*(p))
#define __umulhi(a, b) mulhi((uint)(a), (uint)(b))
#define __popc(x) ((int)popcount((uint)(x)))
#define __ffs(x) ((int)ctz((uint)(x)) + 1)
#define __activemask() (1u << (threadIdx.x & 31))
#define __shfl_sync(mask, value, lane) (value)
#define __syncthreads() threadgroup_barrier(mem_flags::mem_threadgroup)
#define fmaxf fmax
#define fminf fmin
#define fabsf fabs
#define floorf floor
#define ceilf ceil
#define rintf rint
#define sqrtf sqrt
#define rsqrtf rsqrt
#define expf exp
#define logf log
#define powf pow
#define sinf sin
#define cosf cos
#define tanf tan
#define atanf atan
#define asinf asin
#define acosf acos
#define atan2f atan2
#define sinhf sinh
#define asinhf asinh
#define fmodf fmod
#define __expf exp
#define __logf log
#define __cosf cos
#define __sinf sin
#define erff spectmc_erf
#define cbrtf spectmc_cbrt
#define __sincosf spectmc_sincos
#define sincosf spectmc_sincos

static inline void spectmc_sincos(float x, thread float* s, thread float* c) { float cc; *s = sincos(x, cc); *c = cc; }
static inline float spectmc_cbrt(float x) { float r = pow(fabs(x), 1.f / 3.f); return x < 0.f ? -r : r; }
// erf to single precision: its series below 0.5, Abramowitz and Stegun 7.1.26 above (absolute error 1.5e-7)
static inline float spectmc_erf(float x) {
    float a = fabs(x), r;
    if (a < 0.5f) {
        float q = a * a;
        r = a * 1.1283791671f * (1.f + q * (-1.f / 3.f + q * (1.f / 10.f + q * (-1.f / 42.f + q * (1.f / 216.f
            + q * (-1.f / 1320.f + q * (1.f / 9360.f)))))));
    } else {
        float t = 1.f / (1.f + 0.3275911f * a);
        r = 1.f - t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))))
            * exp(-a * a);
    }
    return x < 0.f ? -r : r;
}
static inline float spectmc_half_to_float(ushort h) { return (float)as_type<half>(h); }

// min / max of mixed integer types, as CUDA has them
template <class A, class B> static inline auto min(A a, B b) -> decltype(a + b) { return a < b ? a : b; }
template <class A, class B> static inline auto max(A a, B b) -> decltype(a + b) { return a > b ? a : b; }

static inline uint atomicAdd(device uint* p, uint v) {
    return atomic_fetch_add_explicit((device atomic_uint*)p, v, memory_order_relaxed);
}
static inline int atomicAdd(device int* p, int v) {
    return atomic_fetch_add_explicit((device atomic_int*)p, v, memory_order_relaxed);
}
static inline uint atomicOr(device uint* p, uint v) {
    return atomic_fetch_or_explicit((device atomic_uint*)p, v, memory_order_relaxed);
}
static inline float atomicAdd(device float* p, float v) {
    device atomic_uint* q = (device atomic_uint*)p;
    uint seen = atomic_load_explicit(q, memory_order_relaxed), want;
    do { want = as_type<uint>(as_type<float>(seen) + v);
    } while (!atomic_compare_exchange_weak_explicit(q, &seen, want, memory_order_relaxed, memory_order_relaxed));
    return as_type<float>(seen);
}
static inline float atomicAdd(threadgroup float* p, float v) {
    threadgroup atomic_uint* q = (threadgroup atomic_uint*)p;
    uint seen = atomic_load_explicit(q, memory_order_relaxed), want;
    do { want = as_type<uint>(as_type<float>(seen) + v);
    } while (!atomic_compare_exchange_weak_explicit(q, &seen, want, memory_order_relaxed, memory_order_relaxed));
    return as_type<float>(seen);
}
// A double as two floats: the value and the rounding error its additions left (metal.py keeps float64 device
// arrays this way). An addition is exact to the pair: the float that was there and the one added give their sum's
// rounding error exactly (Knuth's two-sum), which is added to the second float.
struct spectmc_f64 {
    float hi, lo;
    spectmc_f64() : hi(0.f), lo(0.f) {}
    spectmc_f64(float x) : hi(x), lo(0.f) {}
    spectmc_f64(int x) : hi((float)x), lo(0.f) {}
    void operator+=(float x) { float s = hi + x, bb = s - hi; lo += (hi - (s - bb)) + (x - bb); hi = s; }
};
static inline float operator/(spectmc_f64 a, int b) { return (a.hi + a.lo) / (float)b; }
static inline void atomicAdd(device spectmc_f64* p, spectmc_f64 v) {
    device atomic_uint* q = (device atomic_uint*)p;
    uint seen = atomic_load_explicit(q, memory_order_relaxed), want;
    float a, s;
    do { a = as_type<float>(seen); s = a + v.hi; want = as_type<uint>(s);
    } while (!atomic_compare_exchange_weak_explicit(q, &seen, want, memory_order_relaxed, memory_order_relaxed));
    a = as_type<float>(seen);
    float bb = s - a, err = (a - (s - bb)) + (v.hi - bb);
    atomicAdd((device float*)p + 1, err + v.lo);
}
// ---- the kernels, as the members of one struct -------------------------------------------------------------------
"""

_KERNEL = re.compile(r'extern\s+"C"\s+__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s*)?(\w+)\s*\(([^)]*)\)')
_OWN_SHARED = re.compile(r"(?<!extern )\b__shared__\s+(\w+)\s+(\w+)\s*(\[[^\]]+\])?\s*;")
_SCALARS = {"float": ("f", 4), "int": ("i", 4), "u32": ("I", 4), "u64": ("Q", 8), "unsigned int": ("I", 4)}
_POINTEE = r"unsigned\s+short|unsigned\s+char|float|double|int|u32|u64|char|void"

#: Pointers that are not into device memory: (the source's text, its translation). Out-parameters point to a
#: thread's own variables; a block's sums are in its shared memory. The translation fails if one is not found, so a
#: change of the source shows here and not as a wrong address space.
_LOCAL_POINTERS: list[tuple[str, str]] = [
    ("struct Ctx { Rng r; device float* sst;", "struct Ctx { Rng r; threadgroup float* sst;"),
    ("device float* st = C.sst + wi * N_STATS;", "threadgroup float* st = C.sst + wi * N_STATS;"),
    ("device float* s_hit", "thread float* s_hit"),
    ("float E, device float* mum)", "float E, thread float* mum)"),
    ("int snode, device const float* tot, float w,", "int snode, thread const float* tot, float w,"),
    ("float w, device const float* tot)", "float w, thread const float* tot)"),
]
#: Functions that are called with a pointer of either kind: (name, the pointer as translated, the other kind). They
#: are written out twice, once for each address space.
_EITHER_POINTER: list[tuple[str, str, str]] = [
    ("arf_deposit", "thread const float* tot", "device const float* tot"),
    ("arf_roulette", "thread const float* tot", "device const float* tot"),
    ("tab_pick", "device const float* a", "thread const float* a"),
]


class Translation:
    """Metal source and what a launch needs to know of each kernel."""

    def __init__(self, text: str, kernels: dict):
        self.text = text
        self.kernels = kernels   # name -> {"params": [(kind, ctype, name)], "sst": bool}


def _struct_members(source: str, name: str) -> list[tuple[str, str, str, bool]]:
    """(type, name, array suffix, is a pointer) of every member of ``struct name``, in order."""
    m = re.search(r"\bstruct\s+" + name + r"\s*\{(.*?)\n\};", source, re.S)
    if not m:
        raise RuntimeError(f"struct {name} not found in the kernel source")
    body = re.sub(r"//[^\n]*", "", m.group(1))
    out = []
    for decl in (d.strip() for d in body.split(";")):
        if not decl:
            continue
        d = re.match(r"((?:const\s+)?(?:unsigned\s+\w+|\w+))\s*(\*?)\s*(.+)$", decl, re.S)
        if not d:
            raise RuntimeError(f"struct {name}: cannot read the member '{decl}'")
        ctype, star, names = d.group(1), d.group(2), d.group(3)
        for n in (x.strip() for x in names.split(",")):
            a = re.match(r"(\w+)\s*((?:\[[^\]]+\])*)$", n)
            if not a:
                raise RuntimeError(f"struct {name}: cannot read the member '{decl}'")
            out.append((ctype, a.group(1), a.group(2), bool(star)))
    return out


def _raw_struct(source: str, name: str) -> str:
    """``struct name`` as the host sends it (offsets into the heap for pointers), and the member function that makes
    the kernel's struct of it."""
    members = _struct_members(source, name)
    raw = [f"struct spectmc_raw_{name} {{"]
    load = [f"void spectmc_load_{name}(thread {name}& P, constant spectmc_raw_{name}& R, device uchar* heap) {{"]
    for ctype, n, arr, ptr in members:
        if ptr and arr:
            raw.append(f"    ulong {n}{arr};")
            load.append(f"    for (int i = 0; i < (int)(sizeof(P.{n}) / sizeof(P.{n}[0])); ++i) "
                        f"P.{n}[i] = R.{n}[i] ? (device {ctype}*)(heap + R.{n}[i]) : nullptr;")
        elif ptr:
            raw.append(f"    ulong {n};")
            load.append(f"    P.{n} = R.{n} ? (device {ctype}*)(heap + R.{n}) : nullptr;")
        elif arr:
            raw.append(f"    {ctype} {n}{arr};")
            load.append(f"    for (int i = 0; i < (int)(sizeof(P.{n}) / sizeof(P.{n}[0])); ++i) P.{n}[i] = R.{n}[i];")
        else:
            raw.append(f"    {ctype} {n};")
            load.append(f"    P.{n} = R.{n};")
    return re.sub(r"\bdouble\b", "spectmc_f64", "\n".join(raw + ["};"] + load + ["}"]) + "\n")


def translate(source: str) -> Translation:
    """The CUDA C++ kernel source as Metal Shading Language (module docstring)."""
    structs = re.findall(r"\bstruct\s+(\w+)\s*\{", source)
    raw_structs = [s for s in ("Params", "TabParams") if s in structs]
    kernels: dict[str, dict] = {}
    found = list(_KERNEL.finditer(source))
    entries = []
    pieces = []
    last = 0
    for i, m in enumerate(found):
        name = m.group(1)
        end = found[i + 1].start() if i + 1 < len(found) else len(source)
        body = source[m.end():end]
        params = []
        for p in (q.strip() for q in m.group(2).split(",") if q.strip()):
            p = re.sub(r"\b__grid_constant__\b", "", p)
            ctype, pname = re.match(r"(.+?)\s*(\w+)$", p.strip()).groups()
            ctype = re.sub(r"\s+", " ", ctype.strip())
            base = re.sub(r"^const ", "", ctype)
            if ctype.endswith("*"):
                params.append(("ptr", ctype, pname))
            elif base in raw_structs:
                params.append(("struct", base, pname))
            elif base in _SCALARS:
                params.append(("scalar", base, pname))
            else:
                raise RuntimeError(f"kernel {name}: argument type '{ctype}' is not one the Metal backend passes")
        uses_sst = bool(re.search(r"extern\s+__shared__\s+float\s+sst\s*\[\s*\]\s*;", body))
        own = _OWN_SHARED.findall(body)
        kernels[name] = {"params": params, "sst": uses_sst}
        # the kernel as a member function
        sig = ", ".join(("const " + c if k == "struct" else c) + " " + n for k, c, n in params)
        body = re.sub(r"extern\s+__shared__\s+float\s+sst\s*\[\s*\]\s*;", "", body)
        for ctype, sname, arr in own:
            bind = (f"threadgroup {ctype}* {sname} = spectmc_sh_{name}_{sname};" if arr
                    else f"threadgroup {ctype}& {sname} = *spectmc_sh_{name}_{sname};")
            body = re.sub(r"(?<!extern )\b__shared__\s+" + ctype + r"\s+" + sname + r"\s*(\[[^\]]+\])?\s*;", bind, body,
                          count=1)
        pieces.append(source[last:m.start()])
        pieces.append("".join(f"threadgroup {c}* spectmc_sh_{name}_{s};\n" for c, s, _ in own))
        pieces.append(f"void {name}({sig})" + body)
        last = end
        # its entry point
        e = [f"struct spectmc_args_{name} {{"]
        for kind, ctype, pname in params:
            e.append(f"    {'spectmc_K::spectmc_raw_' + ctype if kind == 'struct' else 'ulong' if kind == 'ptr' else ctype}"
                     f" {pname};")
        e.append("};")
        e.append(f"kernel void spectmc_entry_{name}(device uchar* heap [[buffer(0)]], "
                 f"constant spectmc_args_{name}& a [[buffer(1)]], uint3 t [[thread_position_in_threadgroup]], "
                 f"uint3 b [[threadgroup_position_in_grid]], uint3 ts [[threads_per_threadgroup]], "
                 f"uint3 gs [[threadgroups_per_grid]]) {{")
        e.append("    spectmc_K K;\n    K.threadIdx = t; K.blockIdx = b; K.blockDim = ts; K.gridDim = gs;")
        if uses_sst:
            e.append(f"    threadgroup float sst[{SHARED_FLOATS}];\n    K.sst = sst;")
        else:
            e.append("    K.sst = nullptr;")
        for ctype, sname, arr in own:
            e.append(f"    threadgroup {ctype} spectmc_{sname}{arr or '[1]'};\n"
                     f"    K.spectmc_sh_{name}_{sname} = spectmc_{sname};")
        call = []
        for kind, ctype, pname in params:
            if kind == "struct":
                e.append(f"    spectmc_K::{ctype} {pname};\n    K.spectmc_load_{ctype}({pname}, a.{pname}, heap);")
                call.append(pname)
            elif kind == "ptr":
                call.append(f"(a.{pname} ? (device {ctype})(heap + a.{pname}) : nullptr)")
            else:
                call.append(f"a.{pname}")
        e.append(f"    K.{name}({', '.join(call)});\n}}")
        entries.append("\n".join(e))
    pieces.append(source[last:])
    text = "".join(pieces)

    text = re.sub(r"typedef\s+unsigned\s+int\s+u32\s*;", "", text)
    text = re.sub(r"typedef\s+unsigned\s+long\s+long\s+u64\s*;", "", text)
    text = re.sub(r"(\d)ull\b", r"\1ul", text)
    text = re.sub(r"\bdouble\b", "spectmc_f64", text)
    # references: to a thread's own variables
    types = "|".join(["float", "int", "u32", "u64", "bool", "uint2", "uint4", "spectmc_f64", *structs])
    text = re.sub(r"(?<![\w&])((?:const\s+)?(?:" + types + r"))\s*&\s*(?=[A-Za-z_])", r"thread \1& ", text)
    text = text.replace("thread threadgroup", "threadgroup")   # the shared scalars bound above
    # pointers: into device memory ...
    text = re.sub(r"(?<![\w])((?:(?:const|volatile)\s+)*(?:" + _POINTEE + r"|spectmc_f64))\s*\*", r"device \1*", text)
    text = text.replace("threadgroup device ", "threadgroup ")
    # ... except these
    for old, new in _LOCAL_POINTERS:
        if old not in text:
            raise RuntimeError(f"the Metal translation expects '{old}' in the kernel source (metal._LOCAL_POINTERS)")
        text = text.replace(old, new)
    for fname, have, other in _EITHER_POINTER:
        m = re.search(r"__device__[^;{}]*\b" + fname + r"\s*\(", text)
        if not m:
            continue   # a function of the other source file (table.cu)
        i = text.index("{", m.end())
        depth, j = 1, i + 1
        while depth:
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            j += 1
        copy = text[m.start():j]
        if have not in copy[:i - m.start()]:
            raise RuntimeError(f"the Metal translation expects '{have}' in {fname}'s arguments")
        text = text[:j] + "\n" + copy[:i - m.start()].replace(have, other) + copy[i - m.start():] + text[j:]
    members = ("struct spectmc_K {\nuint3 threadIdx, blockIdx, blockDim, gridDim;\nthreadgroup float* sst;\n" + text + "\n"
               + "".join(_raw_struct(source, s) for s in raw_structs) + "};\n")
    return Translation(_PRELUDE + members + "\n".join(entries) + "\n", kernels)


def compile_source(source: str, options: Sequence[str] = (), cache_dir: str | Path | None = None,
                   name: str = "kernel.cu") -> tuple[bytes, str]:
    """Translate CUDA C++ to Metal Shading Language. Returns (the CUDA source, 'metal'): ``Module`` compiles it (macOS
    keeps its own cache of compiled shaders)."""
    return source.encode(), "metal"


# ---------------------------------------------------------------------------------------------------------------
# Memory, modules, kernels
# ---------------------------------------------------------------------------------------------------------------
class DeviceArray:
    """A piece of the heap with a NumPy dtype and shape; ``ptr`` is its offset. A float64 array is kept as pairs of
    floats (module docstring) and read back as float64."""

    def __init__(self, shape, dtype=np.float32, data: np.ndarray | None = None):
        init()
        self.shape = tuple(int(s) for s in (np.shape(data) if data is not None else np.atleast_1d(shape)))
        self.dtype = np.dtype(data.dtype if data is not None else dtype)
        self.nbytes = int(np.prod(self.shape, dtype=np.int64)) * self.dtype.itemsize
        self.ptr = _alloc(self.nbytes)
        global _allocated, _peak
        _allocated += self.nbytes
        _peak = max(_peak, _allocated)
        if data is not None:
            self.upload(data)
        else:
            self.zero()

    def _bytes(self) -> np.ndarray:
        return _heap_view[self.ptr:self.ptr + self.nbytes]

    @classmethod
    def from_numpy(cls, a: np.ndarray) -> "DeviceArray":
        return cls(None, data=np.ascontiguousarray(a))

    def upload(self, a: np.ndarray) -> None:
        a = np.ascontiguousarray(a, dtype=self.dtype)
        if a.nbytes != self.nbytes:
            raise ValueError("size mismatch")
        if self.dtype == np.float64:
            pair = np.empty((a.size, 2), np.float32)
            pair[:, 0] = a.reshape(-1)
            pair[:, 1] = a.reshape(-1) - pair[:, 0].astype(np.float64)
            a = pair
        self._bytes()[:] = a.reshape(-1).view(np.uint8)

    def zero(self) -> None:
        self._bytes()[:] = 0

    def numpy(self) -> np.ndarray:
        if self.dtype == np.float64:
            pair = self._bytes().view(np.float32).reshape(-1, 2).astype(np.float64)
            return (pair[:, 0] + pair[:, 1]).reshape(self.shape)
        return self._bytes().view(self.dtype).reshape(self.shape).copy()

    def free(self) -> None:
        if self.ptr:
            global _allocated
            _release(self.ptr, self.nbytes)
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
        Metal = _metal()
        self.translation = translate(image.decode())
        opts = Metal.MTLCompileOptions.alloc().init()
        lib, err = _dev.newLibraryWithSource_options_error_(self.translation.text, opts, None)
        if lib is None:
            raise RuntimeError("Metal could not compile the kernels:\n" + str(err.localizedDescription())[-6000:])
        self._lib = lib
        self._funcs: dict[str, Kernel] = {}

    def function(self, name: str) -> "Kernel":
        if name not in self._funcs:
            if name not in self.translation.kernels:
                raise RuntimeError(f"no kernel {name} in the module")
            f = self._lib.newFunctionWithName_(f"spectmc_entry_{name}")
            pso, err = _dev.newComputePipelineStateWithFunction_error_(f, None)
            if pso is None:
                raise RuntimeError(f"Metal could not build the pipeline of {name}: {err.localizedDescription()}")
            self._funcs[name] = Kernel(pso, name, self.translation.kernels[name])
        return self._funcs[name]


class Kernel:
    def __init__(self, pso, name: str, info: dict):
        self.pso = pso
        self.name = name
        self.info = info

    #: CUDA's registers and local memory per thread: not a thing here
    num_regs = 0
    local_bytes = 0

    def max_blocks_per_sm(self, block: int, shared: int = 0) -> int:
        """Blocks per "multiprocessor" the engine gives a launch."""
        return 8

    def _pack(self, args: Sequence[Any]) -> bytes:
        params = self.info["params"]
        if len(args) != len(params):
            raise TypeError(f"{self.name} takes {len(params)} arguments, {len(args)} given")
        out = bytearray()
        for (kind, ctype, _), a in zip(params, args):
            if kind == "struct":
                data, align = bytes(a), 8
            elif kind == "ptr":
                data, align = struct.pack("<Q", int(a.ptr if isinstance(a, DeviceArray) else getattr(a, "value", a))), 8
            else:
                fmt, align = _SCALARS[ctype]
                v = getattr(a, "value", a)
                data = struct.pack("<" + fmt, float(v) if fmt == "f" else int(v))
            out += b"\0" * (-len(out) % align)
            out += data
        out += b"\0" * (-len(out) % 8)
        return bytes(out) or b"\0" * 8

    def __call__(self, grid: int | tuple, block: int | tuple, args: Sequence[Any], shared: int = 0) -> None:
        """Run over the grid; returns when the GPU is done. ``args``: ctypes objects or DeviceArrays."""
        Metal = _metal()
        g = grid if isinstance(grid, int) else int(np.prod(grid))
        b = block if isinstance(block, int) else int(np.prod(block))
        if shared > SHARED_FLOATS * 4:
            raise RuntimeError(f"{self.name} asks for {shared} bytes of shared memory: the Metal backend has "
                               f"{SHARED_FLOATS * 4}")
        if b > self.pso.maxTotalThreadsPerThreadgroup():
            raise RuntimeError(f"{self.name}: blocks of {b} threads, Metal allows "
                               f"{self.pso.maxTotalThreadsPerThreadgroup()} for this kernel")
        data = self._pack(args)
        abuf = _dev.newBufferWithBytes_length_options_(data, len(data), Metal.MTLResourceStorageModeShared)
        cb = _queue.commandBuffer()
        enc = cb.computeCommandEncoder()
        enc.setComputePipelineState_(self.pso)
        enc.setBuffer_offset_atIndex_(_heap, 0, 0)
        enc.setBuffer_offset_atIndex_(abuf, 0, 1)
        enc.dispatchThreadgroups_threadsPerThreadgroup_(Metal.MTLSizeMake(int(g), 1, 1), Metal.MTLSizeMake(int(b), 1, 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if cb.status() != Metal.MTLCommandBufferStatusCompleted:
            err = cb.error()
            raise RuntimeError(f"Metal did not finish {self.name}: {err.localizedDescription() if err else cb.status()}")
