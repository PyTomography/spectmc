"""The kernels on the CPU: the same CUDA C++ source, compiled by the system's C++ compiler and run on every core.

For machines without an NVIDIA GPU (Apple Silicon among them). The module has the interface of :mod:`nvrtc`
(``compile_source``, ``Module``, ``Kernel``, ``DeviceArray`` and the device queries), so the engine does not know which
one it runs on; :mod:`device` chooses.

How the CUDA source runs unchanged:

* A header put in front of it (``_PRELUDE``) gives the few CUDA things the kernels use a meaning in C++: the function
  qualifiers, ``uint2`` / ``uint4``, ``atomicAdd``, the fast-math intrinsics, ``__ldg``, ``threadIdx`` and its
  relatives (thread-local), ``__shared__`` (thread-local: one block runs on one OS thread at a time) and
  ``__syncthreads``.
* A launch of ``grid`` blocks of ``block`` threads is run as ``grid x block`` blocks of one thread, spread over the
  cores. A thread's flat index ``blockIdx.x * blockDim.x + threadIdx.x`` and the stride ``gridDim.x * blockDim.x``,
  which is all most kernels use them for, are the same either way, and with one thread per block ``__syncthreads`` is
  nothing and the warp is one lane.
* A kernel whose threads share memory they declare themselves (a ``__shared__`` variable that is not ``extern``;
  ``k_arf_unc``) needs its block: there the threads of a block are run as fibers on one OS thread, each until its next
  ``__syncthreads``, in turn, which is what the barrier means.

A device array is host memory, so a "device pointer" is an address in this process. Kernels are compiled at first use
into a shared library, cached in ``<cache>/kernels`` (keyed by source, flags, compiler and machine).

Environment: ``SPECTMC_CXX`` (or ``CXX``) names the compiler; ``SPECTMC_CPU_THREADS`` the number of threads (default:
every core).
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_allocated = 0  # bytes held by DeviceArrays
_peak = 0

#: Floats of ``extern __shared__`` memory a block can ask for (MAX_WIN x N_STATS of mc.cu).
SHARED_FLOATS = 1024

_PRELUDE = r"""
// ---- spectmc CPU backend: CUDA C++ as C++ (see _engine/cpu.py) ---------------------------------------------------
#ifndef _XOPEN_SOURCE
#define _XOPEN_SOURCE 700
#endif
#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE 1
#endif
#ifndef _GNU_SOURCE
#define _GNU_SOURCE 1
#endif
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#include <sys/mman.h>
#if !defined(__aarch64__)
#include <ucontext.h>
#endif

#define SPECTMC_CPU 1
#define SPECTMC_NO_PTX 1
#define __device__ static inline
#define __forceinline__ __attribute__((always_inline))
#define __global__
#define __launch_bounds__(...)
#define __grid_constant__
#define __shared__ thread_local

struct uint2 { unsigned int x, y; };
struct uint4 { unsigned int x, y, z, w; };
static inline uint2 make_uint2(unsigned int x, unsigned int y) { return uint2{x, y}; }
static inline uint4 make_uint4(unsigned int x, unsigned int y, unsigned int z, unsigned int w) { return uint4{x, y, z, w}; }

struct spectmc_dim { unsigned int x, y, z; };
struct spectmc_fiber;
struct spectmc_state {
    spectmc_dim thread_idx, block_idx, block_dim, grid_dim;
    spectmc_fiber* fiber;       // the fiber running now; null when a block has one thread
};
static thread_local spectmc_state spectmc_tls;
#define threadIdx (spectmc_tls.thread_idx)
#define blockIdx (spectmc_tls.block_idx)
#define blockDim (spectmc_tls.block_dim)
#define gridDim (spectmc_tls.grid_dim)

// min / max of mixed integer types, as CUDA has them
template <class A, class B> static inline auto min(A a, B b) -> decltype(a + b) { return a < b ? a : b; }
template <class A, class B> static inline auto max(A a, B b) -> decltype(a + b) { return a > b ? a : b; }

static inline void spectmc_sincosf(float x, float* s, float* c) { *s = sinf(x); *c = cosf(x); }
#define __sincosf spectmc_sincosf
#define sincosf spectmc_sincosf
#define __expf expf
#define __logf logf
#define __cosf cosf
#define __sinf sinf
#define rsqrtf(x) (1.0f / sqrtf(x))
#define __ldg(p) (*(p))
#define __umulhi(a, b) ((unsigned int)(((unsigned long long)(a) * (unsigned long long)(b)) >> 32))
#define __popc(x) __builtin_popcount(x)
#define __ffs(x) __builtin_ffs(x)
// A warp of one lane: the thread that runs now
#define __activemask() (1u << (spectmc_tls.thread_idx.x & 31))
#define __shfl_sync(mask, value, lane) (value)

// IEEE half precision to single, exactly (what PTX's cvt.f32.f16 does)
static inline float spectmc_half_to_float(unsigned short h) {
    unsigned int sign = (unsigned int)(h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu, bits;
    if (e == 0) {
        if (m == 0) bits = sign;
        else {
            int shift = __builtin_clz(m) - 21;                 // normalise a subnormal
            m = (m << shift) & 0x3ffu;
            bits = sign | ((unsigned int)(113 - shift) << 23) | (m << 13);
        }
    } else if (e == 31) bits = sign | 0x7f800000u | (m << 13);
    else bits = sign | ((e + 112u) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static inline unsigned int atomicOr(unsigned int* p, unsigned int v) { return __atomic_fetch_or(p, v, __ATOMIC_RELAXED); }
static inline unsigned int atomicAdd(unsigned int* p, unsigned int v) { return __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
static inline int atomicAdd(int* p, int v) { return __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
static inline float atomicAdd(float* p, float v) {
    unsigned int* q = (unsigned int*)p;
    unsigned int seen = __atomic_load_n(q, __ATOMIC_RELAXED), want;
    float f;
    do { std::memcpy(&f, &seen, 4); f += v; std::memcpy(&want, &f, 4);
    } while (!__atomic_compare_exchange_n(q, &seen, want, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
    std::memcpy(&f, &seen, 4);
    return f;
}
static inline double atomicAdd(double* p, double v) {
    unsigned long long* q = (unsigned long long*)p;
    unsigned long long seen = __atomic_load_n(q, __ATOMIC_RELAXED), want;
    double f;
    do { std::memcpy(&f, &seen, 8); f += v; std::memcpy(&want, &f, 8);
    } while (!__atomic_compare_exchange_n(q, &seen, want, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
    std::memcpy(&f, &seen, 8);
    return f;
}

// ---- fibers: the threads of a block that shares memory, each run until its next __syncthreads ----------------------
#if defined(__aarch64__)
// Saves the callee-saved registers on the stack, stores the stack pointer in *from and continues on the stack `to`.
extern "C" void spectmc_switch(void** from, void* to) asm("spectmc_switch_impl");
asm(R"(
    .text
    .p2align 2
spectmc_switch_impl:
    sub sp, sp, #160
    stp x19, x20, [sp, #0]
    stp x21, x22, [sp, #16]
    stp x23, x24, [sp, #32]
    stp x25, x26, [sp, #48]
    stp x27, x28, [sp, #64]
    stp x29, x30, [sp, #80]
    stp d8, d9, [sp, #96]
    stp d10, d11, [sp, #112]
    stp d12, d13, [sp, #128]
    stp d14, d15, [sp, #144]
    mov x9, sp
    str x9, [x0]
    mov sp, x1
    ldp x19, x20, [sp, #0]
    ldp x21, x22, [sp, #16]
    ldp x23, x24, [sp, #32]
    ldp x25, x26, [sp, #48]
    ldp x27, x28, [sp, #64]
    ldp x29, x30, [sp, #80]
    ldp d8, d9, [sp, #96]
    ldp d10, d11, [sp, #112]
    ldp d12, d13, [sp, #128]
    ldp d14, d15, [sp, #144]
    add sp, sp, #160
    ret
)");
struct spectmc_fiber { void* sp; bool done; };
static thread_local void* spectmc_sched_sp;
static inline void spectmc_to_fiber(spectmc_fiber* f) { spectmc_switch(&spectmc_sched_sp, f->sp); }
static inline void spectmc_to_sched(spectmc_fiber* f) { spectmc_switch(&f->sp, spectmc_sched_sp); }
static inline void spectmc_fiber_init(spectmc_fiber* f, char* stack, size_t size, void (*entry)()) {
    void** top = (void**)(((uintptr_t)(stack + size)) & ~(uintptr_t)15) - 20;     // the 160 bytes spectmc_switch pops
    std::memset(top, 0, 160);
    top[11] = (void*)entry;                                                       // x30: where `ret` goes
    f->sp = top;
    f->done = false;
}
#else
struct spectmc_fiber { ucontext_t ctx; bool done; };
static thread_local ucontext_t spectmc_sched_ctx;
static inline void spectmc_to_fiber(spectmc_fiber* f) { swapcontext(&spectmc_sched_ctx, &f->ctx); }
static inline void spectmc_to_sched(spectmc_fiber* f) { swapcontext(&f->ctx, &spectmc_sched_ctx); }
static inline void spectmc_fiber_init(spectmc_fiber* f, char* stack, size_t size, void (*entry)()) {
    getcontext(&f->ctx);
    f->ctx.uc_stack.ss_sp = stack;
    f->ctx.uc_stack.ss_size = size;
    f->ctx.uc_link = nullptr;
    makecontext(&f->ctx, entry, 0);
    f->done = false;
}
#endif

static inline void __syncthreads() {
    spectmc_fiber* f = spectmc_tls.fiber;
    if (f) spectmc_to_sched(f);
}

typedef void (*spectmc_body)(void** args);
static thread_local spectmc_body spectmc_fiber_body;
static thread_local void** spectmc_fiber_args;
static void spectmc_fiber_entry() {
    spectmc_fiber_body(spectmc_fiber_args);
    spectmc_fiber* f = spectmc_tls.fiber;
    f->done = true;
    for (;;) spectmc_to_sched(f);
}

#define SPECTMC_FIBER_STACK ((size_t)512 << 10)

// Runs the kernel `body` over the grid. shares: its threads share memory within a block (fibers), else the launch is
// run as grid x block blocks of one thread. Returns 0, or 1 if the fibers' stacks could not be allocated.
static int spectmc_launch(spectmc_body body, void** args, unsigned int grid, unsigned int block, int shares,
                          int n_threads) {
    const unsigned long long n_blocks = shares ? (unsigned long long)grid : (unsigned long long)grid * block;
    const unsigned int dim = shares ? block : 1u;
    if (n_blocks == 0) return 0;
    if (n_threads < 1) n_threads = 1;
    if ((unsigned long long)n_threads > n_blocks) n_threads = (int)n_blocks;
    const unsigned long long chunk = max(1ull, n_blocks / ((unsigned long long)n_threads * 16ull));
    std::atomic<unsigned long long> next{0};
    std::atomic<int> failed{0};
    auto work = [&]() {
        spectmc_state& S = spectmc_tls;
        S.block_dim = spectmc_dim{dim, 1u, 1u};
        S.grid_dim = spectmc_dim{(unsigned int)n_blocks, 1u, 1u};
        S.thread_idx = spectmc_dim{0u, 0u, 0u};
        S.fiber = nullptr;
        char* stacks = nullptr;
        std::vector<spectmc_fiber> fibers;
        if (shares) {
            stacks = (char*)mmap(nullptr, SPECTMC_FIBER_STACK * dim, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            if (stacks == (char*)MAP_FAILED) { failed.store(1); return; }
            fibers.resize(dim);
            spectmc_fiber_body = body;
            spectmc_fiber_args = args;
        }
        for (;;) {
            unsigned long long b0 = next.fetch_add(chunk);
            if (b0 >= n_blocks) break;
            unsigned long long b1 = min(b0 + chunk, n_blocks);
            for (unsigned long long b = b0; b < b1; ++b) {
                S.block_idx = spectmc_dim{(unsigned int)b, 0u, 0u};
                if (!shares) { body(args); continue; }
                for (unsigned int t = 0; t < dim; ++t)
                    spectmc_fiber_init(&fibers[t], stacks + SPECTMC_FIBER_STACK * t, SPECTMC_FIBER_STACK, spectmc_fiber_entry);
                for (unsigned int alive = dim; alive;)
                    for (unsigned int t = 0; t < dim; ++t) {
                        if (fibers[t].done) continue;
                        S.thread_idx.x = t;
                        S.fiber = &fibers[t];
                        spectmc_to_fiber(&fibers[t]);
                        if (fibers[t].done) --alive;
                    }
                S.fiber = nullptr;
                S.thread_idx.x = 0;
            }
        }
        if (stacks) munmap(stacks, SPECTMC_FIBER_STACK * dim);
    };
    if (n_threads == 1) {
        work();
    } else {
        std::vector<std::thread> pool;
        pool.reserve(n_threads - 1);
        for (int i = 1; i < n_threads; ++i) pool.emplace_back(work);
        work();
        for (auto& t : pool) t.join();
    }
    return failed.load();
}
// ---- the kernels ----------------------------------------------------------------------------------------------
"""

_KERNEL = re.compile(r'extern\s+"C"\s+__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s*)?(\w+)\s*\(([^)]*)\)')
_OWN_SHARED = re.compile(r"(?<!extern )\b__shared__\b")


def _launchers(source: str) -> str:
    """The definition of ``extern __shared__`` memory and, for every kernel of ``source``, a function that unpacks
    CUDA's argument list (one pointer to each argument's value) and runs it over the grid."""
    out = [f"\nthread_local float sst[{SHARED_FLOATS}];\n"]
    found = list(_KERNEL.finditer(source))
    for i, m in enumerate(found):
        name, params = m.group(1), m.group(2)
        body = source[m.end():found[i + 1].start() if i + 1 < len(found) else len(source)]
        shares = int(bool(_OWN_SHARED.search(body)))
        args = []
        for j, p in enumerate(q.strip() for q in params.split(",") if q.strip()):
            # "const float* tp" -> "const float*"; "u64 h0" -> "u64"; "const Params P" -> "const Params"
            ctype = re.sub(r"\s*\w+$", "", re.sub(r"\b__grid_constant__\b", "", p).strip()).strip()
            args.append(f"*({ctype}*)a[{j}]")
        out.append(f"static void spectmc_body_{name}(void** a) {{ {name}({', '.join(args)}); }}\n"
                   f'extern "C" int spectmc_launch_{name}(void** a, unsigned int grid, unsigned int block, int n_threads) '
                   f"{{ return spectmc_launch(spectmc_body_{name}, a, grid, block, {shares}, n_threads); }}\n")
    return "".join(out)


def _compiler() -> str:
    for name in (os.environ.get("SPECTMC_CXX"), os.environ.get("CXX"), "c++", "clang++", "g++"):
        if name and shutil.which(name):
            return shutil.which(name)
    raise RuntimeError("spectmc's CPU backend needs a C++ compiler (clang or gcc): none of c++, clang++ or g++ was "
                       "found. On macOS: xcode-select --install. Or name one in SPECTMC_CXX.")


def _compiler_version(cxx: str) -> str:
    try:
        return subprocess.run([cxx, "--version"], capture_output=True, text=True, timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "?"


def n_threads() -> int:
    """Threads a launch runs on: ``SPECTMC_CPU_THREADS``, or every core."""
    return max(1, int(os.environ.get("SPECTMC_CPU_THREADS", 0)) or (os.cpu_count() or 1))


# ---------------------------------------------------------------------------------------------------------------
# The device queries of nvrtc
# ---------------------------------------------------------------------------------------------------------------
def init(device: int | None = None) -> None:
    """Nothing to do: there is no context."""


def compute_capability() -> tuple[int, int]:
    return 0, 0


def multiprocessors() -> int:
    """The engine sizes its launches from this (so many blocks per multiprocessor): the threads a launch runs on."""
    return n_threads()


def mem_info() -> tuple[int, int]:
    """(free, total) bytes of host memory; free is the total less what the engine's arrays hold."""
    try:
        total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, AttributeError):
        total = 8 << 30
    return max(total - _allocated, 0), total


def allocated_bytes() -> int:
    """Memory the engine's arrays hold now."""
    return _allocated


def peak_bytes(reset: bool = False) -> int:
    """The most memory the engine's arrays held at once (since the last reset)."""
    global _peak
    peak = _peak
    if reset:
        _peak = _allocated
    return peak


def synchronize() -> None:
    """Nothing to do: a launch returns when it is done."""


def available() -> tuple[bool, str]:
    try:
        cxx = _compiler()
    except RuntimeError as e:
        return False, str(e)
    return True, f"CPU, {n_threads()} threads, {platform.machine()}, {_compiler_version(cxx).splitlines()[0]}"


# ---------------------------------------------------------------------------------------------------------------
# Compilation
# ---------------------------------------------------------------------------------------------------------------
def _flags(options: Sequence[str]) -> list[str]:
    flags = ["-O3", "-std=c++17", "-fPIC", "-shared", "-pthread", "-fno-strict-aliasing", "-fno-math-errno", "-w"]
    if "--use_fast_math" in options:
        # NVRTC's fast math, without the assumption that nothing is infinite or NaN
        flags += ["-ffast-math", "-fno-finite-math-only"]
    if platform.machine() in ("x86_64", "AMD64"):
        flags += ["-march=native"]
    return flags


def compile_source(source: str, options: Sequence[str] = (), cache_dir: str | Path | None = None,
                   name: str = "kernel.cu") -> tuple[bytes, str]:
    """Compile CUDA C++ to a shared library for this machine. Returns (its path, encoded; 'lib')."""
    cxx = _compiler()
    flags = _flags(options)
    text = _PRELUDE + source + _launchers(source)
    key = hashlib.sha256("\0".join([text, *flags, _compiler_version(cxx), platform.machine()]).encode()).hexdigest()[:24]
    if cache_dir:
        cache = Path(cache_dir)
    else:
        from ..cache import cache_dir as root

        cache = root() / "kernels"
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    lib = cache / f"{key}{suffix}"
    if not lib.is_file():
        cache.mkdir(parents=True, exist_ok=True)
        cpp = cache / f"{key}.cpp"
        cpp.write_text(text)
        tmp = cache / f"{key}.{os.getpid()}.tmp{suffix}"
        res = subprocess.run([cxx, *flags, str(cpp), "-o", str(tmp)], capture_output=True, text=True)
        if res.returncode != 0:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"{cxx} could not compile {name} for the CPU backend ({cpp}):\n{res.stderr[-4000:]}")
        tmp.replace(lib)
        cpp.unlink(missing_ok=True)
    return str(lib).encode(), "lib"


# ---------------------------------------------------------------------------------------------------------------
# Memory, modules, kernels
# ---------------------------------------------------------------------------------------------------------------
class DeviceArray:
    """Host memory with a NumPy dtype and shape; ``ptr`` is its address."""

    def __init__(self, shape, dtype=np.float32, data: np.ndarray | None = None):
        self.shape = tuple(int(s) for s in (np.shape(data) if data is not None else np.atleast_1d(shape)))
        self.dtype = np.dtype(data.dtype if data is not None else dtype)
        self.nbytes = int(np.prod(self.shape, dtype=np.int64)) * self.dtype.itemsize
        self._a = np.zeros(max(self.nbytes, 1), np.uint8)
        self.ptr = int(self._a.ctypes.data)
        global _allocated, _peak
        _allocated += self.nbytes
        _peak = max(_peak, _allocated)
        if data is not None:
            self.upload(data)

    @classmethod
    def from_numpy(cls, a: np.ndarray) -> "DeviceArray":
        return cls(None, data=np.ascontiguousarray(a))

    def upload(self, a: np.ndarray) -> None:
        a = np.ascontiguousarray(a, dtype=self.dtype)
        if a.nbytes != self.nbytes:
            raise ValueError("size mismatch")
        self._a[:self.nbytes] = a.reshape(-1).view(np.uint8)

    def zero(self) -> None:
        self._a[:] = 0

    def numpy(self) -> np.ndarray:
        return self._a[:self.nbytes].view(self.dtype).reshape(self.shape).copy()

    def free(self) -> None:
        if self.ptr:
            global _allocated
            self.ptr = 0
            self._a = None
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
        self._lib = ctypes.CDLL(image.decode())
        self._funcs: dict[str, Kernel] = {}

    def function(self, name: str) -> "Kernel":
        if name not in self._funcs:
            try:
                f = getattr(self._lib, f"spectmc_launch_{name}")
            except AttributeError:
                raise RuntimeError(f"no kernel {name} in the module") from None
            f.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_int]
            f.restype = ctypes.c_int
            self._funcs[name] = Kernel(f, name)
        return self._funcs[name]


class Kernel:
    def __init__(self, func, name: str):
        self.func = func
        self.name = name

    #: CUDA's registers and local memory per thread: not a thing here
    num_regs = 0
    local_bytes = 0

    def max_blocks_per_sm(self, block: int, shared: int = 0) -> int:
        """Blocks per "multiprocessor" (a thread here) the engine gives a launch."""
        return 8

    def __call__(self, grid: int | tuple, block: int | tuple, args: Sequence[Any], shared: int = 0) -> None:
        """Run over the grid; returns when done. ``args``: ctypes objects or DeviceArrays (passed as pointers)."""
        g = grid if isinstance(grid, int) else int(np.prod(grid))
        b = block if isinstance(block, int) else int(np.prod(block))
        if shared > SHARED_FLOATS * 4:
            raise RuntimeError(f"{self.name} asks for {shared} bytes of shared memory: the CPU backend has "
                               f"{SHARED_FLOATS * 4}")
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
        if self.func(ptrs, int(g), int(b), n_threads()) != 0:
            raise RuntimeError(f"{self.name}: could not allocate the stacks of its threads")
