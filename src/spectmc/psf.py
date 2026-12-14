"""The camera's response to a point in air at any distance: the kernels of an analytic system matrix.

An analytic SPECT projector convolves each plane of the object with the camera's response at that plane's distance
from the collimator (PyTomography's ``SPECTKernelPSFTransform``). ``psf_kernels`` gives those kernels from the same
camera as ``Simulator.project``, simulated rather than modelled: a point of the source in air at each distance, its
photons scored from the camera's response table (geometric response, septal penetration, scatter and lead x-rays in
the collimator, the crystal, backscatter, energy and intrinsic resolution), every line of the source counted in each
window. A kernel is in counts per decay of the source's first nuclide, in the detector bins around the point's own bin.

    kernels = spectmc.psf_kernels(camera, "Lu-177", windows=[(187.2, 228.8)])     # one kernel function per window
    psf = SPECTKernelPSFTransform(kernels[0])                                     # PyTomography

One simulation gives every window's kernels at all the distances asked for (seconds); each window's are kept on disk
(``spectmc.cache_dir()/psf``).
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from . import decay
from .cache import cache_dir
from .camera import Camera, digest

__all__ = ["PSFKernels", "psf_kernels"]

AIR = 0.0012  # g/cm3
VERSION = 1


class _Run:
    """The simulation behind one source's kernels in a set of windows, shared by their kernel functions."""

    def __init__(self, camera: Camera, source: decay.Source, windows, histories: float, seed: int):
        from .simulator import _window_list

        self.camera, self.source, self.windows = camera, source, _window_list(windows)
        self.histories, self.seed = float(histories), int(seed)
        self.seconds = 0.0

    def _path(self, w: int, distances, pixel_mm: float, shape) -> object:
        key = digest(repr(self.camera), self.source.lines.energy_keV, self.source.lines.yield_per_decay,
                     self.windows[w], np.round(distances, 4), round(pixel_mm, 6), tuple(shape), self.histories,
                     self.seed, VERSION)
        return cache_dir() / "psf" / f"{self.source.first}_{key}.npy"

    def kernels(self, w: int, distances, pixel_size, shape) -> np.ndarray:
        distances = np.asarray(distances, np.float64).ravel()
        pr, pz = (float(v) for v in pixel_size)
        if abs(pr - pz) > 0.005 * pr:
            raise NotImplementedError(f"the kernels need square detector bins, got {pr} x {pz} mm")
        k_r, k_z = (int(v) for v in shape)
        if k_r % 2 == 0 or k_z % 2 == 0:
            raise ValueError(f"a kernel's shape must be odd, got {shape}")
        paths = [self._path(i, distances, pr, (k_r, k_z)) for i in range(len(self.windows))]
        if not paths[w].is_file():
            for path, k in zip(paths, self._simulate(distances, pr, k_r, k_z)):
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, k)
        return np.load(paths[w])

    def _simulate(self, distances, pixel_mm: float, k_r: int, k_z: int) -> np.ndarray:
        """[window, distance, k_r, k_z]: a point in air at each distance, one view each."""
        import time

        from .simulator import Simulator

        n = max(k_r, k_z) + 1
        n += n % 2
        air = np.full((n, n, n), AIR, np.float32)
        t0 = time.perf_counter()
        sim = Simulator(self.camera, [self.source], self.windows, angles_deg=np.zeros(distances.size),
                        radii_mm=np.maximum(distances, 0.5 * pixel_mm), density=air, voxel_mm=pixel_mm,
                        seed=self.seed)
        try:
            # (-pixel/2, 0, +pixel/2) projects onto the centre of bin (n/2, n/2) of a view at angle 0, R in front of it
            p = sim.project_point((-0.5 * pixel_mm, 0.0, 0.5 * pixel_mm), self.histories)    # [window, view, n, n]
        finally:
            sim.close()
        self.seconds += time.perf_counter() - t0
        c = n // 2
        return np.ascontiguousarray(p[:, :, c - k_r // 2:c + k_r // 2 + 1, c - k_z // 2:c + k_z // 2 + 1], np.float32)


class PSFKernels:
    """A kernel function, ``kernels(distances, pixel_size, shape)`` -> [n_distances, k_r, k_z] (float32): the
    response at each plane distance (mm from the collimator's face) in bins of ``pixel_size`` (r, z) mm, centred on
    element (k_r // 2, k_z // 2); r along the detector's rows, z along the axis of rotation.

    Attributes:
        source: the source's name.
        window: (lower, upper) keV.
        front_cover: 0, since the distances are from the collimator's face.
        centring: the depth behind the face from which a collimator's kernel grows in proportion to the distance
            (hole length, gap, cover and half the crystal), for PyTomography's grid of distances.
    """

    def __init__(self, run: _Run, w: int):
        self._run, self._w = run, int(w)
        self.source, self.window = run.source.name, run.windows[self._w]
        cam = run.camera
        self.front_cover = 0.0
        self.centring = float(cam.collimator.hole_length_mm + cam.gap_mm + cam.cover_mm + 0.5 * cam.crystal_mm)

    def __call__(self, distances, pixel_size, shape) -> np.ndarray:
        return self._run.kernels(self._w, distances, pixel_size, shape)

    @property
    def seconds(self) -> float:
        """Seconds of simulation so far (shared by the kernel functions of one call)."""
        return self._run.seconds

    def __repr__(self) -> str:
        return f"PSFKernels({self.source}, window {self.window} keV)"


def _only(source: decay.Source, lines_keV: Sequence[float], tolerance_keV: float = 0.05) -> decay.Source:
    """``source`` with only its photon lines at ``lines_keV``, at their yields per decay of its first nuclide."""
    e = source.lines.energy_keV
    keep = np.zeros(e.size, bool)
    for line in lines_keV:
        hit = np.abs(e - float(line)) <= tolerance_keV
        if not hit.any():
            raise ValueError(f"{source.name} has no photon line at {float(line):g} keV")
        keep |= hit
    name = f"{source.name}, {', '.join(f'{float(v):g}' for v in lines_keV)} keV only"
    return decay.Source(name, source.first, source.activity, source.left_out,
                        decay.Lines(e[keep], source.lines.yield_per_decay[keep]))


def psf_kernels(camera: Camera, source: str, windows: Sequence[tuple[float, float]],
                lines: Sequence[float] | None = None, histories: float = 2e7, seed: int = 0) -> list[PSFKernels]:
    """The camera's response to a point of ``source`` in air, at any distance: one kernel function per window.

    Args:
        camera: the camera.
        source: one source's name, e.g. ``"Lu-177"`` or ``"Bi-213 + daughters"`` (``spectmc.source``).
        windows: [(lower, upper), ...] keV.
        lines: only these photon lines of the source (keV, each within 0.05 keV of one of its lines), e.g. its
            photopeak, at their photons per decay; None for every line. A model whose scatter comes from energy
            windows wants the photopeak's line alone: the windows' estimate holds what the other lines add.
        histories: photons simulated per distance.
        seed: of the random numbers.

    Returns:
        [PSFKernels, ...], one per window, in the order of ``windows``.
    """
    src = decay.source(source)
    if lines is not None:
        src = _only(src, lines)
    run = _Run(camera, src, windows, histories, seed)
    return [PSFKernels(run, w) for w in range(len(run.windows))]
