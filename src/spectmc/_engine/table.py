"""Tabulated camera response of the Monte Carlo: a photon reaching the camera is scored from a table instead of
being transported through the collimator and the crystal.

The table is ARF(phi, theta, E, dx, dy), a probability: pencil beams of energy E are aimed at the camera at polar
angle theta and azimuth phi, and where their events end up (dx, dy) is histogrammed. One table per energy window, all
windows generated in the same pass. Any photon reaching the camera later reads its response from the table.

THE TABLE (one per energy window, all generated in one pass)
    T[phi][theta][E][bx][by] = the probability that a photon of energy E, reaching the collimator face at polar angle
    theta (from the detector normal) and azimuth phi (from a flat normal of the hexagonal hole lattice), is detected
    in the window with its event's centroid in offset bin (bx, by). Its sum over the offset bins is the window's
    sensitivity for that direction and energy. Everything the camera does is in it, because the table is made by the
    camera transport itself (``mc.cu``'s ``camera()``: holes, septal penetration, scatter and K x-rays in the lead,
    cover, crystal, the backscatter compartment, energy and intrinsic resolution): pencil beams, one histogram per
    (phi, theta, E), every window at once (``k_tab_gen`` in ``table.cu``; the histogram is ``mc.cu``'s own).

BINNING (``TableConfig``; ``make_grid``)
    phi     The lattice's symmetry (rotations by 60 degrees and mirrors: 12 operations) folds every azimuth into
            0..30 degrees; a mirrored azimuth reads the same kernel with its y axis reversed. The engine draws a
            random lattice offset per photon, so the response does not depend on where the photon enters. 24 cells
            of 1.25 degrees.
    theta   Scaled to the collimator (``theta_edges_for``): 36 cells up to the angle at which its holes stop
            passing photons geometrically (corner to corner: SY-LEHR 3.0, SY-ME 4.8, SY-HE 4.4 degrees) and as fine
            to 1.5 times it, then cells growing to 1 degree, 1 to 30, 2 to 60, 2.5 to 80, 5 to 90: about 110 cells.
            High-energy photons cross the septa at any angle. (The first version had 0.25 degree cells to 6
            degrees for every collimator: 79 cells, tuned on SY-HE at 218 and 440 keV.)
    E       Nodes every 0.35 sigma of the energy resolution from the cut-off energy to 3.5 sigma above the highest
            window (where a full-energy deposit moves across window edges), then steps growing to 2 % of the energy
            up to the highest line; every strong line of the chain is a node exactly (unscattered photons arrive at
            exactly these energies). About 200 nodes.
    dx, dy  20 x 20 asinh-spaced bins (1 mm wide at the centre, each ring about 1.9 times the one inside it, out to
            40 cm; farther events in the edge bins). The ORIGIN is where the photon's straight line crosses the
            middle of the crystal, and the x axis is the photon's azimuth: the narrow peak of photons that cross the
            collimator without a collision (through a hole or through the septa) is then at the centre for every
            angle, on the finest bins, and does not move between neighbouring angles. (Measured from the entry point
            the peak would sit 6 cm away at 40 degrees, on coarse bins, and interpolating between two angles would
            give two peaks.) Beyond ``theta_cap_deg`` the origin stays that far from the entry point.

    phi and theta are CELLS: at generation a node's photons are spread over its cell (theta uniform in cos theta,
    ``phi_substeps`` azimuths), so a node holds the cell's average, and the run interpolates linearly between the
    cells' centres. A sharp feature narrower than a cell (the arms of the septal-penetration star are 1 to 4 degrees
    wide in phi) is then smoothed over the cell with its integral kept, where a table of point values would catch or
    miss its top. E is point nodes (the lines must be exact), interpolated linearly.

AT RUN TIME (``k_fd_table``; ``Settings.camera_model = "table"``)
    A photon reaching the face inside the collimator's extent takes the multilinear interpolation of the eight
    nodes around its (E, theta, phi). Its weight x the window's interpolated sensitivity is what it adds to the
    window: no randomness of the camera is left in a window's total. Where it lands:
      "sampled"        one offset bin drawn from the interpolated kernel (a node by its weight, then a bin),
                       a position inside it; a heavy response gets several positions (``table_deposit_factor``).
      "expected_node"  (the engine's default) every offset bin of one node drawn by
                       its weight.
      "expected"       every offset bin of the interpolated kernel (8 x bins reads per photon and window).
    Inside its offset bin the position follows the kernel's local slope: along each axis the density is taken
    exponential in the bins' asinh coordinate, falling as the bin's two neighbours say. (Spread evenly over the
    bin, the kernel's wings, which fall by a factor of several per bin, came out in steps: up to 20 % off at the
    1e-3 level of a 218 keV point source's profile.)
    Positions outside the crystal are lost, as the transported photon is.

WHAT THE TABLE CANNOT DO
    It is made with a laterally infinite camera, so a photon near the crystal's edge is given the response of one in
    the middle: events that would have left the crystal or the backscatter compartment sideways before depositing
    are kept if their centroid is inside. The engine's statistics by class (geometric, penetration, collimator
    scatter, x-ray) and its energy spectra are not available in table mode.

CACHE
    ``<cache>/camera-tables/<camera>/<windows>_<key>/`` (``spectmc.cache``): ``meta.json`` (grids, windows,
    generation time, size) and one ``.npy`` per window. A table is specified by the crystal, the collimator and the
    energy windows: ``<camera>`` names the collimator and the crystal, ``<windows>`` the windows
    (``196.2-239.8+396.0-484.0keV``), so one camera's tables sit together and can be found, reused and deleted by
    name; another window set is another table, generated when it is first asked for. The table itself is in the
    hole lattice's own frame: a collimator whose lattice is turned in the camera needs no other table for that,
    the run turns the photon's azimuth by ``CameraModel.hex_angle_deg`` before it looks the table up. The key
    holds everything the table depends on: the camera (collimator, cover, crystal, backscatter, energy and
    intrinsic resolution, x-ray switches), the materials' interaction tables, the windows, the energy range and
    nodes, the binning, the photons per node and the generating code.

    On disk a table is its GPU bytes, uncompressed float32 (about 0.5 GB per window with the default binning),
    read memory-mapped: loading costs no host memory beyond the file cache. ``list_tables`` says what is there and
    how large, ``delete_table`` removes one.
"""
from __future__ import annotations

import ctypes
import dataclasses
import datetime
import hashlib
import itertools
import json
import logging
import math
import os
import shutil
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import device as nvrtc
from .physics import HexLattice

log = logging.getLogger(__name__)

TABLE_VERSION = 3  # 2: K-edge node pairs; 3: polar cells scaled to the collimator's acceptance (any isotope)
EDGE_GAP_KEV = 0.05  # a K edge of the camera's materials gets a node this far below and above it
MAX_WIN = 32
FWHM_TO_SIGMA = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
SCORING = {"sampled": 0, "expected_node": 1, "expected": 2}
Progress = Callable[[float, str], None]

_u64, _i, _f = ctypes.c_uint64, ctypes.c_int32, ctypes.c_float


class TabParams(ctypes.Structure):
    """Mirror of ``struct TabParams`` in table.cu (checked against the kernel's sizeof at load)."""

    _fields_ = [("tab", _u64 * MAX_WIN), ("row", _u64 * MAX_WIN), ("tot", _u64), ("e", _u64), ("th", _u64),
                ("ph", _u64), ("n_e", _i), ("n_th", _i), ("n_ph", _i), ("nb", _i),
                ("s0", _f), ("A", _f), ("zref", _f), ("tan_cap", _f), ("al", _f), ("rr", _f), ("w_dep", _f),
                ("max_samples", _i), ("mode", _i), ("pad", _i)]


def theta_edges_for(acceptance_deg: float, cells_per_acceptance: int = 36) -> tuple[float, ...]:
    """The polar-angle cells for a collimator whose holes stop passing photons geometrically at ``acceptance_deg``
    (corner to corner, ``physics.acceptance_deg``): ``cells_per_acceptance`` equal cells up to it and as fine to 1.5
    times it, then cells growing by a fifth each up to 1 degree, 1 degree to 30, 2 to 60, 2.5 to 80, 5 to 90.

    Why scaled to the collimator: a node holds its cell's average and the run interpolates linearly between cell
    centres; where the response is curved (the geometric acceptance runs out over the last third of the angle) the
    average of a cell is above the value at its centre. With the fixed 0.25 degree cells first tuned for the Ac-225
    high-energy collimator, a Lu-177 point source on the medium-energy collimator came out 0.3 to 0.5 % high (7 %
    high between 4 and 5 degrees, where 3 % of its counts are) and Tc-99m on LEHR 0.4 %; with these cells within
    0.1 % (docs/MC_SCATTER.md)."""
    acc = float(acceptance_deg)
    if not 0.2 < acc < 45.0:
        raise ValueError(f"Collimator acceptance angle {acc:g} degrees out of range")
    step = acc / int(cells_per_acceptance)
    n_fine = int(math.ceil(1.5 * cells_per_acceptance))
    edges = [k * step for k in range(n_fine + 1)]
    while step * 1.2 < 1.0 and edges[-1] + step * 1.2 < 29.0:
        step *= 1.2
        edges.append(edges[-1] + step)
    for limit, width in ((30.0, 1.0), (60.0, 2.0), (80.0, 2.5), (90.0, 5.0)):
        while edges[-1] + width <= limit + 1e-9:
            edges.append(edges[-1] + width)
        if limit - edges[-1] > 0.3 * width:  # a last, narrower cell up to the limit
            edges.append(limit)
        else:
            edges[-1] = limit
    return tuple(round(float(e), 6) for e in edges)


@dataclass(frozen=True)
class TableConfig:
    """The table's binning and how it is generated (module docstring)."""

    offset_bins: int = 20  # per axis
    offset_s0_cm: float = 0.15  # the asinh bins' linear scale: the central bins are about 0.67 x this wide
    offset_max_cm: float = 40.0  # the outer edge; events farther out go in the edge bins
    phi_cells: int = 24  # over the lattice's 30 degrees
    phi_substeps: int = 4  # azimuths per phi cell at generation
    #: polar-angle cell edges; None = ``theta_edges_for`` the camera's collimator (``resolve``)
    theta_edges_deg: tuple[float, ...] | None = None
    theta_cells_per_acceptance: int = 36
    theta_cap_deg: float = 75.0  # beyond it the kernel's origin stays zref tan(cap) from the entry point
    energy_step_sigma: float = 0.35  # node spacing up to 3.5 sigma above the highest window
    energy_step_growth: float = 1.1  # above it each step is at most this times the last ...
    energy_step_fraction: float = 0.02  # ... and at most this fraction of the energy
    photons_per_node: int = 1 << 19  # pencil-beam photons per (phi, theta, E)
    roulette: float = 1e-4  # Russian roulette weight of the generating photons (their starting weight is 1)
    seed: int = 20261112

    def __post_init__(self) -> None:
        e = self.theta_edges_deg
        if e is not None and (len(e) < 3 or e[0] != 0.0 or any(b <= a for a, b in itertools.pairwise(e))
                              or e[-1] > 90.0):
            raise ValueError("theta_edges_deg must rise from 0 to at most 90 degrees")
        if self.offset_bins < 2 or self.offset_bins % 2 or self.phi_cells < 1 or self.phi_substeps < 1:
            raise ValueError("offset_bins must be even and at least 2; phi_cells and phi_substeps at least 1")
        if self.photons_per_node % self.phi_substeps or self.photons_per_node >= 1 << 24:
            raise ValueError("photons_per_node must be a multiple of phi_substeps and below 2^24 per azimuth")

    def resolve(self, camera) -> "TableConfig":
        """This binning with the polar-angle cells of ``camera``'s collimator filled in (``theta_edges_for``)."""
        if self.theta_edges_deg is not None:
            return self
        from .physics import acceptance_deg

        return dataclasses.replace(self, theta_edges_deg=theta_edges_for(
            acceptance_deg(camera.hole_cm, camera.length_cm), self.theta_cells_per_acceptance))

    @property
    def asinh_A(self) -> float:
        return math.asinh(self.offset_max_cm / self.offset_s0_cm)

    def offset_edges_cm(self) -> np.ndarray:
        """The offset bins' edges along one axis (cm), as ``mc.cu``'s histogram and ``table.cu``'s positions."""
        a = np.linspace(-1.0, 1.0, self.offset_bins + 1)
        return self.offset_s0_cm * np.sinh(a * self.asinh_A)

    def offset_bin(self, s_cm) -> np.ndarray:
        """The bin of an offset (cm) along one axis."""
        a = np.arcsinh(np.asarray(s_cm, float) / self.offset_s0_cm) / self.asinh_A
        return np.clip(np.floor((a + 1.0) * 0.5 * self.offset_bins).astype(int), 0, self.offset_bins - 1)


@dataclass(frozen=True)
class Grid:
    energy_keV: np.ndarray  # [n_e] nodes
    theta_edges_deg: np.ndarray  # [n_th + 1]
    theta_deg: np.ndarray  # [n_th] cell centres (the mean angle of an isotropic flux in the cell)
    phi_edges_deg: np.ndarray  # [n_ph + 1], 0 .. 30
    phi_deg: np.ndarray  # [n_ph] cell centres

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.phi_deg.size, self.theta_deg.size, self.energy_keV.size

    @property
    def nodes(self) -> int:
        return int(np.prod(self.shape))


def energy_nodes(e_lo: float, e_hi: float, fwhm: Callable[[Any], Any], window_top_keV: float, cfg: TableConfig,
                 lines_keV: Sequence[float] = (), edges_keV: Sequence[float] = ()) -> np.ndarray:
    """Energy nodes from ``e_lo`` to ``e_hi``: every ``energy_step_sigma`` x sigma(E) up to 3.5 sigma above
    ``window_top_keV``, then steps growing by ``energy_step_growth`` up to ``energy_step_fraction`` x E; each of
    ``lines_keV`` inside the range is a node exactly (the nearest node moves onto it, or one is added); each of
    ``edges_keV`` (the K edges of the camera's materials: lead 88.0 keV, iodine 33.2 keV) gets a node
    ``EDGE_GAP_KEV`` below and above it, so the response's step there (photoabsorption jumps, K x-rays start) is
    not smeared over an energy step by the linear interpolation between nodes."""
    if not e_hi > e_lo:
        raise ValueError("The table's energy range is empty")

    def sigma(e: float) -> float:
        return max(float(fwhm(e)) * FWHM_TO_SIGMA, 0.25)

    fine_top = float(window_top_keV) + 3.5 * sigma(float(window_top_keV))
    e = [float(e_lo)]
    step = cfg.energy_step_sigma * sigma(e[0])
    while e[-1] < e_hi:
        fine = cfg.energy_step_sigma * sigma(e[-1])
        step = fine if e[-1] <= fine_top else min(step * cfg.energy_step_growth,
                                                  max(fine, cfg.energy_step_fraction * e[-1]))
        e.append(e[-1] + step)
    e[-1] = float(e_hi)
    if len(e) > 2 and e[-1] - e[-2] < 0.3 * (e[-2] - e[-3]):  # no sliver before the last node
        del e[-2]
    nodes = np.array(e)
    fixed = np.zeros(nodes.size, bool)  # the range's ends and the lines already placed do not move
    fixed[[0, -1]] = True
    for line in sorted({round(float(v), 4) for v in lines_keV}):
        if not nodes[0] < line < nodes[-1]:
            continue
        k = int(np.argmin(np.where(fixed, np.inf, np.abs(nodes - line))))
        spacing = nodes[min(k + 1, nodes.size - 1)] - nodes[max(k - 1, 0)]
        if not fixed[k] and abs(nodes[k] - line) < 0.2 * spacing:
            nodes[k] = line
            fixed[k] = True
        else:
            nodes, fixed = np.append(nodes, line), np.append(fixed, True)
        order = np.argsort(nodes)
        nodes, fixed = nodes[order], fixed[order]
    for edge in sorted({round(float(v), 4) for v in edges_keV}):
        if not nodes[0] + 2 * EDGE_GAP_KEV < edge < nodes[-1] - 2 * EDGE_GAP_KEV:
            continue
        near = np.abs(nodes - edge) < 2 * EDGE_GAP_KEV  # a node on the edge itself is on neither side: replaced
        keep = ~near | fixed
        nodes, fixed = nodes[keep], fixed[keep]
        add = [v for v in (edge - EDGE_GAP_KEV, edge + EDGE_GAP_KEV) if np.min(np.abs(nodes - v)) > 1e-3]
        nodes, fixed = np.append(nodes, add), np.append(fixed, [True] * len(add))
        order = np.argsort(nodes)
        nodes, fixed = nodes[order], fixed[order]
    nodes = np.round(nodes, 4)
    return nodes[np.append(True, np.diff(nodes) > 1e-3)]


def camera_edges(engine) -> list[float]:
    """The K edges (keV) of the elements of the camera's materials that emit K x-rays in the engine."""
    names = set(engine.camera.materials())
    return sorted({round(float(x.k_edge_keV), 4) for name, m in zip(engine.material_names, engine.materials)
                   if name in names for x in m.xrays})


def make_grid(cfg: TableConfig, e_lo: float, e_hi: float, fwhm: Callable[[Any], Any], window_top_keV: float,
              lines_keV: Sequence[float] = (), edges_keV: Sequence[float] = ()) -> Grid:
    if cfg.theta_edges_deg is None:
        raise ValueError("The table's polar cells are not set: TableConfig.resolve(camera) fills them in")
    te = np.asarray(cfg.theta_edges_deg, float)
    a, b = np.deg2rad(te[:-1]), np.deg2rad(te[1:])
    # the mean polar angle of an isotropic flux inside the cell (density sin theta)
    centre = ((np.sin(b) - b * np.cos(b)) - (np.sin(a) - a * np.cos(a))) / (np.cos(a) - np.cos(b))
    pe = np.linspace(0.0, 30.0, cfg.phi_cells + 1)
    return Grid(energy_keV=energy_nodes(e_lo, e_hi, fwhm, window_top_keV, cfg, lines_keV, edges_keV),
                theta_edges_deg=te,
                theta_deg=np.rad2deg(centre), phi_edges_deg=pe, phi_deg=0.5 * (pe[:-1] + pe[1:]))


def table_bytes(cfg: TableConfig, grid: Grid, n_windows: int = 1) -> int:
    """GPU bytes of ``n_windows`` tables on ``grid`` (the offsets, their row sums and the sensitivities)."""
    nb = cfg.offset_bins
    return int(grid.nodes * n_windows * 4 * (nb * nb + nb + 1))


def reference_depth_cm(camera) -> float:
    """From the collimator face to the plane the offsets are measured in: the middle of the crystal."""
    return float(camera.length_cm + camera.gap_cm + camera.cover_cm + 0.5 * camera.crystal_cm)


def fold_azimuth(phi_lattice_deg) -> tuple[np.ndarray, np.ndarray]:
    """An azimuth from a flat normal of the lattice, folded into 0..30 degrees; True where the fold mirrors y."""
    f1 = np.mod(np.asarray(phi_lattice_deg, float), 60.0)
    mirror = f1 > 30.0
    return np.where(mirror, 60.0 - f1, f1), mirror


def _bracket(grid: np.ndarray, x) -> tuple[np.ndarray, np.ndarray]:
    """``arf_bracket`` of mc.cu: the node below x (clamped to the grid) and the fraction toward the next."""
    x = np.asarray(x, float)
    if grid.size < 2:
        return np.zeros(x.shape, int), np.zeros(x.shape)
    i = np.clip(np.searchsorted(grid, x, side="right") - 1, 0, grid.size - 2)
    return i, np.clip((x - grid[i]) / (grid[i + 1] - grid[i]), 0.0, 1.0)


# ---------------------------------------------------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class CameraTable:
    """The tables of one camera and window set: host arrays (memory-mapped when read from the cache) and, after
    ``upload``, their copies on the GPU."""

    key: str
    config: TableConfig
    windows: list[tuple[float, float]]
    grid: Grid
    zref_cm: float
    tab: list[np.ndarray]  # per window [n_ph, n_th, n_e, nb * nb] float32: probability per incident photon
    rows: list[np.ndarray]  # per window [n_ph, n_th, n_e, nb]: summed over by
    total: np.ndarray  # [n_ph, n_th, n_e, n_win]: summed over the offsets
    meta: dict = field(default_factory=dict)  # generation time, photons, size, what it is for
    path: Path | None = None
    dev: dict = field(default_factory=dict)

    @property
    def nbytes(self) -> int:
        return int(sum(a.nbytes for a in (*self.tab, *self.rows, self.total)))

    @property
    def energy_range_keV(self) -> tuple[float, float]:
        return float(self.grid.energy_keV[0]), float(self.grid.energy_keV[-1])

    def subset(self, windows: Sequence[tuple[float, float]]) -> CameraTable:
        """The same table for some of its windows, in the order given: each window's response is made on its own
        (the generation tallies every window of a photon at once), so a run's table serves each of its images (the
        joint's {218, 440} keV table the 218 and 440 keV images alone). The arrays are shared, not copied; the key
        stays the table's (its folder in the cache)."""
        idx = []
        for lo, hi in windows:
            w = (float(lo), float(hi))
            same = [i for i, (a, b) in enumerate(self.windows) if abs(a - w[0]) < 1e-3 and abs(b - w[1]) < 1e-3]
            if not same:
                raise ValueError(f"The camera table has no {w[0]:g}-{w[1]:g} keV window (it has {self.windows})")
            idx.append(same[0])
        return CameraTable(key=self.key, config=self.config, windows=[self.windows[i] for i in idx], grid=self.grid,
                           zref_cm=self.zref_cm, tab=[self.tab[i] for i in idx], rows=[self.rows[i] for i in idx],
                           total=np.ascontiguousarray(self.total[..., idx]),
                           meta={**self.meta, "windows_of_the_table": [list(w) for w in self.windows]},
                           path=self.path)

    # -- GPU -----------------------------------------------------------------------------------------------------
    def upload(self) -> None:
        if self.dev:
            return
        up = nvrtc.DeviceArray.from_numpy
        g = self.grid
        self.dev = {"tab": [up(np.ascontiguousarray(a, np.float32)) for a in self.tab],
                    "row": [up(np.ascontiguousarray(a, np.float32)) for a in self.rows],
                    "tot": up(np.ascontiguousarray(self.total, np.float32)),
                    "e": up(g.energy_keV.astype(np.float32)), "th": up(g.theta_deg.astype(np.float32)),
                    "ph": up(g.phi_deg.astype(np.float32))}

    def free(self) -> None:
        for a in self.dev.values():
            for b in a if isinstance(a, list) else [a]:
                b.free()
        self.dev = {}

    def params(self, lattice_angle_deg: float, roulette: float, deposit_weight: float, max_samples: int,
               scoring: str = "sampled") -> TabParams:
        """The kernel's view of the uploaded table, and how a run scores from it (``engine.Settings.table_*``)."""
        if scoring not in SCORING:
            raise ValueError(f"table scoring must be one of {sorted(SCORING)}, got {scoring!r}")
        self.upload()
        d, g, c = self.dev, self.grid, self.config
        q = TabParams()
        for k in range(len(self.windows)):
            q.tab[k], q.row[k] = d["tab"][k].ptr, d["row"][k].ptr
        q.tot, q.e, q.th, q.ph = d["tot"].ptr, d["e"].ptr, d["th"].ptr, d["ph"].ptr
        q.n_ph, q.n_th, q.n_e = g.shape
        q.nb, q.s0, q.A = c.offset_bins, c.offset_s0_cm, c.asinh_A
        q.zref, q.tan_cap = self.zref_cm, math.tan(math.radians(c.theta_cap_deg))
        q.al = math.radians(lattice_angle_deg)
        q.rr, q.w_dep, q.max_samples = float(roulette), float(deposit_weight), max(1, int(max_samples))
        q.mode = SCORING[scoring]
        return q

    # -- host reference of the kernel's lookup ---------------------------------------------------------------------
    def _corners(self, e_keV, theta_deg, phi_lattice_deg):
        e, th, ph = np.broadcast_arrays(*(np.asarray(v, float) for v in (e_keV, theta_deg, phi_lattice_deg)))
        folded, mirror = fold_azimuth(ph)
        (ie, fe), (it, ft), (ip, fp) = (_bracket(self.grid.energy_keV, e), _bracket(self.grid.theta_deg, th),
                                        _bracket(self.grid.phi_deg, folded))
        n_ph, n_th, n_e = self.grid.shape
        for q in range(8):
            a, b, d = q >> 2, (q >> 1) & 1, q & 1
            w = (fp if a else 1 - fp) * (ft if b else 1 - ft) * (fe if d else 1 - fe)
            yield (np.minimum(ip + a, n_ph - 1), np.minimum(it + b, n_th - 1), np.minimum(ie + d, n_e - 1)), w
        yield mirror, None

    def sensitivity(self, e_keV, theta_deg, phi_lattice_deg) -> np.ndarray:
        """The window sensitivities [..., n_win] at (E, theta, azimuth from a flat normal): what a photon of unit
        weight adds to each window (before the crystal's edge), interpolated as the kernel does."""
        out = 0.0
        for idx, w in self._corners(e_keV, theta_deg, phi_lattice_deg):
            if w is not None:
                out = out + w[..., None] * self.total[idx]
        return np.asarray(out)

    def kernel(self, window: int, e_keV: float, theta_deg: float, phi_lattice_deg: float) -> np.ndarray:
        """The interpolated offset kernel [bx, by] of one window at one (E, theta, phi), in the photon's own frame
        (x along its azimuth; the fold's mirror applied)."""
        nb = self.config.offset_bins
        out = np.zeros((nb, nb))
        mirror = False
        for idx, w in self._corners(e_keV, theta_deg, phi_lattice_deg):
            if w is None:
                mirror = bool(idx)
            elif float(w) > 0:
                out += float(w) * np.asarray(self.tab[window][tuple(int(i) for i in idx)], float).reshape(nb, nb)
        return out[:, ::-1] if mirror else out

    # -- cache ---------------------------------------------------------------------------------------------------
    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for k, (t, r) in enumerate(zip(self.tab, self.rows, strict=True)):
            if not (folder / f"window_{k}.npy").exists():  # generation writes these in place
                np.save(folder / f"window_{k}.npy", np.asarray(t, np.float32))
            np.save(folder / f"rows_{k}.npy", np.asarray(r, np.float32))
        np.save(folder / "total.npy", np.asarray(self.total, np.float32))
        g = self.grid
        meta = {"version": TABLE_VERSION, "key": self.key, "config": asdict(self.config),
                "windows_keV": [list(w) for w in self.windows], "zref_cm": self.zref_cm,
                "energy_keV": g.energy_keV.tolist(), "theta_edges_deg": g.theta_edges_deg.tolist(),
                "theta_deg": g.theta_deg.tolist(), "phi_edges_deg": g.phi_edges_deg.tolist(),
                "phi_deg": g.phi_deg.tolist(), "bytes": self.nbytes, **self.meta}
        (folder / "meta.json").write_text(json.dumps(meta, indent=1))

    @classmethod
    def load(cls, folder: Path, mmap: bool = True) -> CameraTable:
        meta = json.loads((folder / "meta.json").read_text())
        if meta.get("version") != TABLE_VERSION:
            raise ValueError(f"table version {meta.get('version')} is not {TABLE_VERSION}")
        cfgd = {k: tuple(v) if isinstance(v, list) else v for k, v in meta["config"].items()}
        grid = Grid(*(np.asarray(meta[k], float) for k in ("energy_keV", "theta_edges_deg", "theta_deg",
                                                           "phi_edges_deg", "phi_deg")))
        n = len(meta["windows_keV"])
        mode = "r" if mmap else None
        own = {k: v for k, v in meta.items() if k in ("seconds", "photons", "created", "label", "histories_per_s", "camera")}
        return cls(key=meta["key"], config=TableConfig(**cfgd), windows=[tuple(w) for w in meta["windows_keV"]],
                   grid=grid, zref_cm=float(meta["zref_cm"]),
                   tab=[np.load(folder / f"window_{k}.npy", mmap_mode=mode) for k in range(n)],
                   rows=[np.load(folder / f"rows_{k}.npy", mmap_mode=mode) for k in range(n)],
                   total=np.load(folder / "total.npy"), meta=own, path=folder)


# ---------------------------------------------------------------------------------------------------------------
# Kernels, cache
# ---------------------------------------------------------------------------------------------------------------
_MODULE: nvrtc.Module | None = None


def table_source() -> str:
    return (Path(__file__).parent / "table.cu").read_text()


def get_module() -> nvrtc.Module:
    """mc.cu and table.cu compiled as one unit (cached on disk), loaded once per process."""
    global _MODULE
    if _MODULE is None:
        from .engine import Params, kernel_source

        image, _ = nvrtc.compile_source(kernel_source() + "\n" + table_source(), ["--use_fast_math", "-lineinfo"],
                                        name="mc_table.cu")
        mod = nvrtc.Module(image)
        out = nvrtc.DeviceArray(2, np.int32)
        mod.function("k_tab_sizeof")(1, 1, [out])
        sizes = [int(v) for v in out.numpy()]
        out.free()
        if sizes != [ctypes.sizeof(TabParams), ctypes.sizeof(Params)]:
            raise RuntimeError(f"Table kernel layout mismatch: kernel {sizes}, host "
                               f"{[ctypes.sizeof(TabParams), ctypes.sizeof(Params)]}")
        _MODULE = mod
    return _MODULE


_TABLE_DIR: Path | None = None


def set_cache_dir(folder: str | Path | None) -> None:
    """Keep the tables in ``folder`` for this process (None: back to the library's cache folder)."""
    global _TABLE_DIR
    _TABLE_DIR = Path(folder) if folder else None


def cache_dir(override: str | Path | None = None) -> Path:
    """Where the tables are kept: ``override``, else ``set_cache_dir``'s folder, else ``<cache>/camera-tables``
    (``spectmc.cache.cache_dir``)."""
    if override:
        return Path(override)
    if _TABLE_DIR is not None:
        return _TABLE_DIR
    from ..cache import cache_dir as root

    return root() / "camera-tables"


def camera_name(collimator: str, crystal_material: str, crystal_mm: float) -> str:
    """The folder name of a camera's tables: its collimator's code and its crystal, e.g. ``SY-HE_nai-9.5mm``."""
    return _slug(f"{collimator}_{crystal_material}-{float(crystal_mm):.1f}mm")


def windows_name(windows: Sequence[tuple[float, float]]) -> str:
    """The energy windows as a folder name: ``196.2-239.8+396.0-484.0keV``; more than three as their number and span."""
    w = [(float(lo), float(hi)) for lo, hi in windows]
    if len(w) > 3:
        return f"{len(w)}windows_{min(lo for lo, _ in w):.0f}-{max(hi for _, hi in w):.0f}keV"
    return "+".join(f"{lo:.1f}-{hi:.1f}" for lo, hi in w) + "keV"


def _key_of(folder: Path) -> str:
    """The table key in a folder's name (``<windows>_<key>``, ``<key>``, either with ``.tmp-<pid>``)."""
    return folder.name.split(".tmp-")[0].rsplit("_", 1)[-1]


def _slug(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(text)).strip("._") or "camera"


def _table_folders(root: Path) -> list[Path]:
    """Every table folder under the cache: <camera>/<key>, and <key> directly (tables made before cameras had
    their own folder)."""
    if not root.is_dir():
        return []
    found = []
    for first in sorted(f for f in root.iterdir() if f.is_dir()):
        if (first / "meta.json").is_file() or ".tmp-" in first.name:
            found.append(first)
        else:
            found += sorted(f for f in first.iterdir() if f.is_dir())
    return found


def disk_bytes(folder: Path) -> int:
    """Bytes of a table's folder on disk."""
    return int(sum(f.stat().st_size for f in Path(folder).iterdir() if f.is_file()))


def list_tables(cache: str | Path | None = None) -> list[dict]:
    """Every table set in the cache, newest first: its key and folder, the bytes on disk (and on the GPU when
    loaded: the same), the windows, the energy range and node counts, when it was generated and how long that took,
    and what it is for (``label``). Folders without a readable ``meta.json`` (a generation that was interrupted)
    are listed with ``complete`` False so they can be deleted."""
    out = []
    root = cache_dir(cache)
    for folder in _table_folders(root):
        entry = {"key": _key_of(folder), "folder": folder, "disk_bytes": disk_bytes(folder), "complete": False,
                 "camera": folder.parent.name if folder.parent != root else ""}
        try:
            meta = json.loads((folder / "meta.json").read_text())
            entry.update(complete=".tmp-" not in folder.name and meta.get("version") == TABLE_VERSION,
                         gpu_bytes=int(meta.get("bytes", 0)), windows_keV=[tuple(w) for w in meta["windows_keV"]],
                         energy_range_keV=(meta["energy_keV"][0], meta["energy_keV"][-1]),
                         nodes=(len(meta["phi_deg"]), len(meta["theta_deg"]), len(meta["energy_keV"])),
                         offset_bins=int(meta["config"]["offset_bins"]), created=meta.get("created", ""),
                         seconds=meta.get("seconds"), photons=meta.get("photons"), label=meta.get("label") or {})
        except (OSError, ValueError, KeyError):
            pass
        out.append(entry)
    return sorted(out, key=lambda e: str(e.get("created", "")), reverse=True)


def delete_table(key: str, cache: str | Path | None = None) -> int:
    """Remove the table set ``key`` (and what an interrupted generation of it left) from the cache; the bytes
    freed. A table in use keeps working: its arrays are already on the GPU."""
    freed = 0
    root = cache_dir(cache)
    if not key or any(c in key for c in "/\\."):
        return 0
    for folder in _table_folders(root):
        if _key_of(folder) == key:
            freed += disk_bytes(folder)
            shutil.rmtree(folder)
            if folder.parent != root and not any(folder.parent.iterdir()):
                folder.parent.rmdir()  # the camera's last table: its folder goes too
    return freed


def _generation_source() -> str:
    """The code a table's content depends on: mc.cu without its run-time table code, table.cu without its own."""
    from .engine import kernel_source

    def cut(src: str, begin: str, end: str) -> str:
        a, b = src.find(begin), src.find(end)
        return src[:a] + src[b:] if 0 <= a < b else src

    return (cut(kernel_source(), "// ARF-RUNTIME-BEGIN", "// ARF-RUNTIME-END")
            + cut(table_source(), "// TABLE-RUNTIME-BEGIN", "// TABLE-RUNTIME-END"))


def cache_key(camera, settings, material_names: Sequence[str], tables, e_lo: float, e_hi: float,
              lines_keV: Sequence[float], cfg: TableConfig) -> str:
    """Everything the tables depend on, from host data only (no GPU): the camera without its matrix and crystal
    size (the tables are for a laterally infinite camera), the windows, the energy range and line nodes, the
    binning and photons per node, the physics switches, the camera materials' interaction tables and the generating
    code."""
    cam = {k: v for k, v in asdict(camera).items()
           if k not in ("pixel_cm", "n_r", "n_z", "half_u_cm", "half_v_cm", "collimator_extent", "hex_angle_deg")}
    if camera.energy_resolution is not None:  # a tabulated one by a digest of its values
        cam["energy_resolution"] = camera.energy_resolution.key()
    mats = [n for n in material_names if n in camera.materials()]
    h = hashlib.sha256()
    h.update(json.dumps({"version": TABLE_VERSION, "config": asdict(cfg), "camera": cam,
                         "windows": [[round(float(a), 4), round(float(b), 4)] for a, b in settings.windows],
                         "e": [round(float(e_lo), 4), round(float(e_hi), 4)],
                         "lines": sorted(round(float(v), 4) for v in lines_keV),
                         "edges": sorted(round(float(x.k_edge_keV), 4) for n in mats
                                         for x in _material(tables, material_names, n)),
                         "pair": bool(settings.pair_production), "xray_split": int(settings.xray_split),
                         # below it a photon scattered in the lead is dropped (it cannot reach a window)
                         "detection_cutoff": round(float(settings.detection_cutoff_keV
                                                         if settings.detection_cutoff_keV is not None
                                                         else settings.cutoff_keV), 4),
                         "materials": mats}, sort_keys=True, default=str).encode())
    rows = [list(material_names).index(n) for n in mats]
    for a in (tables.xs, tables.nc, tables.nr, tables.sz, tables.f2, tables.ray_cum, tables.xray, tables.xray_rest):
        h.update(np.ascontiguousarray(np.asarray(a)[rows]).tobytes())
    h.update(np.ascontiguousarray(tables.ray_x2).tobytes())
    h.update(_generation_source().encode())
    return h.hexdigest()[:24]


def _material(tables, material_names, name):
    """The x-ray elements' K edges of a material, read back from the GPU table layout (k_edge is field 0)."""
    row = np.asarray(tables.xray)[list(material_names).index(name)]

    class _X:
        def __init__(self, edge):
            self.k_edge_keV = edge

    return [_X(float(r[0])) for r in row if float(r[0]) > 0]


def strong_lines(lines, e_lo: float, fraction: float = 2e-3) -> list[float]:
    """The lines of ``lines`` (``physics.Lines``) at or above ``e_lo`` that hold at least ``fraction`` of the
    photons emitted there: the energies unscattered photons arrive at, made exact nodes of the table."""
    keep = lines.energy_keV >= e_lo
    e, y = lines.energy_keV[keep], lines.yield_per_decay[keep]
    return [float(v) for v in e[y >= fraction * y.sum()]] if e.size else []


def _check(engine) -> None:
    c = engine.camera
    if not c.collimator or c.geometric_only:
        raise ValueError("The table camera needs the full collimator model (penetration and scatter)")
    if c.energy_resolution is None:
        raise ValueError("The table camera needs an energy resolution model")
    if not c.random_shift:
        raise ValueError("The table camera needs the random lattice offset (CameraModel.random_shift)")


def describe(engine, e_lo: float, e_hi: float, lines_keV: Sequence[float] = (), cfg: TableConfig | None = None,
             cache: str | Path | None = None, camera: str = "", prefix: str = "") -> dict:
    """Without the GPU: the key, the folder (``<cache>/<camera>/<prefix>_<windows>_<key>``; ``prefix``: the
    isotope), whether the tables are cached, the grid and the size on the GPU."""
    _check(engine)
    cfg = (cfg or TableConfig()).resolve(engine.camera)
    s, c = engine.settings, engine.camera
    key = cache_key(c, s, engine.material_names, engine.tables, e_lo, e_hi, lines_keV, cfg)
    grid = make_grid(cfg, e_lo, e_hi, c.energy_resolution.fwhm_keV, max(hi for _, hi in s.windows), lines_keV,
                     camera_edges(engine))
    lead = f"{_slug(prefix)}_" if prefix else ""
    folder = cache_dir(cache) / _slug(camera or "camera") / f"{lead}{windows_name(s.windows)}_{key}"
    if not (folder / "meta.json").is_file():  # made before folders were named: <camera>/<key>, <key>
        for old in (folder.with_name(key), cache_dir(cache) / key):
            if (old / "meta.json").is_file():
                folder = old
                break
    return {"key": key, "folder": folder, "ready": (folder / "meta.json").is_file(), "grid": grid, "config": cfg,
            "bytes": table_bytes(cfg, grid, len(s.windows)), "bytes_per_window": table_bytes(cfg, grid, 1)}


def build(engine, e_lo: float, e_hi: float, lines_keV: Sequence[float] = (), cfg: TableConfig | None = None,
          cache: str | Path | None = None, progress: Progress | None = None, label: dict | None = None,
          rebuild: bool = False, camera: str = "", prefix: str = "") -> CameraTable:
    """The tables for ``engine``'s camera and windows from ``e_lo`` to ``e_hi`` keV: from the cache, or generated
    on the GPU (pencil beams through the transported camera) and cached.

    GPU memory while generating: one azimuth cell's tally, theta cells x energy nodes x windows x offset bins x 4
    bytes (79 x 200 x 2 x 400 x 4 = 51 MB for two windows), beside the engine's interaction tables."""
    info = describe(engine, e_lo, e_hi, lines_keV, cfg, cache, camera, prefix)
    key, folder, grid, cfg = info["key"], info["folder"], info["grid"], info["config"]
    if info["ready"] and not rebuild:
        try:
            table = CameraTable.load(folder)
            log.info("Monte Carlo camera table %s from the cache (%.0f MB)", key, table.nbytes / 1e6)
            return table
        except Exception as exc:  # a broken or outdated folder is rebuilt
            log.warning("Monte Carlo camera table %s unreadable (%s): rebuilding", folder, exc)
    say = progress or (lambda f, m: None)
    t0 = time.time()
    c, s = engine.camera, engine.settings
    n_ph, n_th, n_e = grid.shape
    n_win, nb = len(s.windows), cfg.offset_bins
    nb2 = nb * nb
    zref = reference_depth_cm(c)
    tan_cap = math.tan(math.radians(cfg.theta_cap_deg))
    mod = get_module()
    kernel = mod.function("k_tab_gen")
    # one node per (theta cell, energy): E, cos(theta) at the cell's edges
    cos_edges = np.cos(np.deg2rad(grid.theta_edges_deg))
    nodes = np.zeros((n_th, n_e, 4), np.float32)
    nodes[:, :, 0] = grid.energy_keV[None, :]
    nodes[:, :, 1] = cos_edges[:-1, None]
    nodes[:, :, 2] = cos_edges[1:, None]
    n_nodes = n_th * n_e
    nd = nvrtc.DeviceArray.from_numpy(nodes.reshape(n_nodes, 4))
    tally = nvrtc.DeviceArray((n_nodes, n_win, nb2), np.float32)
    dummy = nvrtc.DeviceArray(4, np.float32)
    views = nvrtc.DeviceArray.from_numpy(np.array([[0.0, 1.0, 30.0, 0.0]], np.float32))
    p = engine._params(views, None, None, None, {}, (dummy, dummy), 1, 0)
    p.half_u = p.half_v = 1e4  # a laterally infinite camera: the response does not depend on the entry point
    p.coll_finite = 0
    p.random_shift = 1
    p.split_w = 0.0  # one collimator chain per photon
    p.rr_w = float(cfg.roulette)
    p.win_erf = 1  # every deposit's expected share of each window
    p.seed_lo, p.seed_hi = cfg.seed & 0xFFFFFFFF, 0x7AB1E5ED
    p.arf_gen, p.arf_on, p.arf_nx = 1, 0, 0  # mc.cu's histogram of centroid offsets, the windows only
    p.arf_nb, p.arf_s0, p.arf_A = nb, cfg.offset_s0_cm, cfg.asinh_A
    p.arf_gnodes, p.arf_gstride, p.arf_tally = nd.ptr, 4, tally.ptr
    n_sub = cfg.photons_per_node // cfg.phi_substeps
    tmp = folder.with_name(f"{folder.name}.tmp-{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    out = [np.lib.format.open_memmap(tmp / f"window_{k}.npy", mode="w+", dtype=np.float32,
                                     shape=(n_ph, n_th, n_e, nb2)) for k in range(n_win)]
    rows = [np.zeros((n_ph, n_th, n_e, nb), np.float32) for _ in range(n_win)]
    total = np.zeros((n_ph, n_th, n_e, n_win), np.float32)
    grid_blocks = nvrtc.multiprocessors() * 16
    items = n_nodes * n_sub
    chunk = 1 << 22
    done_all, all_items = 0, items * cfg.phi_substeps * n_ph
    said = -1
    try:
        for ip in range(n_ph):
            tally.zero()
            for sub in range(cfg.phi_substeps):
                phi = grid.phi_edges_deg[ip] + (sub + 0.5) / cfg.phi_substeps * (grid.phi_edges_deg[ip + 1]
                                                                                 - grid.phi_edges_deg[ip])
                # the photon's azimuth is +u: the lattice is turned so that its flat normal 0 is phi behind it
                lat = HexLattice(c.hole_cm, c.septa_cm, -float(phi))
                nrm, bi = lat.normals(), lat.binv()
                for k in range(3):
                    p.hex_c[k], p.hex_s[k] = float(nrm[k, 0]), float(nrm[k, 1])
                p.binv[0], p.binv[1], p.binv[2], p.binv[3] = (float(bi[0, 0]), float(bi[0, 1]), float(bi[1, 0]),
                                                              float(bi[1, 1]))
                h_base = (ip * cfg.phi_substeps + sub) * items
                i0 = 0
                while i0 < items:
                    n = min(chunk, items - i0)
                    ts = time.perf_counter()
                    kernel(grid_blocks, 128, [p, nd, ctypes.c_uint32(n_sub), ctypes.c_uint64(i0), ctypes.c_uint64(n),
                                              ctypes.c_uint64(h_base), ctypes.c_float(zref), ctypes.c_float(tan_cap)])
                    nvrtc.synchronize()
                    dt = time.perf_counter() - ts
                    i0 += n
                    done_all += n
                    if dt > 0:  # launches of about a quarter of a second (the display driver stops long ones)
                        chunk = int(max(1 << 16, min(4 * chunk, chunk * 0.25 / dt)))
                    pct = int(100 * done_all / all_items)
                    if pct != said:  # launches come several times a second: one report per per cent
                        said = pct
                        say(done_all / all_items, f"camera response tables: azimuth {ip + 1} of {n_ph}")
            hist = tally.numpy().reshape(n_th, n_e, n_win, nb2) * np.float32(1.0 / cfg.photons_per_node)
            for k in range(n_win):
                out[k][ip] = hist[:, :, k]
                rows[k][ip] = hist[:, :, k].reshape(n_th, n_e, nb, nb).sum(axis=-1)
                total[ip, :, :, k] = hist[:, :, k].sum(axis=-1, dtype=np.float64)
        seconds = time.time() - t0
        meta = {"camera": _slug(camera or "camera"), "seconds": round(seconds, 1), "photons": int(all_items),
                "histories_per_s": float(all_items / max(seconds, 1e-9)),
                "created": datetime.datetime.now().isoformat(timespec="seconds"), "label": dict(label or {})}
        CameraTable(key=key, config=cfg, windows=[(float(a), float(b)) for a, b in s.windows], grid=grid,
                    zref_cm=zref, tab=out, rows=rows, total=total, meta=meta).save(tmp)
    finally:
        for buffer in (nd, tally, dummy, views):
            buffer.free()
        for mapped in out:  # written and closed before the folder is renamed (Windows keeps mapped files locked)
            mapped.flush()
            mapped._mmap.close()
        del out
    try:
        if folder.exists():
            shutil.rmtree(folder)
        tmp.replace(folder)
    except OSError as exc:  # another process made it meanwhile, or the cache is read-only: use the temporary one
        log.warning("Monte Carlo camera table: could not move %s to %s (%s)", tmp, folder, exc)
        folder = tmp
    table = CameraTable.load(folder)
    log.info("Monte Carlo camera table %s generated in %.0f s (%d nodes, %.0f MB)", key, table.meta["seconds"],
             grid.nodes, table.nbytes / 1e6)
    say(1.0, "camera response tables: ready")
    return table


# ---------------------------------------------------------------------------------------------------------------
# Checks: a pencil beam through either camera, the kernel's interpolation
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class Pencil:
    image: np.ndarray  # [n_win, n_r, n_z] per photon: the beam enters the face at the matrix centre
    total: np.ndarray  # [n_win] detected per photon (inside the crystal, the matrix or not)
    error: np.ndarray  # [n_win] its Monte Carlo standard error
    photons: int
    seconds: float


def pencil(engine, e_keV: float, theta_deg: float, azimuth_deg: float, photons: int, table: CameraTable | None = None,
           scoring: str = "sampled", stream_id: int = 0) -> Pencil:
    """``photons`` of ``e_keV`` into the camera face at its centre, at polar angle ``theta_deg`` and azimuth
    ``azimuth_deg`` in the detector's frame (0 = along r, 90 = along z), through the transported camera
    (``table`` None) or scored from ``table``: what each window detects, and where."""
    from .engine import BLOCK, N_REP, N_STATS

    t0 = time.time()
    c, s = engine.camera, engine.settings
    n_win = len(s.windows)
    kernel = get_module().function("k_tab_pencil")
    img = nvrtc.DeviceArray((1, n_win, 2, c.n_r, c.n_z), np.float32)
    spec = nvrtc.DeviceArray((N_REP, engine.n_kind, engine.n_ch), np.float32)
    stats = nvrtc.DeviceArray((n_win, N_STATS), np.float64)
    dummy = nvrtc.DeviceArray(4, np.float32)
    views = nvrtc.DeviceArray.from_numpy(np.array([[0.0, 1.0, 30.0, 0.0]], np.float32))
    try:
        p = engine._params(views, img, spec, stats, {}, (dummy, dummy), 1, stream_id)
        if table is not None:
            w_typ = engine.typical_weight()
            q = table.params(c.hex_angle_deg, s.roulette_fraction * w_typ, s.table_deposit_factor * w_typ,
                             s.table_max_samples, scoring)
        else:
            q = TabParams()
        done, chunk, launch = 0, min(int(photons), 1 << 22), 0
        while done < photons:
            n = min(chunk, int(photons) - done)
            p.stream_id = (int(stream_id) * 4096 + launch) & 0x0FFFFFFF
            ts = time.perf_counter()
            kernel(nvrtc.multiprocessors() * 8, BLOCK,
                   [p, q, ctypes.c_float(e_keV), ctypes.c_float(theta_deg), ctypes.c_float(azimuth_deg),
                    ctypes.c_uint64(n), ctypes.c_int(0 if table is None else 1)], shared=n_win * N_STATS * 4)
            nvrtc.synchronize()
            dt = time.perf_counter() - ts
            done += n
            launch += 1
            if dt > 0:
                chunk = int(max(1 << 14, min(4 * chunk, chunk * 0.25 / dt)))
        st = stats.numpy()
        image = img.numpy()[0, :, 0].astype(np.float64) / done
    finally:
        for a in (img, spec, stats, dummy, views):
            a.free()
    total = st[:, 0] / done
    return Pencil(image=image, total=total, error=np.sqrt(np.maximum(st[:, 1] / done - total ** 2, 0.0) / done),
                  photons=int(done), seconds=time.time() - t0)


def sensitivity_gpu(table: CameraTable, e_keV, theta_deg, azimuth_deg, lattice_angle_deg: float = 0.0) -> np.ndarray:
    """The kernel's interpolated window sensitivities [n, n_win] at (E, theta, azimuth in the detector's frame):
    ``CameraTable.sensitivity`` computed by the GPU code (a check of the kernel's lookup)."""
    q = np.stack(np.broadcast_arrays(*(np.asarray(v, np.float32) for v in (e_keV, theta_deg, azimuth_deg))), axis=-1)
    q = np.ascontiguousarray(q.reshape(-1, 3), np.float32)
    n, n_win = q.shape[0], len(table.windows)
    tq = table.params(lattice_angle_deg, 0.0, 0.0, 1)
    qd = nvrtc.DeviceArray.from_numpy(q)
    out = nvrtc.DeviceArray((n, n_win), np.float32)
    try:
        get_module().function("k_tab_sens")(-(-n // 256), 256, [tq, qd, out, ctypes.c_int(n), ctypes.c_int(n_win)])
        return out.numpy()
    finally:
        qd.free()
        out.free()
