"""The gamma camera, described by what it is made of.

A camera is a parallel-hole collimator with hexagonal holes, an air gap, a cover, a scintillation crystal and the
material behind the crystal (light guide and photomultipliers, where photons scatter back into the crystal), plus the
detector's energy and intrinsic spatial resolution. The library is told these numbers; it holds no catalogue of
commercial cameras.

The camera's response is tabulated once per camera and set of energy windows (``camera_table``): the table is built
on the GPU by transporting pencil beams through the camera, and kept in the cache folder.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ._engine import engine as E
from ._engine import table as tab
from ._engine.physics import EnergyResolution, Lines

__all__ = ["AngularResponse", "Camera", "Collimator", "EnergyResolution", "angular_response", "camera_table",
           "energy_resolution"]


def energy_resolution(a: float, b: float, c: float = 0.0) -> EnergyResolution:
    """FWHM(E) = a + b sqrt(E + c E^2), in keV with E in keV (SIMIND's and the Morphis form). Any other model is a
    function: ``Camera(..., energy_resolution=lambda E: ...)``."""
    return EnergyResolution(model=2, a=float(a), b=float(b), c=float(c))


@dataclass(frozen=True)
class Collimator:
    """A parallel-hole collimator with hexagonal holes."""

    hole_diameter_mm: float  # flat to flat
    septal_thickness_mm: float  # between the flats of neighbouring holes
    hole_length_mm: float
    material: str = "lead"
    #: direction of a flat's normal (= of the nearest neighbouring hole), from the detector's transaxial axis
    lattice_angle_deg: float = 0.0


@dataclass(frozen=True)
class Camera:
    """Collimator, cover, crystal, the material behind the crystal, and the detector's resolution.

    ``energy_resolution`` is the FWHM in keV of the energy deposited, E keV: any function of it
    (``lambda E: 0.095 * 140.5 * np.sqrt(E / 140.5)``; it is tabulated every keV up to 3.2 MeV) or
    ``spectmc.energy_resolution(a, b, c)``."""

    collimator: Collimator
    crystal_mm: float
    energy_resolution: EnergyResolution | Callable
    intrinsic_fwhm_mm: float  # spatial, at 140 keV; scales as sqrt(140 / E)
    crystal_material: str = "nai"
    cover_mm: float = 1.0
    cover_material: str = "aluminium"
    backscatter_mm: float = 100.0
    backscatter_material: str = "pmt"
    gap_mm: float = 0.0  # air between the collimator and the cover
    name: str = "camera"  # the folder new tables of this camera are kept in; a table is found by what the camera is

    def __post_init__(self):
        er = self.energy_resolution
        if not isinstance(er, EnergyResolution):
            if not callable(er):
                raise TypeError("energy_resolution is a function FWHM(E) in keV, or spectmc.energy_resolution(a, b, c)")
            object.__setattr__(self, "energy_resolution", EnergyResolution.from_function(er))

    def record(self) -> dict:
        """The camera as plain numbers (a tabulated energy resolution by a digest of its values)."""
        out = dataclasses.asdict(self)
        out["energy_resolution"] = self.energy_resolution.key()
        return out

    def model(self, pixel_mm: float = 4.0, n_r: int = 8, n_z: int = 8) -> E.CameraModel:
        """The engine's camera: laterally infinite, read out in ``n_r`` x ``n_z`` bins of ``pixel_mm``."""
        c = self.collimator
        return E.CameraModel(
            pixel_cm=float(pixel_mm) / 10.0, n_r=int(n_r), n_z=int(n_z), half_u_cm=E.INFINITE_HALF_CM,
            half_v_cm=E.INFINITE_HALF_CM, crystal_cm=float(self.crystal_mm) / 10.0, collimator=True,
            hole_cm=float(c.hole_diameter_mm) / 10.0, septa_cm=float(c.septal_thickness_mm) / 10.0,
            length_cm=float(c.hole_length_mm) / 10.0, hex_angle_deg=float(c.lattice_angle_deg),
            collimator_material=str(c.material), gap_cm=float(self.gap_mm) / 10.0,
            cover_material=str(self.cover_material), cover_cm=float(self.cover_mm) / 10.0,
            crystal_material=str(self.crystal_material), back_material=str(self.backscatter_material),
            back_cm=float(self.backscatter_mm) / 10.0, energy_resolution=self.energy_resolution,
            intrinsic_fwhm140_cm=float(self.intrinsic_fwhm_mm) / 10.0, collimator_extent="infinite")


def energy_windows(windows: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Energy windows as [(lower, upper), ...] in keV, to the nearest eV: limits read from a scan's header in single
    precision (101.69999694824) are the numbers they stand for (101.7)."""
    wins = [(round(float(lo), 3), round(float(hi), 3)) for lo, hi in windows]
    if not wins:
        raise ValueError("no energy window given")
    if any(not 0.0 < lo < hi for lo, hi in wins):
        raise ValueError(f"an energy window needs 0 < lower < upper (keV): {wins}")
    if len(set(wins)) != len(wins):
        raise ValueError("an energy window is listed twice")
    return wins


def cutoff_keV(windows: Sequence[tuple[float, float]], resolution: EnergyResolution) -> float:
    """Where photons stop being followed: two FWHM of the energy resolution below the lowest window (10 keV at
    least). Below it a photon cannot reach any window."""
    lowest = min(float(lo) for lo, _ in windows)
    return max(lowest - 2.0 * float(resolution.fwhm_keV(lowest)), 10.0)


def _host(camera: Camera, windows: list[tuple[float, float]], cut: float) -> SimpleNamespace:
    model = camera.model()
    settings = E.Settings(windows=windows, cutoff_keV=cut)
    names, materials, tables = E.prepare_tables(model, settings, ("water",))
    return SimpleNamespace(camera=model, settings=settings, material_names=names, materials=materials, tables=tables)


def _family(camera: Camera, config: tab.TableConfig) -> str:
    """What two tables must share for one to serve the other's windows: the camera, the binning, the materials' data
    and the generating code (everything in a table's key except its windows, energy range and line nodes)."""
    host = _host(camera, [(1.0, 2.0)], 1.0)
    return tab.cache_key(host.camera, host.settings, host.material_names, host.tables, 0.0, 0.0, (),
                         config.resolve(host.camera))


def _covering(root: Path, family: str, windows: list[tuple[float, float]], cut: float, e_top: float) -> Path | None:
    """A cached table of the same family (the same camera, under any name) that holds ``windows`` and covers
    ``cut`` .. ``e_top`` keV. ``root`` holds one folder per camera name."""
    if not root.is_dir():
        return None
    for folder in sorted(root.glob("*/*")):
        try:
            meta = json.loads((folder / "meta.json").read_text())
        except (OSError, ValueError):
            continue
        have = energy_windows(meta.get("windows_keV") or [(1.0, 2.0)])
        energy = meta.get("energy_keV") or [np.inf, -np.inf]
        if ((meta.get("label") or {}).get("family") == family and all(w in have for w in windows)
                and energy[0] <= cut + 1e-3 and energy[-1] >= e_top - 1e-3):   # a record's energies are rounded
            return folder
    return None


def camera_table(camera: Camera, lines: Lines, windows: Sequence[tuple[float, float]], label: str = "",
                 build: bool = True, progress: Callable[[float, str], None] | None = None,
                 config: tab.TableConfig | None = None, load: bool = True) -> dict:
    """The camera's response table (its ARF) for photons of ``lines`` and a set of energy windows.

    Taken from the cache when a table for these windows exists there, or one for more windows of the same camera
    that covers the energies needed; generated on the GPU otherwise (minutes, once), every window in one pass.
    With ``load`` False a cached table is found but not read.

    Returns {"table" (None when missing and ``build`` is False, or not loaded), "windows" (in the order asked),
    "cutoff_keV", "e_top_keV", "folder", "key", "made_s" (None when it came from the cache), "bytes", "cached"}."""
    wins = energy_windows(windows)
    cut = cutoff_keV(wins, camera.energy_resolution)
    above = lines.above(cut)
    if above.energy_keV.size == 0:
        raise ValueError(f"no emission line at or above {cut:.1f} keV: nothing can reach the windows {wins}")
    e_top, strong = float(above.energy_keV.max()), tab.strong_lines(above, cut)
    config = config or tab.TableConfig()
    own = sorted(wins)  # a table keeps its windows sorted
    host = _host(camera, own, cut)
    info = tab.describe(host, cut, e_top, strong, config, None, camera=camera.name, prefix=label)
    out = {"table": None, "windows": wins, "cutoff_keV": cut, "e_top_keV": e_top, "folder": info["folder"],
           "key": info["key"], "made_s": None, "bytes": int(info["bytes"]), "cached": False}
    family = _family(camera, config)
    folder = info["folder"] if info["ready"] else _covering(info["folder"].parent.parent, family, wins, cut, e_top)
    if folder is not None:
        out.update(folder=folder, cached=True)
        if load:
            out.update(table=tab.CameraTable.load(folder).subset(wins))
        return out
    if not build:
        return out
    engine = E.Engine(host.camera, host.settings, phantom_materials=("water",))
    try:
        t0 = time.time()
        full = tab.build(engine, cut, e_top, strong, config, None, progress=progress,
                         label={"family": family, "source": label, "camera": camera.record()},
                         camera=camera.name, prefix=label)
        out.update(table=full.subset(wins), made_s=time.time() - t0)
    finally:
        engine.close()
    return out


@dataclasses.dataclass(frozen=True)
class AngularResponse:
    """The camera's angular response function (ARF) at one photon energy: the counts in each window per photon that
    arrives at the collimator's face from polar angle theta (from the face's normal) and azimuth phi (from the
    direction of a hole's flat, so the response repeats every 60 degrees and mirrors at 30).

    Attributes:
        energy_keV: the photons' energy.
        windows: [(lower, upper), ...] keV.
        theta_deg, phi_deg: the angles it is given at.
        probability: [phi, theta, window], counts per arriving photon: the geometric response through the holes,
            septal penetration, scatter and lead x-rays in the collimator, the crystal, the backscatter behind it,
            and the energy resolution's share of each window.
        acceptance_deg: the largest angle at which a ray crosses a hole without touching lead (corner to corner).
    """

    energy_keV: float
    windows: list
    theta_deg: np.ndarray
    phi_deg: np.ndarray
    probability: np.ndarray
    acceptance_deg: float

    def mean_over_phi(self) -> np.ndarray:
        """[theta, window]: the response averaged over the azimuth."""
        return self.probability.mean(axis=0)


def angular_response(camera: Camera, energy_keV: float, windows: Sequence[tuple[float, float]], theta_deg=None,
                     phi_deg=None, progress: Callable[[float, str], None] | None = None) -> AngularResponse:
    """The camera's angular response at ``energy_keV`` in each window, from its response table (the table the
    simulation scores photons with; built on first use, minutes, then cached).

    Args:
        camera: the camera.
        energy_keV: the photons' energy.
        windows: [(lower, upper), ...] keV.
        theta_deg: polar angles (default: the table's own, from 0 to 75 degrees, finest inside the acceptance).
        phi_deg: azimuths (default: 0 to 30 degrees, the lattice's symmetry, in 1 degree steps).
        progress: called with (fraction, message) while a table is built.
    """
    from ._engine.physics import Lines, acceptance_deg

    wins = energy_windows(windows)
    e = float(energy_keV)
    found = camera_table(camera, Lines(np.array([e]), np.array([1.0])), wins, label=f"{e:g}keV", progress=progress)
    table = found["table"]
    th = np.asarray(table.grid.theta_deg if theta_deg is None else theta_deg, float)
    ph = np.asarray(np.arange(0.0, 30.5, 1.0) if phi_deg is None else phi_deg, float)
    P, T = np.meshgrid(ph, th, indexing="ij")
    prob = table.sensitivity(np.full(P.shape, e), T, P)                                 # [phi, theta, window]
    model = camera.model()
    return AngularResponse(e, wins, th, ph, np.asarray(prob, float), float(acceptance_deg(model.hole_cm, model.length_cm)))


def digest(*parts) -> str:
    """A short hash of arrays, numbers and text (cache keys)."""
    h = hashlib.sha256()
    for p in parts:
        h.update(np.ascontiguousarray(p).tobytes() if isinstance(p, np.ndarray) else repr(p).encode())
    return h.hexdigest()[:16]
