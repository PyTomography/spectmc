"""Forward projection by Monte Carlo: what a camera counts from sources of activity in a patient.

The problem
    Sources x windows. Each source is one image: a nuclide, alone or with its daughters, named in words
    (``spectmc.source``: "Lu-177", "Ac-225 + daughters", "Ac-225 + daughters before Bi-213", "Bi-213 + daughters").
    Every source can be counted in every energy window, so ``project`` maps decays [source, x, y, z] to expected
    counts [window, view, r, z], and ``backprojector()`` maps back. One source and one window is the smallest case.

Geometry
    The object is a cubic grid of voxels centred on the camera's axis of rotation, the z axis. A view at angle b has
    its detector at distance R from the axis, facing it: the detector's normal is n = (sin b, cos b, 0), its bins run
    along t = (-cos b, sin b, 0) (index r) and along z (index z). A point x projects to the bin coordinates
    (x . t) / pixel + n_r / 2 and z / pixel + n_z / 2, and lies R - x . n in front of the collimator's face.

Physics
    Photons of every emission line of a source are followed through the object: photoelectric absorption, Compton
    scattering with the incoherent scattering function, coherent scattering with form factors, pair production. At the
    emission point and at every scatter a detection photon is sent toward the camera and attenuated exactly along its
    path. In the camera it is either

    - transported photon by photon (``project(..., arf=False)``, and always in ``spectrum``): through the hexagonal
      holes and the lead (septal penetration, scatter, K x-rays), the cover, the crystal and the material behind it,
      with the detector's energy and intrinsic resolution. Every deposit's energy is known, and so is what happened to
      the photon on its way (``components=True``: how often it scattered in the object, what the collimator did to
      it, whether it scattered back from behind the crystal); or
    - scored from the camera's ARF (``project``'s default): its response tabulated once per camera and window set by
      that same transport (``build_arf``): less work per photon.

    Each energy window gets every photon that ends in it, whatever line it came from.

Units
    Lengths in mm, energies in keV, densities in g/cm3. A source's image is the number of decays of its first nuclide
    in each voxel during one view (activity x time per view); a projection is the expected number of counts in each
    bin, and a spectrum the counts per keV of one view. With decays that add up to 1e6 (1 MBq for 1 s) both are per
    second per MBq. Projection is linear in the sources, and ``BackProjector`` is its transpose.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np

from . import decay
from ._engine import engine as E
from ._engine.physics import Lines
from .camera import Camera, camera_table, digest
from .camera import energy_windows as _windows
from .patient import Patient
from .phantoms import Phantom

__all__ = ["Components", "Simulator", "Spectrum"]

#: What happened to a detected photon: three independent facts (``components=True``).
PATIENT_PARTS = E.PATIENT_PARTS              # in the object: ("unscattered", "scattered")
COLLIMATOR_PARTS = E.COLLIMATOR_PARTS        # in the collimator: ("geometric", "penetration", "scatter", "x-rays")
BACKSCATTER_PARTS = E.BACKSCATTER_PARTS      # behind the crystal: ("no backscatter", "backscatter")


def _index(names: Sequence[str], name, what: str) -> int | None:
    """Index of ``name`` in ``names``; None for "all"."""
    if isinstance(name, str) and name == "all":
        return None
    if name not in names:
        raise KeyError(f"{name!r} is not a {what}: {', '.join(names)} or 'all'")
    return list(names).index(name)


def _backscatter(name) -> int | None:
    """0, 1 or None (both) from "all", a name of BACKSCATTER_PARTS, or False / True."""
    if isinstance(name, (bool, np.bool_)):
        return int(name)
    return _index(BACKSCATTER_PARTS, name, "backscatter part")


def _orders(patient, n_orders: int) -> slice:
    """The scatter orders a patient part stands for: "total" (or "all"), "unscattered", "scattered", "order k" or k."""
    if isinstance(patient, (int, np.integer)) and not isinstance(patient, bool):
        k = int(patient)
    elif patient in ("total", "all"):
        return slice(0, n_orders)
    elif patient == "unscattered":
        return slice(0, 1)
    elif patient == "scattered":
        return slice(1, n_orders)
    elif isinstance(patient, str) and patient.startswith("order "):
        k = int(patient.split()[1])
    else:
        raise KeyError(f"{patient!r}: 'total', 'unscattered', 'scattered', 'order k' or a number of scatters")
    if not 0 <= k < n_orders:
        raise KeyError(f"scatters in the object are followed up to order {n_orders - 1}")
    return slice(k, k + 1)


class Spectrum:
    """The energy spectrum a camera records: counts per keV over the whole detector in one view (the mean of the
    views simulated), for the decays given.

    With ``components=True`` it is a matrix: every detected photon is in one cell of scatter order x collimator part
    x backscatter part, three independent facts about it.

    Attributes:
        energy_keV: [n] the channels' centres (1 keV channels from 0).
        counts: [source, order, n] counts per keV by the number of times the photon scattered in the object: order 0
            did not scatter, up to ``max_scatter_order``.
        components: [source, order, collimator part, backscatter part, n] counts per keV, or None when the spectrum
            was made without ``components=True``. Summed over its two camera axes it is ``counts``.
        orders: (0, 1, ..., max_scatter_order).
        collimator_parts: ("geometric", "penetration", "scatter", "x-rays"): what the collimator did. Through a hole
            without touching lead; across lead without interacting; scattered in the lead; a lead K x-ray made there.
        backscatter_parts: ("no backscatter", "backscatter"): whether any of the energy left in the crystal came after a
            scatter in the material behind it. Independent of the collimator part: a photon that crossed a septum can
            also scatter back.
        sources: the sources' names.
        windows: the simulator's energy windows, keV.
        from_keV: photons are followed down to this energy and no further: the spectrum is complete above it.
    """

    collimator_parts = COLLIMATOR_PARTS
    backscatter_parts = BACKSCATTER_PARTS

    def __init__(self, energy_keV, counts, sources, windows, from_keV, components=None):
        self.energy_keV, self.counts, self.components = energy_keV, counts, components
        self.sources, self.windows, self.from_keV = list(sources), list(windows), float(from_keV)

    @property
    def orders(self) -> tuple:
        return tuple(range(self.counts.shape[1]))

    @property
    def cutoff_keV(self) -> float:
        return self.from_keV

    def source(self, which) -> "Spectrum":
        """One source's spectrum (by index or name)."""
        s = self.sources.index(which) if isinstance(which, str) else int(which)
        return Spectrum(self.energy_keV, self.counts[s:s + 1], self.sources[s:s + 1], self.windows, self.from_keV,
                        None if self.components is None else self.components[s:s + 1])

    def __getitem__(self, key) -> np.ndarray:
        """Counts per keV [n], every source together.

        ``spectrum[patient]``, ``spectrum[patient, collimator]`` or ``spectrum[patient, collimator, backscatter]``:

        - patient: "total", "unscattered", "scattered", "order 2" (or the number 2);
        - collimator: "all", "geometric", "penetration", "scatter", "x-rays";
        - backscatter: "all", "no backscatter", "backscatter" (or False, True).

        ``spectrum["scattered"]``; ``spectrum["total", "penetration", "backscatter"]``: photons that crossed lead
        and then scattered back. Anything but "all" for the collimator or backscatter needs ``components=True``.
        """
        key = (key,) if isinstance(key, (str, int, np.integer)) else tuple(key)
        patient, collimator, back = (*key, "all", "all")[:3]
        orders = _orders(patient, self.counts.shape[1])
        j, b = _index(self.collimator_parts, collimator, "collimator part"), _backscatter(back)
        if j is None and b is None:
            return self.counts[:, orders].sum(axis=(0, 1))
        if self.components is None:
            raise ValueError("this spectrum was made without components: simulator.spectrum(..., components=True)")
        c = self.components[:, orders].sum(axis=(0, 1))                 # [collimator, backscatter, n]
        c = c.sum(axis=0) if j is None else c[j]
        return c.sum(axis=0) if b is None else c[b]

    def in_window(self, window: tuple[float, float], patient="total", collimator="all", backscatter="all") -> float:
        """Counts between a window's limits (whole channels; a channel is in when its centre is)."""
        lo, hi = window
        keep = (self.energy_keV >= lo) & (self.energy_keV < hi)
        return float(self[patient, collimator, backscatter][keep].sum())


class Components:
    """Projections as a matrix (``project(..., arf=False, components=True)``): every counted photon is in one cell of
    patient part x collimator part x backscatter part, three independent facts about it.

    Attributes:
        counts: [patient part, collimator part, backscatter part, window, view, r, z] expected counts (numpy array or
            torch tensor, as the decays were).
        patient_parts: ("unscattered", "scattered"): whether the photon scattered in the object.
        collimator_parts: ("geometric", "penetration", "scatter", "x-rays"): through a hole without touching lead;
            across lead without interacting; scattered in the lead; a lead K x-ray made there.
        backscatter_parts: ("no backscatter", "backscatter"): whether any of the energy left in the crystal came after a
            scatter in the material behind it.
        windows: keV.
    """

    patient_parts = PATIENT_PARTS
    collimator_parts = COLLIMATOR_PARTS
    backscatter_parts = BACKSCATTER_PARTS

    def __init__(self, counts, windows):
        self.counts, self.windows = counts, list(windows)

    def __getitem__(self, key):
        """[window, view, r, z] of a patient part, a collimator part and (optionally) a backscatter part, any of which
        may be "all": ``components["scattered", "all"]``, ``components["all", "penetration", "backscatter"]``."""
        patient, collimator, back = (*key, "all")[:3]
        c = self.counts
        i = _index(self.patient_parts, patient, "patient part")
        c = c.sum(0) if i is None else c[i]
        j = _index(self.collimator_parts, collimator, "collimator part")
        c = c.sum(0) if j is None else c[j]
        b = _backscatter(back)
        return c.sum(0) if b is None else c[b]

    @property
    def total(self):
        """[window, view, r, z]: every part together."""
        return self["all", "all", "all"]

    def shares(self) -> np.ndarray:
        """[patient part, collimator part, backscatter part, window]: each cell's share of the window's counts."""
        c = _to_numpy(self.counts).astype(np.float64).sum(axis=(4, 5, 6))
        return c / np.maximum(c.sum(axis=(0, 1, 2)), 1e-300)


def _to_numpy(a) -> np.ndarray:
    return a.detach().cpu().numpy() if hasattr(a, "detach") else np.asarray(a)


def _like(result: np.ndarray, reference):
    """``result`` as the kind of array ``reference`` is (a torch tensor on its device, or a numpy array)."""
    if hasattr(reference, "detach"):
        import torch

        return torch.as_tensor(result, dtype=reference.dtype, device=reference.device)
    return result


def _window_list(windows) -> list[tuple[float, float]]:
    """[(lower, upper), ...]; a single pair is refused, so that the shapes are never in doubt."""
    if isinstance(windows, (str, bytes)):
        raise TypeError("windows is a list of (lower, upper) pairs in keV")
    windows = list(windows)
    if len(windows) == 2 and all(isinstance(v, (int, float, np.floating, np.integer)) for v in windows):
        raise TypeError(f"windows is a list of (lower, upper) pairs, one per window: [{tuple(windows)}]")
    return _windows(windows)


def _union(sources: list[decay.Source]) -> Lines:
    e = np.concatenate([s.lines.energy_keV for s in sources])
    y = np.concatenate([s.lines.yield_per_decay for s in sources])
    order = np.argsort(e, kind="stable")
    return Lines(e[order], y[order])


class Simulator:
    """A camera, sources, energy windows, an acquisition and a patient: ready to run spectmc's routines on.

    The routines: ``spectrum`` (the energy spectrum the camera records), ``project`` (counts in every window, view and
    detector bin, from the camera's ARF or photon by photon with ``arf=False``), ``backprojector`` (the transpose of
    ``project``), ``project_point`` (a point source); ``components=True`` gives a spectrum or a photon-by-photon
    projection as a matrix: scatter in the object x what the collimator did x backscatter behind the crystal.

    The object is one of three things:

    - ``density``: a patient as water of each voxel's density, g/cm3 on a cubic grid [n, n, n] centred on the axis of
      rotation (what an attenuation map gives);
    - ``patient``: a ``spectmc.Patient``, a grid with a material in every voxel as well (``Patient.from_hu`` reads a
      CT);
    - ``phantom``: a ``spectmc.phantoms.Phantom``, shapes that are simulated as shapes, not on a grid. It carries its
      own activity, so the routines take no ``decays`` and give counts per second.

    Args:
        camera: the camera (``spectmc.Camera``).
        sources: one name per image, e.g. ``["Lu-177"]`` or ``["Ac-225 + daughters before Bi-213",
            "Bi-213 + daughters"]`` (``spectmc.source`` explains the names).
        windows: one (lower, upper) pair per window, in keV: ``[(187.2, 228.8)]``.
        angles_deg, radii_mm: each view's angle and its detector's distance from the axis of rotation to the
            collimator's face.
        density, patient, phantom: the object (one of them).
        voxel_mm: the grid's voxel size; the detector has n x n bins of the same size.
        pixel_mm, bins: with a phantom, the detector's bin size and its number of bins along each side.
        max_scatter_order: scatters followed in the object.
        seed: of the random numbers; every routine draws a new stream from it.
        progress: called with (fraction, message) while the camera's ARF is built, when it is not cached.

    Making a simulator builds nothing: the camera's ARF is read from the cache or built (``build_arf``) when a routine
    first needs it.
    """

    def __init__(self, camera: Camera, sources: Sequence[str], windows: Sequence[tuple[float, float]], angles_deg,
                 radii_mm, density=None, voxel_mm: float | None = None, max_scatter_order: int = 10, seed: int = 0,
                 progress: Callable[[float, str], None] | None = None, patient: Patient | None = None,
                 phantom: Phantom | None = None, pixel_mm: float | None = None, bins: int | None = None):
        if sum(v is not None for v in (density, patient, phantom)) != 1:
            raise ValueError("give the object once: density=, patient= or phantom=")
        self.phantom, self.patient = phantom, None
        if phantom is not None:
            if not isinstance(phantom, Phantom):
                raise TypeError("phantom is a spectmc.phantoms.Phantom")
            if pixel_mm is None or bins is None:
                raise ValueError("with a phantom, give the detector: pixel_mm= and bins=")
            voxel_mm, density = float(pixel_mm), None
            grid = (int(bins),) * 3
        else:
            if voxel_mm is None:
                raise ValueError("voxel_mm: the size of the grid's voxels")
            self.patient = patient if patient is not None else Patient.from_density(_to_numpy(density))
            if not isinstance(self.patient, Patient):
                raise TypeError("patient is a spectmc.Patient")
            density = np.ascontiguousarray(self.patient.density, np.float32)
            if density.ndim != 3 or len(set(density.shape)) != 1:
                raise NotImplementedError("the object must be a cubic grid [n, n, n]")
            if float(density.min()) < 0:
                raise ValueError("densities must not be negative")
            grid = tuple(int(n) for n in density.shape)
        self.camera = camera
        self.sources = decay.sources(sources)
        self.windows = _window_list(windows)
        self.angles_deg = np.atleast_1d(np.asarray(_to_numpy(angles_deg), np.float64))
        self.radii_mm = np.atleast_1d(np.asarray(_to_numpy(radii_mm), np.float64))
        if self.angles_deg.shape != self.radii_mm.shape:
            raise ValueError("one radius per view")
        self.shape, self.voxel_mm = grid, float(voxel_mm)
        self.density = density
        n = self.shape[0]
        if phantom is not None and phantom.n_sources not in (1, len(self.sources)):
            raise ValueError(f"the phantom has activities for {phantom.n_sources} sources, the simulator has "
                             f"{len(self.sources)}")
        self._label = "+".join(dict.fromkeys(s.first for s in self.sources))
        self._progress = progress
        found = camera_table(camera, _union(self.sources), self.windows, label=self._label, build=False, load=False)
        self.table, self.table_seconds = None, None        # the camera's ARF, read or built by build_arf
        self.cutoff_keV = float(found["cutoff_keV"])
        self.table_key, self.table_folder, self.table_bytes = found["key"], found["folder"], int(found["bytes"])
        self.lines = [s.lines.above(self.cutoff_keV) for s in self.sources]   # what each source sends to the windows
        for s, lines in zip(self.sources, self.lines):
            if lines.energy_keV.size == 0:
                raise ValueError(f"{s.name} has no photon line above {self.cutoff_keV:.1f} keV: no window can see it")
        top = max([hi for _, hi in self.windows] + [float(s.lines.energy_keV.max()) for s in self.sources])
        settings = E.Settings(windows=self.windows, cutoff_keV=self.cutoff_keV, max_order=int(max_scatter_order),
                              detection_cutoff_keV=self.cutoff_keV, physical_fraction=0.05, camera_model="table",
                              table_scoring="sampled", n_ch=int(math.ceil(min(top, 3020.0) * 1.05)),
                              image_budget_bytes=250e6, seed=int(seed))
        materials = phantom.materials if phantom is not None else self.patient.materials
        self._engine = E.Engine(camera.model(self.voxel_mm, n, n), settings, phantom_materials=tuple(materials))
        if phantom is not None:
            self._phantom = None
            self._engine.set_shapes(phantom._rows(), phantom.materials)
        else:
            vox = (self.voxel_mm / 10.0,) * 3
            self._phantom = E.Phantom(density, np.ascontiguousarray(self.patient.material, np.uint8),
                                      list(self.patient.materials), vox, tuple(-0.5 * v * n for v in vox))
            self._engine.set_phantom(self._phantom)
        self._stream = 9000
        self.seconds, self.n_projections = 0.0, 0

    # -- the camera's ARF ------------------------------------------------------------------------------------------
    def build_arf(self, progress: Callable[[float, str], None] | None = None) -> dict:
        """The camera's ARF for this simulator's windows: its response to a photon of any energy arriving from any
        direction, in every window and at every offset from where the photon meets the collimator, tabulated by
        transporting pencil beams through the camera. Read from the cache, or built on the GPU (minutes, once per
        camera and window set), and put on the GPU. ``project`` builds it when it first needs it.

        Returns:
            {"seconds": the build's time (None when it came from the cache), "bytes": its size, "folder": where it is
            kept}.
        """
        if self.table is None:
            found = camera_table(self.camera, _union(self.sources), self.windows, label=self._label,
                                 progress=progress or self._progress)
            self.table, self.table_seconds, self.table_folder = found["table"], found["made_s"], found["folder"]
            self._engine.use_table(self.table)
        return {"seconds": self.table_seconds, "bytes": self.table_bytes, "folder": self.table_folder}

    def response(self, energy_keV, theta_deg=0.0, phi_deg=0.0) -> np.ndarray:
        """The ARF read at any photon energies and directions: the counts in each window per photon reaching the
        collimator's face with energy ``energy_keV``, at polar angle ``theta_deg`` from the face's normal and azimuth
        ``phi_deg`` from the direction of a neighbouring hole. The arguments broadcast; the result is
        [..., window]. Builds the ARF if it has to."""
        self.build_arf()
        e, t, p = np.broadcast_arrays(np.asarray(energy_keV, float), np.asarray(theta_deg, float),
                                      np.asarray(phi_deg, float))
        return np.asarray(self.table.sensitivity(e, t, p), float)

    # -- what the library and its callers may want to know --------------------------------------------------------
    @property
    def n_sources(self) -> int:
        return len(self.sources)

    @property
    def n_windows(self) -> int:
        return len(self.windows)

    @property
    def n_views(self) -> int:
        return int(self.angles_deg.size)

    @property
    def photons_per_decay(self) -> np.ndarray:
        """Per source, the photons per decay of its first nuclide in the lines that can reach a window: [n_sources]."""
        return np.array([lines.total for lines in self.lines])

    def source_key(self, source: int) -> str:
        """Identifies one source's part of the system: camera ARF, windows, its lines, views and patient."""
        lines = self.lines[source]
        what = (self.phantom.key(),) if self.phantom is not None else self.patient.key()
        return digest(self.table_key, self.windows, lines.energy_keV, lines.yield_per_decay, self.angles_deg,
                      self.radii_mm, *what, self.voxel_mm)

    @property
    def key(self) -> str:
        """Identifies the system: every source's part of it."""
        return digest(*[self.source_key(s) for s in range(self.n_sources)])

    def line_table(self, source: int = 0) -> dict:
        """Per emission line of one source that is simulated: its share ``p`` of the source's photons, water's mass
        attenuation coefficient ``mu`` (cm2/g) and the camera's sensitivity ``s`` in each window to an isotropic source
        of that energy in air (the detected fraction of the emitted photons): the ARF integrated over the directions
        toward it."""
        self.build_arf()
        g, T = self.table.grid, self._engine.tables
        S = np.asarray(self.table.total, np.float64)                               # [n_phi, n_theta, n_energy, n_win]
        one_minus_cos = 2.0 * np.sin(np.deg2rad(np.asarray(g.theta_edges_deg, np.float64)) / 2.0) ** 2
        solid = (one_minus_cos[1:] - one_minus_cos[:-1]) * np.deg2rad(30.0 / S.shape[0])    # of a (theta, phi) cell
        per_node = 12.0 / (4.0 * np.pi) * (S * solid[None, :, None, None]).sum(axis=(0, 1))  # [n_energy, n_win]
        water = T.xs[T.index(self._engine.material_names[0])].sum(axis=0).astype(np.float64)
        lines = self.lines[source]
        e = lines.energy_keV
        return {"keV": e, "p": lines.yield_per_decay / lines.total,
                "mu": np.interp(e / T.e_step, np.arange(water.size), water),
                "s": np.stack([np.interp(e, g.energy_keV, per_node[:, w]) for w in range(S.shape[3])], axis=1)}

    @property
    def sensitivity(self) -> np.ndarray:
        """Counts per decay of each source's first nuclide in each window, for a source in air: [n_sources, n_windows]."""
        out = []
        for s in range(self.n_sources):
            lt = self.line_table(s)
            out.append(float(self.lines[s].total) * (lt["p"][:, None] * lt["s"]).sum(axis=0))
        return np.array(out)

    def water_mu(self, energy_keV) -> np.ndarray:
        """The mass attenuation coefficient (cm2/g) at ``energy_keV`` of the object's first material (water, for a
        patient given as a density), from the data the transport uses."""
        T = self._engine.tables
        water = T.xs[T.index(self._engine.material_names[0])].sum(axis=0).astype(np.float64)
        return np.interp(np.asarray(energy_keV, np.float64) / T.e_step, np.arange(water.size), water)

    # -- routines --------------------------------------------------------------------------------------------------
    def _run(self, source: int, views, histories_per_view, lines: Lines | None = None, transport: bool = False,
             components: bool = False, from_keV: float | None = None, **where):
        idx = np.arange(self.n_views) if views is None else np.atleast_1d(np.asarray(_to_numpy(views), np.int64))
        eng = self._engine
        s = eng.settings
        saved = (s.camera_model, s.components, s.cutoff_keV, s.detection_cutoff_keV)
        s.camera_model, s.components = ("transport" if transport else "table"), bool(components)
        if from_keV is not None:
            s.cutoff_keV = s.detection_cutoff_keV = float(from_keV)
        eng._bp = eng._op = None
        eng._alias_key = None
        self._stream += 1
        try:
            r = eng.run(self.lines[source] if lines is None else lines, self.angles_deg[idx], self.radii_mm[idx] / 10.0,
                        max(int(histories_per_view), 1), stream_id=self._stream, **where)
        finally:
            s.camera_model, s.components, s.cutoff_keV, s.detection_cutoff_keV = saved
        self.seconds += float(r.elapsed_s)
        return r

    def _emitters(self, decays) -> tuple[list, np.ndarray]:
        """Per source: where its photons are born (what ``_run`` needs) and its decays per view (or per second, for a
        phantom)."""
        if self.phantom is not None:
            if decays is not None:
                raise ValueError("a phantom carries its own activity: leave decays out (the result is per second)")
            both = [self.phantom._emission(s if self.phantom.n_sources > 1 else 0) for s in range(self.n_sources)]
            if self.phantom.n_sources == 1 and self.n_sources > 1:  # one activity, the first source's
                both = [both[0]] + [(both[0][0] * 0.0, 0.0)] * (self.n_sources - 1)
            return [{"shape_weights": w} for w, _ in both], np.array([d for _, d in both])
        if decays is None:
            raise ValueError("decays: [source, x, y, z], the decays of each source in each voxel during one view")
        occupancy = np.ascontiguousarray(_to_numpy(decays), np.float32)
        if occupancy.shape != (self.n_sources, *self.shape):
            raise ValueError(f"decays must be [source, x, y, z] = {(self.n_sources, *self.shape)}, "
                             f"got {occupancy.shape}")
        return ([{"occupancy": o} for o in occupancy],
                occupancy.reshape(self.n_sources, -1).sum(axis=1, dtype=np.float64))

    @staticmethod
    def _shares(emitted: np.ndarray) -> np.ndarray:
        """Each source's share of the photons simulated: in proportion to the photons it emits, at least a tenth of an
        equal share for a source with decays."""
        active = emitted > 0
        share = np.where(active, np.maximum(emitted / max(emitted.sum(), 1e-300), 0.1 / max(active.sum(), 1)), 0.0)
        return share / max(share.sum(), 1e-300)

    def project(self, decays=None, histories_per_view: float = 1e7, views=None, return_scatter: bool = False,
                arf: bool = True, components: bool = False):
        """Expected counts from the sources in every window, view and detector bin.

        Args:
            decays: [source, x, y, z]: decays of each source's first nuclide in each voxel of the object's grid during
                one view (activity x time per view). Decays that add up to 1e6 (1 MBq for 1 s) give counts per second
                per MBq. Left out for a phantom, which carries its activity: the result is then per second.
            histories_per_view: photons simulated per view, shared among the sources in proportion to the photons
                they emit (a source with decays gets at least a tenth of an equal share).
            views: indices of the views to simulate (default: all).
            return_scatter: also return the part that scattered in the patient.
            arf: score the photons with the camera's ARF (built on first use, then cached). False: transport every
                photon through the collimator, the crystal and the material behind it instead (no ARF; slower per
                photon).
            components: return the projections as a matrix, ``Components``: split by whether each photon scattered
                in the object, by what the collimator did to it and by whether it scattered back from behind the
                crystal; needs ``arf=False``.

        Returns:
            [window, view, r, z], of the kind ``decays`` is (numpy array or torch tensor); with ``return_scatter`` a
            pair (total, scattered); with ``components`` a ``Components``.
        """
        if components and arf:
            raise ValueError("components come from the transported camera: project(..., arf=False, components=True)")
        if arf:
            self.build_arf()
        where, per_source = self._emitters(decays)
        like = decays if decays is not None else np.zeros(0, np.float32)
        n_v = self.n_views if views is None else int(np.atleast_1d(np.asarray(_to_numpy(views))).size)
        n = self.shape[0]
        total = np.zeros((self.n_windows, n_v, n, n), np.float64)
        scatter = np.zeros_like(total) if return_scatter else None
        parts = (np.zeros((len(PATIENT_PARTS), len(COLLIMATOR_PARTS), len(BACKSCATTER_PARTS), self.n_windows, n_v, n,
                           n), np.float32) if components else None)
        emitted = per_source * self.photons_per_decay
        share = self._shares(emitted)
        for s in np.flatnonzero(emitted > 0):
            r = self._run(int(s), views, histories_per_view * share[s], transport=not arf, components=components,
                          **where[s])
            total += r.total.transpose(1, 0, 2, 3) * emitted[s]
            if return_scatter:
                scatter += r.scatter.transpose(1, 0, 2, 3) * emitted[s]
            if components:  # [view, window, component, r, z] -> [patient, collimator, backscatter, window, view, r, z]
                parts += r.components.transpose(2, 1, 0, 3, 4).reshape(parts.shape) * np.float32(emitted[s])
        self.n_projections += 1
        if components:
            return Components(_like(parts, like), self.windows)
        total = _like(total.astype(np.float32), like)
        return (total, _like(scatter.astype(np.float32), like)) if return_scatter else total

    def spectrum(self, decays=None, histories_per_view: float = 1e7, views=None, from_keV: float = 20.0,
                 components: bool = False) -> Spectrum:
        """The energy spectrum the camera records from the sources in one view.

        Every photon that reaches the camera is transported through the collimator, the crystal and the material
        behind it (no ARF), so the energy of each deposit is known, with the energy resolution: photopeaks, the
        patient's scatter, the backscatter peak, iodine escape, lead x-rays. It comes split by what happened in the
        object (its scatter order), and with ``components`` by what the collimator did and by backscatter too. Its
        counts between a window's limits match the window's projections within the Monte Carlo noise.

        Args:
            decays: [source, x, y, z]: decays of each source's first nuclide in each voxel during one view. Decays
                that add up to 1e6 (1 MBq for 1 s) give counts per second per MBq. Left out for a phantom: the
                result is then per second.
            histories_per_view: photons simulated per view, shared among the sources as in ``project``.
            views: indices of the views to simulate (default: all); the spectrum is their mean.
            from_keV: photons are followed down to this energy, and every line a source emits above it is simulated:
                the spectrum is complete above it.
            components: also split the spectrum by what the collimator did to each photon and by whether it
                scattered back from behind the crystal (``Spectrum.components``, a matrix).

        Returns:
            Spectrum: counts per keV in one view, per source and scatter order.
        """
        where, decays_per_source = self._emitters(decays)
        from_keV = float(from_keV)
        lines = [s.lines.above(from_keV) for s in self.sources]
        eng = self._engine
        n_order, n_ch = int(eng.settings.max_order) + 1, int(eng.n_ch)
        n_col, n_back = len(COLLIMATOR_PARTS), len(BACKSCATTER_PARTS)
        counts = np.zeros((self.n_sources, n_order, n_ch))
        parts = np.zeros((self.n_sources, n_order, n_col, n_back, n_ch)) if components else None
        emitted = decays_per_source * np.array([lt.total for lt in lines])
        share = self._shares(emitted)
        for s in np.flatnonzero(emitted > 0):
            r = self._run(int(s), views, histories_per_view * share[s], lines=lines[s], transport=True,
                          components=components, from_keV=from_keV, **where[s])
            # the engine's kinds are total, unscattered, scattered, order 1, 2, ...: keep the orders
            counts[s, 0], counts[s, 1:] = r.spectra[1] * emitted[s], r.spectra[3:3 + n_order - 1] * emitted[s]
            if components:  # [camera cell, order, n] -> [order, collimator, backscatter, n]
                parts[s] = r.spectra_parts.reshape(n_col, n_back, n_order, n_ch).transpose(2, 0, 1, 3) * emitted[s]
        kev = float(eng.settings.kev_per_ch)
        return Spectrum((np.arange(n_ch) + 0.5) * kev, counts / kev, [s.name for s in self.sources], self.windows,
                        from_keV, None if parts is None else parts / kev)

    def project_point(self, point_mm: Sequence[float], histories_per_view: float, source: int = 0,
                      views=None) -> np.ndarray:
        """Expected counts per decay of one source's first nuclide at the point ``point_mm`` (x, y, z from the centre
        of the grid): [window, view, r, z]. The object attenuates and scatters as usual; the camera is its ARF."""
        self.build_arf()
        r = self._run(int(source), views, histories_per_view, point_cm=tuple(float(v) / 10.0 for v in point_mm))
        return (r.total.transpose(1, 0, 2, 3) * float(self.lines[source].total)).astype(np.float32)

    def backprojector(self, **options):
        """The Monte Carlo back projector of this system (``spectmc.BackProjector``): read from the cache, or built."""
        from .backprojector import BackProjector

        if self.phantom is not None:
            raise NotImplementedError("a back projector needs a grid: voxelize the phantom and give its density")
        if self.patient.materials != ["water"]:
            raise NotImplementedError("the back projector is for a patient given as a density (water of each voxel's "
                                      "density)")
        self.build_arf()
        return BackProjector(self, **options)

    def save_dicom(self, path, counts, seconds_per_view: float, **options):
        """Write the counts of a scan of this system, [window, view, r, z], as a DICOM file that reconstruction
        software reads (``spectmc.dicom.save_projections``, which takes the ``options``: ``window_names``,
        ``centre_mm``, ``study``, ``when``, ``description``). The nuclide written is the first source's."""
        from . import dicom

        options.setdefault("nuclide", self.sources[0].first)
        return dicom.save_projections(path, _to_numpy(counts), self.windows, self.angles_deg, self.radii_mm,
                                      self.voxel_mm, seconds_per_view, **options)

    def close(self) -> None:
        """Free the GPU memory the simulator holds."""
        if self._engine is not None:
            self._engine.use_table(None)
            self._engine.close()
            self._engine = None

    def __repr__(self) -> str:
        names = ", ".join(s.name for s in self.sources)
        what = (f"{self.phantom!r}, detector {self.shape[0]} x {self.shape[0]} bins" if self.phantom is not None
                else f"grid {self.shape}")
        return (f"Simulator(sources [{names}], windows {self.windows} keV, {self.n_views} views, {what} of "
                f"{self.voxel_mm:g} mm)")
