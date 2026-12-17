"""Host side of the GPU Monte Carlo: device tables, launches, accumulation.

``Engine(camera, settings, phantom_materials)`` compiles the kernel (once per process), uploads the interaction
tables, and ``run(...)`` simulates one source (a voxel map or a point) of one nuclide for a set of views. Histories
are assigned to views round robin (history h -> view h mod G within a group of G views): every projection
has its own histories. Views are processed in groups sized so the image buffer stays within
``settings.image_budget_bytes``; within a group, launches are sized to take about ``settings.launch_seconds`` (the
Windows display driver kills kernels that run for more than about 2 s).

RESULT NORMALISATION
    ``RunResult.total[v, w]`` is the expected detected weight per emitted photon (one history = one photon of a line
    drawn from the nuclide's spectrum) for view v and window w, i.e. the projection in counts per emitted photon. The
    backend multiplies by activity x photons per decay (counts per second per MBq = 1e6 x yield x total).
    ``var_total[w]`` = sum over scored events of the squared per-history weight / N^2, the Monte Carlo variance of the
    window's projection summed over pixels (same normalisation).

GPU MEMORY (estimate before a run: ``Engine.memory_estimate``)
    tables ~ 2 MB per material; phantom 5 bytes per voxel (density float32 + material uint8); source map 12 bytes per
    non-zero voxel; image buffer G x windows x 2 x n_r x n_z x 4 bytes; spectra 4 x 32 x kinds x channels bytes.
"""
from __future__ import annotations

import ctypes
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from . import device as nvrtc
from .physics import EnergyResolution, HexLattice, Lines, acceptance_deg
from .xsdata import GpuTables, build_tables, load_material

log = logging.getLogger(__name__)

MAX_WIN = 32
MAX_PM = 8
MAX_SHAPES = 32
SHAPE_FIELDS = 16
SHAPE_TYPES = {"ellipsoid": 0, "cylinder": 1, "box": 2, "point": 3}
N_STATS = 32
N_REP = 32  # spectrum copies (fewer atomic collisions)
#: The image buffer is single precision: one bin holding many million deposits (a point source in air seen by one
#: view) would stop taking the small ones. After this many histories per view the buffer is moved to the host and
#: summed there in double precision (the table camera makes more and smaller deposits than the transported one:
#: 2e8 histories of a 218 keV point source 5 cm from the collimator lost 1.4 % of the peak's counts without this).
IMAGE_FLUSH_HISTORIES = 4_000_000
#: ... and with the table camera scoring every offset bin of a node ("expected_node", "expected": 400 deposits per
#: photon, most of them tiny) after this many: a Lu-177 point source 3 cm from the collimator (1e8 histories, one
#: view, 2.4 mm bins) lost 0.4 % of the 208 keV window and 1.1 % of the 113 keV window with the flush every 4e6.
IMAGE_FLUSH_HISTORIES_TABLE = 250_000
#: Half-size (cm) of a laterally infinite camera: collimator, cover, crystal and backscatter compartment go on beyond
#: the matrix, as the tabulated camera response (``table.py``) assumes.
INFINITE_HALF_CM = 1.0e4
BLOCK = 128
STAT_NAMES = ["sum_w", "sum_w2", "geometric", "penetration", "collimator_scatter", "collimator_xray"]
#: Components (transported camera, ``Settings.components``): what happened to a detected photon in the patient
#: (PATIENT_PARTS), in the collimator (COLLIMATOR_PARTS) and behind the crystal (BACKSCATTER_PARTS): three
#: independent facts. A camera cell is 2 x collimator part + backscatter; an image component is patient part x N_CAM
#: + camera cell.
PATIENT_PARTS = ("unscattered", "scattered")
COLLIMATOR_PARTS = ("geometric", "penetration", "scatter", "x-rays")
BACKSCATTER_PARTS = ("no backscatter", "backscatter")
N_CAM = len(COLLIMATOR_PARTS) * len(BACKSCATTER_PARTS)
N_COMP = len(PATIENT_PARTS) * N_CAM

_u64, _i, _f, _u32 = ctypes.c_uint64, ctypes.c_int32, ctypes.c_float, ctypes.c_uint32


class Params(ctypes.Structure):
    """Mirror of ``struct Params`` in mc.cu (checked against the kernel's sizeof at load)."""

    _fields_ = [(n, _u64) for n in (
        "xs", "nc", "nr", "sz", "f2", "ray_x2", "ray_cum", "xray", "xray_rest", "dens", "matid", "majorant",
        "src_idx", "src_cdf", "line_e", "line_cdf", "views", "img", "spec", "stats")] + [
        ("n_e", _i), ("e_step", _f), ("n_t", _i), ("t0", _f), ("dt", _f), ("n_ray", _i),
        ("nx", _i), ("ny", _i), ("nz", _i), ("vx", _f), ("vy", _f), ("vz", _f), ("ox", _f), ("oy", _f), ("oz", _f),
        ("n_pm", _i), ("pm", _i * MAX_PM),
        ("n_src", _i), ("point_src", _i), ("psx", _f), ("psy", _f), ("psz", _f),
        ("n_lines", _i), ("n_views", _i),
        ("nbr", _i), ("nbz", _i), ("pix", _f),
        ("coll_on", _i), ("coll_mat", _i), ("coll_rho", _f), ("hole_half", _f), ("pitch", _f), ("coll_L", _f),
        ("hex_c", _f * 3), ("hex_s", _f * 3), ("binv", _f * 4), ("random_shift", _i), ("coll_geom", _i),
        ("gap", _f), ("cov_mat", _i), ("cov_rho", _f), ("cov_t", _f), ("cry_mat", _i), ("cry_rho", _f),
        ("cry_t", _f), ("bks_mat", _i), ("bks_rho", _f), ("bks_t", _f), ("half_u", _f), ("half_v", _f),
        ("xr_coll", _i), ("xr_cov", _i), ("xr_cry", _i), ("xr_bks", _i),
        ("er_model", _i), ("er_a", _f), ("er_b", _f), ("er_c", _f), ("er_frac140", _f), ("intr140", _f),
        ("blur", _i),
        ("n_win", _i), ("win_lo", _f * MAX_WIN), ("win_hi", _f * MAX_WIN),
        ("n_ch", _i), ("kev_per_ch", _f), ("n_rep", _i), ("n_kind", _i),
        ("cutoff", _f), ("max_order", _i), ("cutoff_det", _f),
        ("tmax", _f), ("cos_tn", _f), ("cos_tm", _f), ("a_n", _f), ("a_m", _f), ("rr_w", _f), ("b_phys", _f),
        ("split_w", _f), ("max_split", _i),
        ("seed_lo", _u32), ("seed_hi", _u32), ("stream_id", _u32), ("phantom_on", _i),
        ("exact_tr", _i), ("xray_split", _i), ("coll_analog", _i),
        ("emit_frac", _f), ("cos_emit", _f),
        ("hi_split_E", _f), ("hi_split_n", _i),
        ("rec_f", _u64), ("rec_u", _u64), ("rec_ctr", _u64), ("rec_cap", _u32), ("rec_pad", _i),
        ("win_erf", _i), ("bry", _i), ("brz", _i), ("coll_finite", _i),
        ("src_prob", _u64), ("src_alias", _u64),
        ("arf_tally", _u64), ("arf_gen", _i), ("arf_on", _i), ("arf_nb", _i), ("arf_s0", _f), ("arf_A", _f),
        ("arf_gnodes", _u64), ("arf_gstride", _i), ("arf_nx", _i), ("arf_dx", _f * 4),
        ("arf_spec_every", _i), ("arf_rr", _f),
        ("arf_U", _u64), ("arf_ntU1", _i), ("arf_ntU", _i), ("arf_tUb", _f), ("arf_tUd1", _f), ("arf_tUd2", _f),
        ("arf_npU", _i), ("arf_pUd", _f), ("arf_nmu", _i), ("arf_lmu0", _f), ("arf_dlmu", _f),
        ("arf_E", _u64), ("arf_nE", _i), ("arf_ntD", _i), ("arf_tDd", _f), ("arf_Dt", _u64),
        ("arf_ES", _u64), ("arf_nES", _i),
        ("arf_Dp", _u64), ("arf_Da", _u64), ("arf_Dx", _u64), ("arf_Ds", _u64),
        ("arf_EC", _u64), ("arf_nEC", _i), ("arf_tC", _u64), ("arf_ntC", _i), ("arf_npC", _i), ("arf_pCd", _f),
        ("arf_Ct", _u64),
        ("arf_ESC", _u64), ("arf_nESC", _i), ("arf_tSC", _u64), ("arf_ntSC", _i), ("arf_npSC", _i), ("arf_pSCd", _f),
        ("arf_Cp", _u64), ("arf_Ca", _u64), ("arf_Cx", _u64), ("arf_Cs", _u64),
        ("arf_pC", _u64),
        ("fd_by_type", _i),
        ("_pad0", _i),
        # forced-detection directions drawn from the camera table's integrated response (table camera only)
        ("ais_on", _i), ("ais_a", _f), ("ais_al", _f), ("ais_ne", _i), ("ais_nt", _i), ("ais_np", _i),
        ("ais_dphi", _f), ("ais_pad", _i),
        ("ais_e", _u64), ("ais_omc", _u64), ("ais_tedge", _u64), ("ais_prob", _u64), ("ais_alias", _u64),
        ("ais_q", _u64),
        # back projection: gather projection values into each history's emission voxel
        ("bp_on", _i), ("bp_nwin", _i), ("bp_img", _u64), ("bp_g", _u64), ("bp_vox", _u64),
        ("bp_ng", _i), ("bp_stride", _i), ("bp_gs", _i),
        # response-kernel tally of chosen voxels (the back-projection operator's build)
        ("op_on", _i), ("op_nn", _i), ("op_pad", _i), ("op_K", _u64), ("op_node", _u64), ("op_ref", _u64),
        # energy resolution model 6 (tabulated FWHM); components (transported camera)
        ("er_tab", _u64), ("comp", _u64), ("spec_parts", _u64),
        # a phantom of shapes
        ("shapes", _u64), ("sh_cdf", _u64),
        ("er_n", _i), ("er_de", _f),
        ("n_shape", _i), ("sh_lo", _f * 3), ("sh_hi", _f * 3),
    ]


_MODULE: nvrtc.Module | None = None
BRICK = 4


def alias_table(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Walker / Vose alias table of ``weights`` (> 0): pick i uniformly, keep it with probability prob[i], else take
    alias[i]. Built in vectorised rounds (each pairs every 'small' entry with a distinct 'large' one); a short Python
    loop finishes whatever a degenerate distribution leaves."""
    w = np.asarray(weights, np.float64)
    n = w.size
    p = w * (n / w.sum())
    prob = np.ones(n)
    alias = np.arange(n, dtype=np.int64)
    active = np.ones(n, bool)
    for _ in range(64):
        small = np.flatnonzero(active & (p < 1.0))
        large = np.flatnonzero(active & (p >= 1.0))
        if small.size == 0 or large.size == 0:
            break
        m = min(small.size, large.size)
        sm, lg = small[:m], large[:m]
        prob[sm], alias[sm] = p[sm], lg
        active[sm] = False
        p[lg] -= 1.0 - p[sm]
    small = [int(i) for i in np.flatnonzero(active & (p < 1.0))]
    large = [int(i) for i in np.flatnonzero(active & (p >= 1.0))]
    while small and large:
        sm, lg = small.pop(), large[-1]
        prob[sm], alias[sm] = p[sm], lg
        p[lg] -= 1.0 - p[sm]
        if p[lg] < 1.0:
            small.append(large.pop())
    for i in small + large:  # rounding leftovers: keep themselves
        prob[i] = 1.0
    return prob.astype(np.float32), alias.astype(np.int32)


def bricked(a: np.ndarray) -> np.ndarray:
    """[nx][ny][nz] -> 4x4x4 bricks (dims padded with zeros to multiples of 4), the kernel's ``vidx`` layout."""
    nb = [-(-n // BRICK) for n in a.shape]
    pad = np.zeros([b * BRICK for b in nb], a.dtype)
    pad[:a.shape[0], :a.shape[1], :a.shape[2]] = a
    return np.ascontiguousarray(pad.reshape(nb[0], BRICK, nb[1], BRICK, nb[2], BRICK).transpose(0, 2, 4, 1, 3, 5)).ravel()


def prepare_tables(camera: "CameraModel", settings: "Settings", phantom_materials: Sequence[str] = ("water",)
                   ) -> tuple[list[str], list, GpuTables]:
    """Material names, materials and the host interaction tables of an engine (no GPU): used by ``Engine`` and by the
    camera-response cache keys."""
    names: list[str] = []
    for n in [*phantom_materials, *camera.materials()]:
        if n not in names:
            names.append(n)
    materials = [load_material(n) for n in names]
    T = build_tables(materials)
    if not settings.pair_production:
        T.xs[:, 3, :] = 0.0
    return names, materials, T


def kernel_source() -> str:
    return (Path(__file__).parent / "mc.cu").read_text()


def get_module() -> nvrtc.Module:
    """Compile (cached on disk) and load the kernel module once per process."""
    global _MODULE
    if _MODULE is None:
        image, _ = nvrtc.compile_source(kernel_source(), ["--use_fast_math", "-lineinfo"], name="mc.cu")
        mod = nvrtc.Module(image)
        out = nvrtc.DeviceArray(1, np.int32)
        mod.function("k_sizeof")(1, 1, [out])
        n = int(out.numpy()[0])
        out.free()
        if n != ctypes.sizeof(Params):
            raise RuntimeError(f"Params layout mismatch: kernel {n} bytes, host {ctypes.sizeof(Params)}")
        _MODULE = mod
    return _MODULE


# ---------------------------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class CameraModel:
    pixel_cm: float
    n_r: int
    n_z: int
    half_u_cm: float  # crystal half-width (r)
    half_v_cm: float  # crystal half-length (z)
    crystal_cm: float
    collimator: bool = True
    geometric_only: bool = False
    hole_cm: float = 0.0  # flat-to-flat
    septa_cm: float = 0.0
    length_cm: float = 0.0
    hex_angle_deg: float = 0.0
    random_shift: bool = True
    collimator_material: str = "lead"
    gap_cm: float = 0.0
    cover_material: str = "aluminium"
    cover_cm: float = 0.1
    crystal_material: str = "nai"
    back_material: str = "pmt"
    back_cm: float = 0.0
    xrays_collimator: bool = True
    xrays_cover: bool = False
    xrays_crystal: bool = True
    xrays_back: bool = False
    energy_resolution: EnergyResolution | None = None  # None: no energy or intrinsic blur
    intrinsic_fwhm140_cm: float = 0.0
    # "crystal": the collimator covers the crystal area (half_u x half_v) and the housing absorbs photons reaching the
    # face outside it; "infinite": a laterally infinite hole lattice (photons may enter anywhere)
    collimator_extent: str = "crystal"

    def lattice(self) -> HexLattice:
        return HexLattice(self.hole_cm, self.septa_cm, self.hex_angle_deg)

    def materials(self) -> list[str]:
        names = [self.crystal_material]
        if self.collimator and not self.geometric_only:
            names.append(self.collimator_material)
        if self.cover_cm > 0:
            names.append(self.cover_material)
        if self.back_cm > 0:
            names.append(self.back_material)
        return names


@dataclass
class Phantom:
    """Density (g/cm3) and material index on a canonical RAS grid; ``corner_cm`` = low corner of voxel (0, 0, 0)
    relative to the SPECT frame centre (cm)."""

    density: np.ndarray
    material_index: np.ndarray
    materials: list[str]
    voxel_cm: tuple[float, float, float]
    corner_cm: tuple[float, float, float]

    @classmethod
    def from_density(cls, density: np.ndarray, voxel_cm, thresholds: Sequence[tuple[float, str]] = ((0.0, "water"),)
                     ) -> "Phantom":
        """A voxel grid centred on the camera's axis of rotation. Materials by density thresholds
        [(minimum density g/cm3, material), ...] (ascending): every voxel is its material at the voxel's density."""
        thr = sorted((float(t), str(n)) for t, n in thresholds)
        if len(thr) > MAX_PM:
            raise ValueError(f"At most {MAX_PM} phantom materials")
        d = np.ascontiguousarray(density, dtype=np.float32)
        idx = np.zeros(d.shape, np.uint8)
        for k, (t, _) in enumerate(thr):
            if k:
                idx[d >= t] = k
        vox = np.broadcast_to(np.asarray(voxel_cm, float), (3,)).astype(float)
        corner = -0.5 * vox * np.asarray(d.shape, float)
        return cls(d, idx, [n for _, n in thr], tuple(vox), tuple(corner))


@dataclass
class Settings:
    windows: list[tuple[float, float]]
    cutoff_keV: float  # the patient photon stops below this energy
    max_order: int = 10
    detection_cutoff_keV: float | None = None  # forced-detection / camera photons; None = cutoff_keV
    cone_deg: float = 89.9
    # Forced-detection directions: half within the holes' geometric acceptance + 20 %, the rest in the
    # medium cone (septal penetration) and linearly in angle up to cone_deg.
    narrow_cone_deg: float | None = None  # None: 1.2 x the collimator's acceptance angle
    medium_cone_deg: float | None = None  # None: 5 x the narrow cone = 6 x the acceptance (at most cone_deg)
    narrow_fraction: float = 0.5
    medium_fraction: float = 0.32
    physical_fraction: float = 0.25  # scatter vertices: share of directions drawn from the physical distribution
    roulette_fraction: float = 0.01
    split_factor: float = 16.0  # transported collimator: split photons heavier than split_factor x the narrow-cone
    max_split: int = 16         # weight into ceil(weight / that) copies, up to max_split
    # tabulated camera (ARF): a response heavier than arf_weight_split x the narrow-cone weight gets ceil(weight / that)
    # centroids, up to arf_max_split (0 = off, the default). Spreads the collimator responses of heavy (wide-angle)
    # virtual photons; on the patient (2x, up to 64) Monte Carlo variance x0.4-0.5 for 3.2x the time, i.e. less per
    # second than more histories; the bright specks were the coherent virtual photons instead (fd_by_type)
    arf_weight_split: float = 0.0
    arf_max_split: int = 64
    # a scatter vertex's virtual photon: its type (Compton or coherent) chosen by their differential cross-sections in
    # its direction, its weight carrying both; False: the type the tracked photon samples, which carried coherent at 7-20x its share at 80 keV with
    # its forward peak toward the camera: bright specks in the projections
    fd_by_type: bool = True
    collimator_analog: bool = False  # analog collimator transport (validation reference only)
    emission_bias_fraction: float = 0.0  # tracked photon: share emitted in a cone toward the camera (0 = isotropic)
    emission_bias_cone_deg: float = 30.0
    pipeline: str = "wavefront"  # "wavefront" (queued detection photons, 3 kernels) | "monolithic" (one kernel)
    record_budget_bytes: float = 320e6  # wavefront queue (40 bytes per detection photon)
    high_energy_split_keV: float = 400.0  # transported camera: photons at or above this energy go through as copies
    high_energy_split_n: int = 4          # (0 = off), weight / n each
    # tabulated camera (ARF): photons at or above arf_split_keV get arf_split_n centroids sampled from each kernel,
    # weight / n each (0 = off; above 1 MeV, 10 samples: Tl-209's 1567 keV response is wide)
    arf_split_keV: float = 1000.0
    arf_split_n: int = 10
    window_scoring: str = "expected"  # "expected": each deposit's Gaussian share in every window (erf); "sampled"
    kev_per_ch: float = 1.0
    n_ch: int | None = None
    image_budget_bytes: float = 256e6
    launch_seconds: float = 0.25
    seed: int = 0
    pair_production: bool = True  # False: no pair production anywhere
    exact_transmission: bool = True  # forced-detection transmission by an exact voxel walk (else ratio tracking)
    xray_split: int = 8  # collimator K x-rays: copies emitted toward the crystal
    # "transport": collimator and detector simulated for every photon; "arf": scored from tabulated camera responses
    # (arf.py; built once per camera and window set, cached), wavefront pipeline only
    camera_model: str = "transport"
    arf: "ArfConfig | None" = None
    # camera_model "table" (table.py, the 5-D table ARF(phi, theta, E, dx, dy) given by Engine.use_table):
    # where a photon's response lands. "expected_node" (default: 2.5 times less noise
    # per bin than "sampled" at 1e8 histories for 1.7 times the time): every offset bin of one node drawn by its
    # weight. "sampled": positions drawn from the offset kernel, a response heavier than table_deposit_factor x the
    # narrow-cone emission weight split over ceil(response / that) positions, up to table_max_samples. "expected":
    # every offset bin of the kernel interpolated from all eight nodes.
    table_scoring: str = "expected_node"
    table_deposit_factor: float = 0.1
    table_max_samples: int = 32
    # camera_model "table": the energy spectrum (which a table cannot give) from the transported camera for 1 in
    # this many detection photons, weight x that, the windows untouched (mc.cu's k_fd_spec; 0 = no spectrum)
    table_spectrum_every: int = 0
    # camera_model "table": the share of forced-detection directions drawn from the table's own integrated
    # response (where the camera actually detects) instead of the fixed cones; the estimate stays unbiased
    table_direction_fraction: float = 0.90
    arf_cache_dir: str | None = None
    # transported camera only: also images [view, window, component, r, z] and spectra [camera cell, scatters in the
    # patient, channel], split by what happened to each photon (PATIENT_PARTS, COLLIMATOR_PARTS, BACKSCATTER_PARTS)
    components: bool = False
    # wait for each kernel and add up its time (RunResult.kernel_s: emit = emission and the tracked photon,
    # transmit = the detection photons' attenuation, camera = scoring); slows a run a little, for benchmarks
    profile: bool = False


@dataclass
class RunResult:
    total: np.ndarray  # [n_views, n_win, n_r, n_z] counts per emitted photon
    scatter: np.ndarray
    spectra: np.ndarray  # [n_kind, n_ch] per emitted photon per view (kinds: total, primary, scatter, order 1..)
    stats: np.ndarray  # [n_win, N_STATS] per emitted photon per view (sum over views / n_views)
    var_total: np.ndarray  # [n_win] Monte Carlo variance of each window's projection sum (per photon^2)
    n_per_view: int
    n_views: int
    elapsed_s: float
    kernel_s: dict | None = None  # Settings.profile: seconds per kernel group
    components: np.ndarray | None = None  # [n_views, n_win, N_COMP, n_r, n_z] per emitted photon (Settings.components)
    spectra_parts: np.ndarray | None = None  # [N_CAM, max_order + 1, n_ch] per emitted photon per view

    @property
    def histories(self) -> int:
        return self.n_per_view * self.n_views

    @property
    def histories_per_s(self) -> float:
        return self.histories / max(self.elapsed_s, 1e-9)


def _alias(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vose alias table: draw i = floor(u n); keep i if frac(u n) < prob[i], else alias[i]."""
    n = w.size
    p = w * (n / w.sum())
    prob, alias = np.ones(n), np.arange(n)
    small = [i for i in range(n) if p[i] < 1.0]
    large = [i for i in range(n) if p[i] >= 1.0]
    while small and large:
        sm, lg = small.pop(), large.pop()
        prob[sm], alias[sm] = p[sm], lg
        p[lg] = p[lg] + p[sm] - 1.0
        (small if p[lg] < 1.0 else large).append(lg)
    return prob.astype(np.float32), alias.astype(np.int32)


def direction_sampler(table, hex_angle_deg: float) -> dict:
    """Device tables for drawing forced-detection directions from a camera table's integrated response.

    S(theta, phi, E) = the table's sensitivity summed over its windows, on the table's own cells. Per energy node an
    alias table over the (theta, phi) cells with weights S x cell solid angle; a drawn cell is unfolded into one of the
    12 symmetric images of the hexagonal lattice and filled uniformly in solid angle. The kernel mixes this density
    with its fixed cones and the scatter physics (one-sample mixture, weight p / q), so every direction toward the
    camera stays possible and the estimate stays unbiased."""
    g = table.grid
    S = np.asarray(table.total, np.float64).sum(axis=-1)          # [n_ph, n_th, n_e]
    n_ph, n_th, n_e = S.shape
    te = np.asarray(g.theta_edges_deg, np.float64)
    omc = 2.0 * np.sin(np.deg2rad(te) / 2.0) ** 2                 # 1 - cos, exact near 0
    dphi = 30.0 / n_ph
    dom = np.repeat((omc[1:] - omc[:-1]) * math.radians(dphi), n_ph)   # cell solid angle, c = it * n_ph + ip
    Sc = np.ascontiguousarray(S.transpose(2, 1, 0).reshape(n_e, n_th * n_ph))
    Sc = np.where(np.isfinite(Sc) & (Sc > 0), Sc, 0.0)
    empty = Sc.sum(axis=1) <= 0
    Sc[empty] = 1.0                                               # no signal at that energy: uniform fallback
    W = Sc * dom[None, :]
    norm = 12.0 * W.sum(axis=1)
    q = (Sc / norm[:, None]).astype(np.float32)
    prob = np.empty_like(q)
    alias = np.empty(q.shape, np.int32)
    for e in range(n_e):
        prob[e], alias[e] = _alias(W[e])
    d = {"e": nvrtc.DeviceArray.from_numpy(np.asarray(g.energy_keV, np.float32)),
         "omc": nvrtc.DeviceArray.from_numpy(omc.astype(np.float32)),
         "tedge": nvrtc.DeviceArray.from_numpy(te.astype(np.float32)),
         "prob": nvrtc.DeviceArray.from_numpy(prob.ravel()),
         "alias": nvrtc.DeviceArray.from_numpy(alias.ravel()),
         "q": nvrtc.DeviceArray.from_numpy(q.ravel())}
    return {"dev": d, "ne": n_e, "nt": n_th, "np": n_ph, "dphi": dphi, "al": math.radians(float(hex_angle_deg)),
            "empty_nodes": int(empty.sum())}


# ---------------------------------------------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------------------------------------------
class Engine:
    def __init__(self, camera: CameraModel, settings: Settings, phantom_materials: Sequence[str] = ("water",)):
        if len(settings.windows) > MAX_WIN:
            raise ValueError(f"At most {MAX_WIN} windows")
        self.camera = camera
        self.settings = settings
        self.mod = get_module()
        self.kernel = self.mod.function("k_transport")
        self.material_names, self.materials, self.tables = prepare_tables(camera, settings, phantom_materials)
        T = self.tables
        t = lambda a: nvrtc.DeviceArray.from_numpy(np.ascontiguousarray(a, np.float32))
        self.d = {"xs": t(T.xs), "nc": t(T.nc), "nr": t(T.nr), "sz": t(T.sz), "f2": t(T.f2), "ray_x2": t(T.ray_x2),
                  "ray_cum": t(T.ray_cum), "xray": t(T.xray), "xray_rest": t(T.xray_rest)}
        er = camera.energy_resolution
        if er is not None and er.model == 6:  # tabulated FWHM
            self.d["er_tab"] = t(np.asarray(er.samples, np.float32))
        self.phantom: Phantom | None = None
        self.shapes: dict | None = None  # a phantom of shapes (set_shapes), instead of the voxel grid
        self.n_ch = int(settings.n_ch or 1024)
        self.n_kind = 3 + max(int(settings.max_order), 0)
        self.n_blocks = nvrtc.multiprocessors() * 8
        if settings.pipeline not in ("wavefront", "monolithic"):
            raise ValueError(f"pipeline must be 'wavefront' or 'monolithic', got {settings.pipeline!r}")
        self._rec: dict | None = None  # wavefront queue, allocated by run() to the size it needs
        self._alias_key = None
        self._alias = None
        self._ais: dict | None = None  # direction sampler of the camera table in use (use_table)
        self._bp: dict | None = None   # back projection: device arrays of the gather (backproject.py)
        self._op: dict | None = None   # response-kernel tally of chosen voxels (backproject.py)
        if settings.camera_model not in ("transport", "arf", "table"):
            raise ValueError(f"camera_model must be 'transport', 'arf' or 'table', got {settings.camera_model!r}")
        if settings.camera_model in ("arf", "table") and settings.pipeline != "wavefront":
            raise ValueError(f"camera_model '{settings.camera_model}' needs the wavefront pipeline")
        self.table = None  # the tabulated camera response (table.CameraTable) of camera_model 'table'
        self.arf_tables = None  # ArfTables on the GPU (prepare_arf)
        if settings.pipeline == "wavefront":
            self.k_emit = self.mod.function("k_emit")
            self.k_fd_arf = self.mod.function("k_fd_arf")
            self.k_fd_spec = self.mod.function("k_fd_spec")
            self.k_fd_transmit = self.mod.function("k_fd_transmit")
            self.k_fd_camera = self.mod.function("k_fd_camera")
            sm = nvrtc.multiprocessors()
            self.n_blocks_tr = sm * max(1, self.k_fd_transmit.max_blocks_per_sm(256, 0))
            self.n_blocks_emit = sm * 12

    # -- memory --------------------------------------------------------------------------------------------------
    def group_size(self, n_views: int) -> int:
        c = self.camera
        planes = 2 + (N_COMP if self.settings.components else 0)
        per_view = len(self.settings.windows) * planes * c.n_r * c.n_z * 4
        return int(max(1, min(n_views, self.settings.image_budget_bytes // max(per_view, 1))))

    def memory_estimate(self, n_voxels: int = 0, n_src: int = 0, n_views: int = 1) -> float:
        """Approximate GPU bytes of a run (with the table camera: its table and the detection-photon queue too)."""
        T = self.tables
        tables = sum(a.nbytes for a in (T.xs, T.nc, T.nr, T.sz, T.f2, T.ray_cum, T.xray))
        c = self.camera
        planes = 2 + (N_COMP if self.settings.components else 0)
        img = self.group_size(n_views) * len(self.settings.windows) * planes * c.n_r * c.n_z * 4
        orders = int(self.settings.max_order) + 1
        spec = N_REP * self.n_ch * 4 * (self.n_kind + (N_CAM * orders if self.settings.components else 0))
        if self.table is not None:
            return float(tables + 5 * n_voxels + 12 * n_src + img + spec + self.settings.record_budget_bytes
                         + self.table.nbytes + 8e6)
        return float(tables + 5 * n_voxels + 12 * n_src + img + spec + 64e6)

    def typical_weight(self) -> float:
        """The weight of an emission photon drawn in the narrow cone: the scale of the roulette and splitting
        thresholds."""
        tn = math.radians(self.cones()[0])
        return (1.0 - math.cos(tn)) / (2.0 * max(self.settings.narrow_fraction, 1e-3))

    # -- table camera --------------------------------------------------------------------------------------------
    def use_table(self, table) -> None:
        """Give the engine the tabulated camera response (``table.build``) that ``camera_model = 'table'`` scores
        from, and put it on the GPU; None frees it. The table must be for this camera and these windows."""
        if self.table is not None and self.table is not table:
            self.table.free()
        self.table = table
        if self._ais is not None:
            for a in self._ais["dev"].values():
                a.free()
            self._ais = None
        if table is None:
            return
        from . import table as tab

        tab._check(self)
        s = self.settings
        if [tuple(w) for w in table.windows] != [(float(lo), float(hi)) for lo, hi in s.windows]:
            raise ValueError(f"The camera table is for the windows {table.windows}, the engine's are {s.windows}")
        if abs(table.zref_cm - tab.reference_depth_cm(self.camera)) > 1e-5:
            raise ValueError("The camera table is for another camera (collimator length, gap, cover or crystal)")
        lowest = float(s.detection_cutoff_keV if s.detection_cutoff_keV is not None else s.cutoff_keV)
        if lowest < table.energy_range_keV[0] - 1e-3:
            raise ValueError(f"The camera table starts at {table.energy_range_keV[0]:g} keV, above the detection "
                             f"cut-off {lowest:g} keV")
        self.k_fd_table = tab.get_module().function("k_fd_table")
        table.upload()
        self._ais = direction_sampler(table, self.camera.hex_angle_deg)

    def close(self) -> None:
        """Free every device buffer of the engine (the compiled module stays loaded for the process)."""
        self.set_phantom(None)
        self.free_queue()
        self.free_arf()
        if self.table is not None:
            self.table.free()  # its GPU copy; the host arrays stay with the table
        for a in self.d.values():
            a.free()
        self.d = {}

    def cones(self) -> tuple[float, float]:
        """(narrow, medium) cone half-angles in degrees."""
        s, c = self.settings, self.camera
        tmax = min(max(s.cone_deg, 0.1), 89.95)
        tn = s.narrow_cone_deg
        if tn is None:
            tn = 1.2 * acceptance_deg(c.hole_cm, c.length_cm) if c.collimator else min(s.cone_deg, 30.0)
        tn = min(tn, tmax)
        tm = min(s.medium_cone_deg if s.medium_cone_deg is not None else 5.0 * tn, tmax)
        return tn, max(tm, tn)

    # -- phantom -------------------------------------------------------------------------------------------------
    def set_shapes(self, rows: np.ndarray | None, materials: Sequence[str] = ()) -> None:
        """The object as shapes: ``rows`` [n, SHAPE_FIELDS] (mc.cu: type, centre, half sizes, axis, density, material
        slot; cm and g/cm3), later rows replacing earlier ones where they overlap, and the materials the slots stand
        for. None: no shapes."""
        self.set_phantom(None)
        self.shapes = None
        if rows is None:
            return
        rows = np.ascontiguousarray(rows, np.float32)
        if rows.ndim != 2 or rows.shape[1] != SHAPE_FIELDS or not 0 < rows.shape[0] <= MAX_SHAPES:
            raise ValueError(f"1 to {MAX_SHAPES} shapes of {SHAPE_FIELDS} fields")
        materials = list(materials)
        if len(materials) > MAX_PM or not set(materials) <= set(self.material_names):
            raise ValueError(f"The shapes' materials {materials} are not loaded ({self.material_names})")
        T = self.tables
        maj = np.zeros(T.n_e, np.float64)
        solid = rows[:, 0] != SHAPE_TYPES["point"]
        for k, name in enumerate(materials):
            sel = solid & (rows[:, 9].astype(int) == k)
            if not sel.any():
                continue
            tot = T.xs[T.index(name)].sum(axis=0).astype(np.float64)
            maj = np.maximum(maj, float(rows[sel, 8].max()) * np.maximum(tot, np.append(tot[1:], tot[-1])))
        half = rows[:, 4:7].copy()                       # along x, y, z
        for i in np.flatnonzero(rows[:, 0] == SHAPE_TYPES["cylinder"]):
            half[i] = rows[i, 4]
            half[i, int(rows[i, 7])] = rows[i, 6]
        half[~solid] = 0.0
        lo, hi = (rows[:, 1:4] - half).min(axis=0) - 1e-3, (rows[:, 1:4] + half).max(axis=0) + 1e-3
        self.d["majorant"] = nvrtc.DeviceArray.from_numpy(np.maximum(maj * 1.0001, 1e-6).astype(np.float32))
        self.d["shapes"] = nvrtc.DeviceArray.from_numpy(rows)
        self.shapes = {"n": int(rows.shape[0]), "materials": materials, "lo": lo, "hi": hi,
                       "medium": bool((rows[solid, 8] > 0).any())}

    def set_phantom(self, ph: "Phantom | None") -> None:
        """The object photons are born in and cross: a voxel grid (``Phantom``) or None (a source in air)."""
        self.phantom = ph
        self.shapes = None
        self._alias_key = None
        for k in ("dens", "matid", "majorant", "shapes"):
            a = self.d.pop(k, None)
            if a is not None:
                a.free()
        if ph is None:
            return
        if not set(ph.materials) <= set(self.material_names):
            raise ValueError(f"Phantom materials {ph.materials} not loaded ({self.material_names})")
        dens = np.ascontiguousarray(ph.density, np.float32)
        mid = np.ascontiguousarray(ph.material_index, np.uint8)
        T = self.tables
        maj = np.zeros(T.n_e, np.float64)
        for k, name in enumerate(ph.materials):
            sel = mid == k
            if not sel.any():
                continue
            rho = float(dens[sel].max())
            tot = T.xs[T.index(name)].sum(axis=0).astype(np.float64)
            mu = rho * np.maximum(tot, np.append(tot[1:], tot[-1]))
            maj = np.maximum(maj, mu)
        maj = np.maximum(maj * 1.0001, 1e-6)
        self.d["dens"] = nvrtc.DeviceArray.from_numpy(bricked(dens))
        self.d["matid"] = nvrtc.DeviceArray.from_numpy(bricked(mid))
        self.d["majorant"] = nvrtc.DeviceArray.from_numpy(maj.astype(np.float32))

    # -- parameters ----------------------------------------------------------------------------------------------
    def _params(self, views_t, img_t, spec_t, stats_t, src: dict, lines_t: tuple, n_group: int, stream_id: int
                ) -> Params:
        s, c, T = self.settings, self.camera, self.tables
        p = Params()
        ptr = lambda a: a.ptr if a is not None else 0
        for k in ("xs", "nc", "nr", "sz", "f2", "ray_x2", "ray_cum", "xray", "xray_rest"):
            setattr(p, k, ptr(self.d[k]))
        p.dens, p.matid, p.majorant = ptr(self.d.get("dens")), ptr(self.d.get("matid")), ptr(self.d.get("majorant"))
        p.src_idx, p.src_cdf = ptr(src.get("idx")), 0
        p.src_prob, p.src_alias = ptr(src.get("prob")), ptr(src.get("alias"))
        p.line_e, p.line_cdf = ptr(lines_t[0]), ptr(lines_t[1])
        p.views, p.img, p.spec, p.stats = ptr(views_t), ptr(img_t), ptr(spec_t), ptr(stats_t)
        p.n_e, p.e_step, p.n_t, p.t0, p.dt, p.n_ray = T.n_e, T.e_step, T.sz.shape[1], T.t0, T.dt, T.ray_x2.size
        ph = self.phantom
        if ph is not None:
            p.nx, p.ny, p.nz = ph.density.shape
            p.bry, p.brz = -(-ph.density.shape[1] // BRICK), -(-ph.density.shape[2] // BRICK)
            p.vx, p.vy, p.vz = ph.voxel_cm
            p.ox, p.oy, p.oz = ph.corner_cm
            p.n_pm = len(ph.materials)
            for k, n in enumerate(ph.materials):
                p.pm[k] = T.index(n)
            p.phantom_on = 1
        sh = self.shapes
        if sh is not None:
            p.shapes, p.sh_cdf, p.n_shape = ptr(self.d.get("shapes")), ptr(src.get("sh_cdf")), sh["n"]
            for k in range(3):
                p.sh_lo[k], p.sh_hi[k] = float(sh["lo"][k]), float(sh["hi"][k])
            p.n_pm = len(sh["materials"])
            for k, n in enumerate(sh["materials"]):
                p.pm[k] = T.index(n)
            p.phantom_on = int(sh["medium"])
        p.n_src = int(src.get("n", 0))
        if src.get("point") is not None:
            p.point_src = 1
            p.psx, p.psy, p.psz = src["point"]
        p.n_lines = int(lines_t[0].numel())
        p.n_views = int(n_group)
        p.nbr, p.nbz, p.pix = c.n_r, c.n_z, c.pixel_cm
        # collimator
        p.coll_on = int(c.collimator)
        p.coll_geom = int(c.geometric_only)
        if c.collimator:
            lat = c.lattice()
            p.coll_mat = T.index(c.collimator_material) if not c.geometric_only else 0
            p.coll_rho = float(self.materials[p.coll_mat].density_g_cm3) if not c.geometric_only else 0.0
            p.hole_half, p.pitch, p.coll_L = 0.5 * c.hole_cm, lat.pitch, c.length_cm
            nrm = lat.normals()
            for k in range(3):
                p.hex_c[k], p.hex_s[k] = float(nrm[k, 0]), float(nrm[k, 1])
            bi = lat.binv()
            p.binv[0], p.binv[1], p.binv[2], p.binv[3] = float(bi[0, 0]), float(bi[0, 1]), float(bi[1, 0]), float(bi[1, 1])
            p.random_shift = int(c.random_shift)
        p.gap = c.gap_cm
        mat_rho = lambda name: (T.index(name), float(self.materials[T.index(name)].density_g_cm3))
        if c.cover_cm > 0:
            p.cov_mat, p.cov_rho = mat_rho(c.cover_material)
            p.cov_t = c.cover_cm
        p.cry_mat, p.cry_rho = mat_rho(c.crystal_material)
        p.cry_t = c.crystal_cm
        if c.back_cm > 0:
            p.bks_mat, p.bks_rho = mat_rho(c.back_material)
            p.bks_t = c.back_cm
        p.half_u, p.half_v = c.half_u_cm, c.half_v_cm
        p.xr_coll, p.xr_cov, p.xr_cry, p.xr_bks = (int(c.xrays_collimator), int(c.xrays_cover), int(c.xrays_crystal),
                                                   int(c.xrays_back))
        er = c.energy_resolution
        p.blur = int(er is not None)
        if er is not None:
            p.er_model, p.er_a, p.er_b, p.er_c, p.er_frac140 = er.model, er.a, er.b, er.c, er.frac140
            p.intr140 = c.intrinsic_fwhm140_cm
            if er.model == 6:
                p.er_tab, p.er_n, p.er_de = ptr(self.d.get("er_tab")), len(er.samples), float(er.step_keV)
        p.n_win = len(s.windows)
        for k, (lo, hi) in enumerate(s.windows):
            p.win_lo[k], p.win_hi[k] = float(lo), float(hi)
        p.n_ch, p.kev_per_ch, p.n_rep, p.n_kind = self.n_ch, s.kev_per_ch, N_REP, self.n_kind
        p.cutoff, p.max_order = s.cutoff_keV, int(s.max_order)
        p.cutoff_det = float(s.detection_cutoff_keV if s.detection_cutoff_keV is not None else s.cutoff_keV)
        tmax = math.radians(min(max(s.cone_deg, 0.1), 89.95))
        tn_deg, tm_deg = self.cones()
        tn, tm = math.radians(tn_deg), math.radians(tm_deg)
        if not (0 <= s.narrow_fraction and 0 <= s.medium_fraction and s.narrow_fraction + s.medium_fraction < 1):
            raise ValueError("narrow_fraction + medium_fraction must be < 1 (the rest samples the wide cone)")
        p.tmax, p.cos_tn, p.cos_tm = tmax, math.cos(tn), math.cos(tm)
        p.a_n, p.a_m = float(s.narrow_fraction), float(s.medium_fraction)
        if not 0.0 <= s.physical_fraction < 1.0:
            raise ValueError("physical_fraction must be in [0, 1)")
        p.b_phys = float(s.physical_fraction)
        w_typ = (1.0 - math.cos(tn)) / (2.0 * max(s.narrow_fraction, 1e-3))  # emission photon in the narrow cone
        p.rr_w = float(s.roulette_fraction * w_typ)
        # one pair of kernel fields: the ARF scoring's weight split in ARF mode (its spectra's full camera follows it
        # too), else the transported collimator's
        f_split, n_max = ((s.arf_weight_split, s.arf_max_split) if s.camera_model == "arf"
                          else (s.split_factor, s.max_split))
        p.split_w = float(f_split * w_typ) if f_split > 0 else 0.0
        p.max_split = max(1, int(n_max))
        seed = int(s.seed) & 0xFFFFFFFFFFFFFFFF
        p.seed_lo, p.seed_hi, p.stream_id = seed & 0xFFFFFFFF, (seed >> 32) ^ 0x5DEECE66, int(stream_id) & 0xFFFFFFFF
        p.exact_tr = int(s.exact_transmission)
        p.xray_split = max(1, int(s.xray_split))
        p.coll_analog = int(s.collimator_analog)
        p.emit_frac = float(min(max(s.emission_bias_fraction, 0.0), 0.99))
        p.cos_emit = float(math.cos(math.radians(min(max(s.emission_bias_cone_deg, 1.0), 89.0))))
        # one pair of kernel fields: the ARF scoring's rule in ARF mode (its spectra's full camera follows it too),
        # else the transported camera's
        e_split, n_split = ((s.arf_split_keV, s.arf_split_n) if s.camera_model == "arf"
                            else (s.high_energy_split_keV, s.high_energy_split_n))
        p.fd_by_type = int(bool(s.fd_by_type))
        p.hi_split_E = float(e_split) if e_split > 0 else 1e30
        p.hi_split_n = max(1, int(n_split))
        if s.window_scoring not in ("expected", "sampled"):
            raise ValueError(f"window_scoring must be 'expected' or 'sampled', got {s.window_scoring!r}")
        p.win_erf = int(s.window_scoring == "expected")
        p.coll_finite = int(c.collimator_extent == "crystal")
        if self._rec is not None:
            p.rec_f, p.rec_u, p.rec_ctr = self._rec["f"].ptr, self._rec["u"].ptr, self._rec["ctr"].ptr
            p.rec_cap = int(self._rec["cap"])
        if s.camera_model == "arf" and self.arf_tables is not None and self.arf_tables.dev:
            self.arf_tables.set_params(p)
        a = self._ais
        if a is not None and s.camera_model == "table" and s.table_direction_fraction > 0:
            d = a["dev"]
            p.ais_on, p.ais_a, p.ais_al = 1, float(s.table_direction_fraction), a["al"]
            p.ais_ne, p.ais_nt, p.ais_np, p.ais_dphi = a["ne"], a["nt"], a["np"], a["dphi"]
            p.ais_e, p.ais_omc, p.ais_tedge = d["e"].ptr, d["omc"].ptr, d["tedge"].ptr
            p.ais_prob, p.ais_alias, p.ais_q = d["prob"].ptr, d["alias"].ptr, d["q"].ptr
        bp = self._bp
        if bp is not None:  # gather: this view group's [view][window] planes of every projection set
            plane = int(c.n_r) * int(c.n_z)
            n_win = len(s.windows)
            p.bp_on, p.bp_nwin = 1, n_win
            p.bp_img, p.bp_vox = bp["img"].ptr, bp["vox"].ptr
            p.bp_g = bp["g"].ptr + 4 * plane * n_win * bp["G"] * bp["group_idx"]
            bp["group_idx"] += 1
            p.bp_ng, p.bp_stride, p.bp_gs = int(bp.get("ng", 1)), int(bp.get("stride", 0)), int(bp.get("gs", 0))
        op = self._op
        if op is not None:  # kernel tally: deposits are kept wherever they land
            p.op_on, p.op_nn = 1, int(op["nn"])
            p.op_K, p.op_node, p.op_ref = op["K"].ptr, op["node"].ptr, op["ref"].ptr
            p.coll_finite = 0
            if bp is None:  # the tally reads each history's emission voxel from the same buffer as the gather
                p.bp_vox = op["vox"].ptr
        return p

    def arf_range(self, e_max_keV: float) -> tuple[float, float]:
        s = self.settings
        return float(s.detection_cutoff_keV if s.detection_cutoff_keV is not None else s.cutoff_keV), float(e_max_keV)

    def arf_status(self, e_max_keV: float) -> dict:
        """Whether the camera-response tables up to e_max_keV are cached (``arf.status``)."""
        from .arf import ArfConfig, status

        s = self.settings
        return status(self.camera, s, self.material_names, self.tables, *self.arf_range(e_max_keV),
                      s.arf or ArfConfig(), s.arf_cache_dir)

    def prepare_arf(self, e_max_keV: float, progress: Callable[[float, str], None] | None = None,
                    label: dict | None = None) -> None:
        """Camera-response tables from the detection cut-off up to e_max_keV (cache or GPU build), on the GPU."""
        from .arf import ArfConfig, build

        s = self.settings
        e_lo, e_hi = self.arf_range(e_max_keV)
        t = self.arf_tables
        if t is not None and t.e_det[0] <= e_lo + 1e-6 and t.e_det[-1] >= e_hi - 1e-6:
            return
        self.free_arf()
        t = build(self, e_lo, e_hi, s.arf or ArfConfig(), s.arf_cache_dir, progress, label)
        t.upload()
        self.arf_tables = t

    def free_arf(self) -> None:
        if self.arf_tables is not None:
            self.arf_tables.free()
            self.arf_tables = None

    def free_queue(self) -> None:
        if self._rec is not None:
            for k in ("f", "u", "ctr"):
                self._rec[k].free()
            self._rec = None

    # -- run -----------------------------------------------------------------------------------------------------
    def run(self, lines: Lines, angles_deg, radii_cm, n_per_view: int, occupancy: np.ndarray | None = None,
            point_cm: tuple[float, float, float] | None = None, stream_id: int = 0,
            progress: Callable[[float, str], None] | None = None, shape_weights=None) -> RunResult:
        """Simulate ``n_per_view`` photons of ``lines`` per view from ``occupancy`` (on the phantom grid; a boolean
        mask is a uniform source over its voxels), from a point (cm, relative to the frame centre), or from the
        shapes of ``set_shapes`` (``shape_weights``: each shape's share of the photons proposed in it)."""
        t0 = time.time()
        angles = np.asarray(angles_deg, float)
        radii = np.asarray(radii_cm, float)
        n_views = angles.size
        if self._bp is not None:
            self._bp["group_idx"] = 0
            self._bp["G"] = self.group_size(n_views)
        s, c = self.settings, self.camera
        n_win = len(s.windows)
        src: dict = {}
        if point_cm is not None:
            src["point"] = tuple(float(v) for v in point_cm)
        elif self.shapes is not None:
            w = np.asarray(shape_weights, np.float64)
            if w.shape != (self.shapes["n"],) or np.any(w < 0) or not w.sum() > 0:
                raise ValueError("one weight >= 0 per shape, not all zero")
            cdf = np.cumsum(w) / w.sum()
            cdf[np.flatnonzero(w > 0)[-1]:] = 2.0  # the last emitting shape takes the rest
            src = {"sh_cdf": nvrtc.DeviceArray.from_numpy(cdf.astype(np.float32))}
        else:
            if self.phantom is None or occupancy is None or occupancy.shape != self.phantom.density.shape:
                raise ValueError("A voxel source needs a phantom of the same shape")
            key = (id(occupancy), occupancy.shape, float(np.sum(occupancy, dtype=np.float64)))
            if self._alias_key != key:  # one table per region, reused by every chain member
                if occupancy.dtype == np.bool_:  # a binary mask (CT-grid regions): every voxel keeps itself
                    idx = np.flatnonzero(occupancy)
                    if idx.size == 0:
                        raise ValueError("Empty source")
                    prob, alias = np.ones(idx.size, np.float32), np.arange(idx.size, dtype=np.int32)
                else:
                    occ = np.ascontiguousarray(occupancy, np.float64).ravel()
                    idx = np.flatnonzero(occ > 0)
                    if idx.size == 0:
                        raise ValueError("Empty source")
                    prob, alias = alias_table(occ[idx])
                self._alias = (idx.astype(np.int32), prob, alias)
                self._alias_key = key
            idx, prob, alias = self._alias
            src = {"idx": nvrtc.DeviceArray.from_numpy(idx), "prob": nvrtc.DeviceArray.from_numpy(prob),
                   "alias": nvrtc.DeviceArray.from_numpy(alias), "n": idx.size}
        arf = s.camera_model == "arf"
        if arf:
            self.prepare_arf(float(lines.energy_keV.max()), progress)
        tabulated = s.camera_model == "table"
        flush_every = IMAGE_FLUSH_HISTORIES
        tq = None
        if tabulated:
            if self.table is None:
                raise RuntimeError("camera_model 'table': no camera table (Engine.use_table)")
            if float(lines.energy_keV.max()) > self.table.energy_range_keV[1] + 1e-3:
                raise ValueError(f"The camera table ends at {self.table.energy_range_keV[1]:g} keV, below the "
                                 f"highest line {float(lines.energy_keV.max()):g} keV")
            w_typ = self.typical_weight()
            if s.table_scoring != "sampled":
                flush_every = IMAGE_FLUSH_HISTORIES_TABLE
            tq = self.table.params(c.hex_angle_deg, s.roulette_fraction * w_typ, s.table_deposit_factor * w_typ,
                                   s.table_max_samples, s.table_scoring)
        lines_t = (nvrtc.DeviceArray.from_numpy(lines.energy_keV.astype(np.float32)),
                   nvrtc.DeviceArray.from_numpy(lines.cdf()))
        G = self.group_size(n_views)
        total = np.zeros((n_views, n_win, c.n_r, c.n_z), np.float32)
        scatter = np.zeros_like(total)
        spec_t = nvrtc.DeviceArray((N_REP, self.n_kind, self.n_ch), np.float32)
        stats_t = nvrtc.DeviceArray((n_win, N_STATS), np.float64)
        img_t = nvrtc.DeviceArray((G, n_win, 2, c.n_r, c.n_z), np.float32)
        comp_on = bool(s.components)
        if comp_on and s.camera_model != "transport":
            raise ValueError("components need the transported camera (camera_model 'transport')")
        comp_t = nvrtc.DeviceArray((G, n_win, N_COMP, c.n_r, c.n_z), np.float32) if comp_on else None
        parts_t = (nvrtc.DeviceArray((N_REP, N_CAM, int(s.max_order) + 1, self.n_ch), np.float32) if comp_on
                   else None)
        if parts_t is not None:
            parts_t.zero()
        components = np.zeros((n_views, n_win, N_COMP, c.n_r, c.n_z), np.float32) if comp_on else None
        shared = n_win * N_STATS * 4
        h0 = 0
        done_hist, all_hist = 0, n_per_view * n_views
        wave = s.pipeline == "wavefront"
        medium = self.phantom is not None or (self.shapes is not None and self.shapes["medium"])
        per_hist = 1 + (int(s.max_order) if medium else 0)  # detection photons per history, at most
        if wave:
            need = int(min(s.record_budget_bytes // 40, max(1 << 16, per_hist * G * n_per_view)))
            if self._rec is None or self._rec["cap"] < need:
                self.free_queue()
                self._rec = {"cap": need, "f": nvrtc.DeviceArray((8, need), np.float32),
                             "u": nvrtc.DeviceArray((2, need), np.uint32), "ctr": nvrtc.DeviceArray(4, np.uint32)}
        chunk_per_view = max(1, min(n_per_view, 4096))
        prof = {"emit": 0.0, "transmit": 0.0, "camera": 0.0} if s.profile else None
        mark = [0.0]

        def lap(name: str) -> None:
            if prof is not None:
                nvrtc.synchronize()
                now = time.perf_counter()
                prof[name] += now - mark[0]
                mark[0] = now
        for g0 in range(0, n_views, G):
            g1 = min(n_views, g0 + G)
            ng = g1 - g0
            vt = np.zeros((ng, 4), np.float32)
            b = np.deg2rad(angles[g0:g1])
            vt[:, 0], vt[:, 1], vt[:, 2] = np.sin(b), np.cos(b), radii[g0:g1]
            views_t = nvrtc.DeviceArray.from_numpy(vt)
            img_t.zero()
            params = self._params(views_t, img_t, spec_t, stats_t, src, lines_t, ng, stream_id)
            if comp_on:
                comp_t.zero()
                params.comp, params.spec_parts = comp_t.ptr, parts_t.ptr
            held_c = None
            spec_params = None
            if tabulated and int(s.table_spectrum_every) > 0:  # the spectrum: the full camera, spectra only
                spec_params = Params.from_buffer_copy(params)
                spec_params.arf_on, spec_params.arf_spec_every = 1, int(s.table_spectrum_every)
            remaining = n_per_view
            held, since = None, 0  # the image summed on the host in double precision, histories per view since
            if wave:
                k_cap = max(1, int(self._rec["cap"]) // (per_hist * ng))
            while remaining > 0:
                k = min(remaining, chunk_per_view, k_cap) if wave else min(remaining, chunk_per_view)
                n = k * ng
                ts = mark[0] = time.perf_counter()
                if wave:
                    self._rec["ctr"].zero()
                    self.k_emit(self.n_blocks_emit, BLOCK, [params, ctypes.c_uint64(h0), ctypes.c_uint64(n)])
                    lap("emit")
                    if medium:
                        self.k_fd_transmit(self.n_blocks_tr, 256, [params, ctypes.c_uint64(h0)])
                    lap("transmit")
                    if tabulated:
                        self.k_fd_table(self.n_blocks, BLOCK, [params, tq, ctypes.c_uint64(h0)], shared=shared)
                        if spec_params is not None:
                            self.k_fd_spec(self.n_blocks, BLOCK, [spec_params, ctypes.c_uint64(h0)])
                    else:
                        (self.k_fd_arf if arf else self.k_fd_camera)(self.n_blocks, BLOCK,
                                                                      [params, ctypes.c_uint64(h0)], shared=shared)
                    if arf and params.arf_spec_every > 0:
                        self.k_fd_spec(self.n_blocks, BLOCK, [params, ctypes.c_uint64(h0)])
                    ctr = self._rec["ctr"].numpy()
                    if ctr[3]:
                        raise RuntimeError("detection-photon queue overflow (record_budget_bytes too small)")
                else:
                    self.kernel(self.n_blocks, BLOCK, [params, ctypes.c_uint64(h0), ctypes.c_uint64(n)], shared=shared)
                nvrtc.synchronize()
                lap("camera")
                dt = time.perf_counter() - ts
                h0 += n
                remaining -= k
                done_hist += n
                if dt > 0:
                    chunk_per_view = int(max(1, min(4 * chunk_per_view, chunk_per_view * s.launch_seconds / dt)))
                # never beyond what one launch can take (queue capacity) or what is left to do
                chunk_per_view = min(chunk_per_view, k_cap if wave else n_per_view, n_per_view, flush_every)
                since += k
                if since >= flush_every and remaining > 0:
                    part = img_t.numpy()[:ng].astype(np.float64)
                    held = part if held is None else held + part
                    img_t.zero()
                    if comp_on:
                        part = comp_t.numpy()[:ng].astype(np.float64)
                        held_c = part if held_c is None else held_c + part
                        comp_t.zero()
                    since = 0
                if progress:
                    progress(done_hist / all_hist, f"{done_hist:.3g}/{all_hist:.3g} histories")
            out = img_t.numpy()[:ng]
            if held is not None:
                out = held + out
            total[g0:g1] = out[:, :, 0]
            scatter[g0:g1] = out[:, :, 1]
            if comp_on:
                out_c = comp_t.numpy()[:ng]
                components[g0:g1] = out_c if held_c is None else held_c + out_c
            views_t.free()
        inv = 1.0 / n_per_view
        total *= inv
        scatter *= inv
        spectra = spec_t.numpy().astype(np.float64).sum(axis=0) * inv / n_views
        spectra_parts = None
        if comp_on:
            components *= inv
            spectra_parts = parts_t.numpy().astype(np.float64).sum(axis=0) * inv / n_views
        stats = stats_t.numpy()
        var = stats[:, 1] * inv * inv
        stats = stats * inv / n_views
        for a in (img_t, spec_t, stats_t, comp_t, parts_t, *lines_t, src.get("idx"), src.get("prob"), src.get("alias"),
                  src.get("sh_cdf")):
            if a is not None:
                a.free()
        return RunResult(total=total, scatter=scatter, spectra=spectra, stats=stats, var_total=var,
                         n_per_view=int(n_per_view), n_views=int(n_views), elapsed_s=time.time() - t0,
                         kernel_s=prof, components=components, spectra_parts=spectra_parts)


def wave_ok(s: Settings) -> bool:
    return s.pipeline == "wavefront"


def run_test_kernel(name: str, params: Params, *args, n: int = 1, block: int = 128) -> None:
    get_module().function(name)((n + block - 1) // block, block, [params, *args])
