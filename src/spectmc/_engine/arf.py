"""Tabulated camera response (ARF): the collimator and detector transport done once per camera and window
set, then reused by every run (``Settings.camera_model = "arf"``).

WHAT IS TABULATED (all from the engine's own camera code, so the physics is the transport model's):

    U(theta, phi, mu)   probability that a photon entering the collimator face at polar angle theta and lattice
                        azimuth phi crosses it without touching lead (G, the geometric part) or through lead without
                        a collision: <exp(-mu * lead path)> over 65536 entry points of one lattice cell (R2
                        low-discrepancy set), from the hexagonal lattice geometry (no Monte Carlo noise). mu = the
                        lead's attenuation at the photon's own energy; the through-lead part is interpolated in log
                        between mu nodes (exact for a single path length).
    detector response   per (E, theta), for a photon leaving the collimator back face: the full 2D distribution of the
                        detected event's centroid around the exit point (air gap, cover, crystal, backscatter
                        compartment, energy and intrinsic blur) in every channel (below).
    collided response   per (E, theta, phi), for a photon that collides in the lead (weight 1 - U): the full 2D
                        distribution of everything detected from it (collimator scatter, lead x-rays, then the
                        detector) around its entry point, in the lattice frame; stored conditional on the collision.

ENERGY CHANNELS: a deposit that lost a FIXED amount of the incident energy (none: full absorption, including
Rayleigh-only paths through the lead; one crystal K x-ray: the escape peaks) is kept in its own channel without a
window share; the run gives it the Gaussian window shares (erf) at the photon's own energy, so the photopeak and its
tails are exact in energy. Every other deposit (partial absorption, backscatter, collimator Compton scatter, lead
x-rays) carries its tabulated window shares, which vary smoothly with the incident energy.

TOTALS AND SHAPES: each response is stored as channel totals per photon on a fine grid (energy every
``*_total_step_sigma`` x the energy-resolution sigma, plus both sides of every K edge; collided theta every 0.5 deg
up to 8 deg, where collisions move from the back of the collimator to the front, and phi at 5 nodes) and as kernel
shapes on a coarse grid, each shape pooled from the fine nodes around it (tent weights). A shape node holds an alias
table over ``spatial_bins``^2 asinh-spaced bins (``s0_cm`` near the centre, about 2 asinh(smax / s0) / nb relative
width in the tails, ``smax_cm`` = the edge, offsets beyond it in the edge bins) of the channels' mean shape, and per
bin and channel the ratio of that channel's shape to it (float16 x a per-channel scale).

AT RUN TIME (kernel ``k_fd_arf``) a photon reaching the camera picks, for each response, a total node and a shape
node with the linear-interpolation weights of its (E, theta, phi) (unbiased for the interpolated tables), draws one
centroid from the shape node and scores every window there: w U (direct) or w (1 - U) (collided) x total x ratio.
The tables replace the collimator and detector random walk by its expectation; only the landing position is sampled.
Lattice symmetry folds phi into [0, 30] degrees.

Tables are cached in ``<cache>/arf/<key>.npz`` (``spectmc.cache``) (key = everything they depend on, including the
kernel source).
"""
from __future__ import annotations

import ctypes
import datetime
import hashlib
import json
import logging
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from . import device as nvrtc

log = logging.getLogger(__name__)

ARF_VERSION = 8
FWHM_TO_SIGMA = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
# collided phi nodes: the response peaks sharply at 0 (and 30) degrees at oblique incidence (photons along hole rows)
_PHI_COLL = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.5, 8.0, 10.0, 12.5, 15.0, 18.0, 21.0, 24.0, 27.0, 28.5, 30.0)
_THETA_COLL = tuple([0.5 * k for k in range(17)] + [float(k) for k in range(9, 17)] + [float(k) for k in range(20, 89, 4)])


@dataclass(frozen=True)
class ArfConfig:
    spatial_bins: int = 40
    s0_cm: float = 0.1
    smax_cm: float = 40.0
    # detector response: totals and shapes energy grids (x sigma), theta grid
    det_total_step_sigma: float = 0.75
    det_shape_step_sigma: float = 3.0
    theta_det_step_deg: float = 5.0
    theta_det_max_deg: float = 85.0
    photons_det: int = 1 << 18
    # collided response: totals on fine grids, shapes on coarse ones
    coll_total_step_sigma: float = 1.0  # the collided totals can double over ~2 sigma at oblique incidence
    coll_shape_step_sigma: float = 4.0
    theta_coll_deg: tuple[float, ...] = _THETA_COLL
    phi_coll_deg: tuple[float, ...] = _PHI_COLL
    theta_coll_shape_deg: tuple[float, ...] = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 11.0, 16.0, 24.0, 36.0, 50.0,
                                               70.0, 88.0)
    phi_coll_shape_n: int = 2
    photons_coll: int = 1 << 21  # a collided photon is detected in a given window with probability ~1e-4
    # uncollided transmission
    theta_unc_split_deg: float = 12.0
    theta_unc_fine_deg: float = 0.1
    theta_unc_coarse_deg: float = 0.5
    theta_unc_max_deg: float = 89.5
    phi_unc_step_deg: float = 0.5
    mu_min_cm: float = 0.1
    mu_max_cm: float = 1000.0
    n_mu: int = 256  # at most 512
    unc_side: int = 256  # entry points per (theta, phi): unc_side^2
    spectrum_every: int = 16  # spectra: the full camera for 1 in N photons
    seed: int = 20261017


@dataclass
class ArfTables:
    """Host arrays (see the module docstring); ``upload`` puts them on the GPU, ``set_params`` fills Params."""

    cfg: ArfConfig
    key: str
    losses: np.ndarray  # [nx] keV: the fixed energy losses of the extra channels (0 = full absorption)
    theta_unc: np.ndarray  # [ntU] deg
    n_unc_fine: int
    phi_unc: np.ndarray  # [npU] deg
    mu: np.ndarray  # [nmu] 1/cm
    unc: np.ndarray  # [ntU, npU, 1 + nmu]
    e_det: np.ndarray  # [nE] keV
    theta_det: np.ndarray  # [ntD] deg
    det_total: np.ndarray  # [nE, ntD, nch] per photon at the back face
    e_det_shape: np.ndarray  # [nES]
    det_prob: np.ndarray  # [nES * ntD, nb^2] float32
    det_alias: np.ndarray  # uint16
    det_ratio: np.ndarray  # [nES * ntD, nb^2, nch] float16
    det_scale: np.ndarray  # [nES * ntD, nch]
    e_coll: np.ndarray  # [nEC]
    theta_coll: np.ndarray  # [ntC]
    phi_coll: np.ndarray  # [npC]
    coll_total: np.ndarray  # [nEC, ntC, npC, nch] per collided photon
    e_coll_shape: np.ndarray
    theta_coll_shape: np.ndarray
    phi_coll_shape: np.ndarray
    coll_prob: np.ndarray
    coll_alias: np.ndarray
    coll_ratio: np.ndarray
    coll_scale: np.ndarray
    build_seconds: float = 0.0
    label: dict = field(default_factory=dict)  # what the tables are for: camera, collimator, crystal, windows, ...
    created: str = ""
    dev: dict = field(default_factory=dict)

    _ARRAYS = ("losses", "theta_unc", "phi_unc", "mu", "unc", "e_det", "theta_det", "det_total", "e_det_shape",
               "det_prob", "det_alias", "det_scale", "e_coll", "theta_coll", "phi_coll", "coll_total", "e_coll_shape",
               "theta_coll_shape", "phi_coll_shape", "coll_prob", "coll_alias", "coll_scale")

    @property
    def nbytes(self) -> int:
        return int(sum(a.nbytes for a in (self.unc, self.det_total, self.det_prob, self.det_alias, self.det_ratio,
                                          self.det_scale, self.coll_total, self.coll_prob, self.coll_alias,
                                          self.coll_ratio, self.coll_scale)))

    def upload(self) -> None:
        self.free()
        up = lambda a, dt=None: nvrtc.DeviceArray.from_numpy(np.ascontiguousarray(a if dt is None else a.astype(dt)))
        f = np.float32
        self.dev = {"U": up(self.unc, f), "E": up(self.e_det, f), "Dt": up(self.det_total, f), "ES": up(self.e_det_shape, f),
                    "Dp": up(self.det_prob), "Da": up(self.det_alias), "Dx": up(self.det_ratio.view(np.uint16)),
                    "Ds": up(self.det_scale), "EC": up(self.e_coll, f), "tC": up(self.theta_coll, f),
                    "Ct": up(self.coll_total, f), "pC": up(self.phi_coll, f), "ESC": up(self.e_coll_shape, f), "tSC": up(self.theta_coll_shape, f),
                    "Cp": up(self.coll_prob), "Ca": up(self.coll_alias), "Cx": up(self.coll_ratio.view(np.uint16)),
                    "Cs": up(self.coll_scale)}

    def free(self) -> None:
        for a in self.dev.values():
            a.free()
        self.dev = {}

    def set_params(self, p) -> None:
        d = self.dev
        _set_grid(p, self)
        _set_losses(p, self.losses)
        p.arf_on = 1
        p.arf_spec_every = int(self.cfg.spectrum_every)
        p.arf_rr = float(p.rr_w)
        p.arf_U = d["U"].ptr
        p.arf_E, p.arf_nE, p.arf_Dt = d["E"].ptr, int(self.e_det.size), d["Dt"].ptr
        p.arf_ES, p.arf_nES = d["ES"].ptr, int(self.e_det_shape.size)
        p.arf_Dp, p.arf_Da, p.arf_Dx, p.arf_Ds = d["Dp"].ptr, d["Da"].ptr, d["Dx"].ptr, d["Ds"].ptr
        p.arf_EC, p.arf_nEC, p.arf_tC, p.arf_Ct = d["EC"].ptr, int(self.e_coll.size), d["tC"].ptr, d["Ct"].ptr
        p.arf_pC = d["pC"].ptr
        p.arf_ESC, p.arf_nESC = d["ESC"].ptr, int(self.e_coll_shape.size)
        p.arf_tSC = d["tSC"].ptr
        p.arf_Cp, p.arf_Ca, p.arf_Cx, p.arf_Cs = d["Cp"].ptr, d["Ca"].ptr, d["Cx"].ptr, d["Cs"].ptr

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {k: getattr(self, k) for k in self._ARRAYS}
        arrays["det_ratio"] = self.det_ratio.view(np.uint16)
        arrays["coll_ratio"] = self.coll_ratio.view(np.uint16)
        meta = {"cfg": asdict(self.cfg), "key": self.key, "n_unc_fine": self.n_unc_fine,
                "build_seconds": self.build_seconds, "version": ARF_VERSION, "label": self.label,
                "created": self.created, "nbytes": self.nbytes,
                "e_range_keV": [float(self.e_det[0]), float(self.e_det[-1])]}
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez(tmp, meta=np.array(json.dumps(meta)), **arrays)
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "ArfTables":
        with np.load(path) as z:
            meta = json.loads(str(z["meta"]))
            a = {k: z[k] for k in z.files if k != "meta"}
        if meta.get("version") != ARF_VERSION:
            raise ValueError(f"ARF table version {meta.get('version')} != {ARF_VERSION}")
        cfgd = {k: tuple(v) if isinstance(v, list) else v for k, v in meta["cfg"].items()}
        a["det_ratio"] = a["det_ratio"].view(np.float16)
        a["coll_ratio"] = a["coll_ratio"].view(np.float16)
        return cls(cfg=ArfConfig(**cfgd), key=meta["key"], n_unc_fine=int(meta["n_unc_fine"]),
                   build_seconds=float(meta.get("build_seconds", 0.0)), label=dict(meta.get("label") or {}),
                   created=str(meta.get("created", "")), **a)


def _set_losses(p, losses) -> None:
    losses = np.asarray(losses, float)
    if losses.size > 4:
        raise ValueError("at most 4 fixed-loss channels")
    p.arf_nx = int(losses.size)
    for k in range(4):
        p.arf_dx[k] = float(losses[k]) if k < losses.size else 0.0


def crystal_losses(engine) -> np.ndarray:
    """Fixed energy losses with their own channel: 0 (full absorption), then each K x-ray of the crystal's elements
    (escape peaks), as the transport emits them (Ka, Kb per element), at most 4."""
    T, c = engine.tables, engine.camera
    out = [0.0]
    if c.xrays_crystal:
        m = T.index(c.crystal_material)
        for j in range(T.xray.shape[1]):
            if T.xray[m, j, 0] > 0:
                out += [float(T.xray[m, j, 5]), float(T.xray[m, j, 6])]
    return np.array(out[:4], float)


def _set_grid(p, t) -> None:
    c = t.cfg
    p.arf_nb, p.arf_s0 = int(c.spatial_bins), float(c.s0_cm)
    p.arf_A = float(math.asinh(c.smax_cm / c.s0_cm))
    p.arf_ntU1, p.arf_ntU = int(t.n_unc_fine), int(t.theta_unc.size)
    p.arf_tUb = float(t.theta_unc[t.n_unc_fine - 1])
    p.arf_tUd1, p.arf_tUd2 = float(c.theta_unc_fine_deg), float(c.theta_unc_coarse_deg)
    p.arf_npU, p.arf_pUd = int(t.phi_unc.size), float(c.phi_unc_step_deg)
    p.arf_nmu = int(t.mu.size)
    p.arf_lmu0 = float(math.log(t.mu[0]))
    p.arf_dlmu = float(math.log(t.mu[1] / t.mu[0]))
    p.arf_ntD, p.arf_tDd = int(t.theta_det.size), float(c.theta_det_step_deg)
    p.arf_ntC, p.arf_npC = int(t.theta_coll.size), int(t.phi_coll.size)
    p.arf_ntSC, p.arf_npSC = int(t.theta_coll_shape.size), int(t.phi_coll_shape.size)
    p.arf_pSCd = float(t.phi_coll_shape[1] - t.phi_coll_shape[0])


@dataclass
class _Grid:
    cfg: ArfConfig
    theta_unc: np.ndarray
    n_unc_fine: int
    phi_unc: np.ndarray
    mu: np.ndarray
    e_det: np.ndarray
    theta_det: np.ndarray
    e_det_shape: np.ndarray
    e_coll: np.ndarray
    theta_coll: np.ndarray
    phi_coll: np.ndarray
    e_coll_shape: np.ndarray
    theta_coll_shape: np.ndarray
    phi_coll_shape: np.ndarray


def energy_nodes(e_lo: float, e_hi: float, fwhm: Callable[[float], float], step_sigma: float,
                 edges: list[float]) -> np.ndarray:
    """Nodes from e_lo to e_hi every step_sigma x sigma(E), and both sides of every K edge in between."""
    e = [float(e_lo)]
    while e[-1] < e_hi:
        s = max(float(fwhm(e[-1])) * FWHM_TO_SIGMA, 0.25)
        e.append(e[-1] + step_sigma * s)
    e[-1] = max(e[-1], float(e_hi))
    for k in edges:
        if e_lo < k < e_hi:
            e += [k - 0.02, k + 0.02]
    return np.unique(np.round(np.array(e, float), 4))


def make_grid(cfg: ArfConfig, e_lo: float, e_hi: float, fwhm, edges) -> _Grid:
    if len(cfg.phi_coll_deg) < 2 or cfg.phi_coll_shape_n < 2:
        raise ValueError("phi grids need at least 2 nodes (0 and 30 degrees)")
    th1 = np.arange(0.0, cfg.theta_unc_split_deg + 1e-9, cfg.theta_unc_fine_deg)
    th2 = np.arange(th1[-1] + cfg.theta_unc_coarse_deg, cfg.theta_unc_max_deg + 1e-9, cfg.theta_unc_coarse_deg)
    en = lambda s: energy_nodes(e_lo, e_hi, fwhm, s, edges)
    return _Grid(cfg=cfg, theta_unc=np.concatenate([th1, th2]), n_unc_fine=int(th1.size),
                 phi_unc=np.arange(0.0, 30.0 + 1e-9, cfg.phi_unc_step_deg),
                 mu=np.geomspace(cfg.mu_min_cm, cfg.mu_max_cm, cfg.n_mu),
                 e_det=en(cfg.det_total_step_sigma),
                 theta_det=np.arange(0.0, cfg.theta_det_max_deg + 1e-9, cfg.theta_det_step_deg),
                 e_det_shape=en(cfg.det_shape_step_sigma), e_coll=en(cfg.coll_total_step_sigma),
                 theta_coll=np.asarray(cfg.theta_coll_deg, float), phi_coll=np.asarray(cfg.phi_coll_deg, float),
                 e_coll_shape=en(cfg.coll_shape_step_sigma),
                 theta_coll_shape=np.asarray(cfg.theta_coll_shape_deg, float),
                 phi_coll_shape=np.linspace(0.0, 30.0, cfg.phi_coll_shape_n))


def unc_interp(t, unc: np.ndarray, th, ph, mu) -> np.ndarray:
    """Host copy of the kernel's U interpolation (arf_unc)."""
    th, ph, mu = (np.asarray(a, float) for a in (th, ph, mu))
    c = t.cfg
    nf = t.n_unc_fine
    tub = t.theta_unc[nf - 1]
    x = np.where(th < tub, th / c.theta_unc_fine_deg, nf - 1 + (th - tub) / c.theta_unc_coarse_deg)
    x = np.clip(x, 0, t.theta_unc.size - 1 - 1e-9)
    it = np.minimum(x.astype(int), t.theta_unc.size - 2)
    ft = x - it
    xp = np.clip(ph / c.phi_unc_step_deg, 0, t.phi_unc.size - 1 - 1e-9)
    ip = np.minimum(xp.astype(int), t.phi_unc.size - 2)
    fp = xp - ip
    xm = np.clip((np.log(mu) - math.log(t.mu[0])) / math.log(t.mu[1] / t.mu[0]), 0, t.mu.size - 1 - 1e-9)
    im = np.minimum(xm.astype(int), t.mu.size - 2)
    fm = xm - im
    g, lpen, lin, allok = 0.0, 0.0, 0.0, True
    for a in (0, 1):
        for b in (0, 1):
            wab = (ft if a else 1 - ft) * (fp if b else 1 - fp)
            row = unc[it + a, ip + b]
            g0 = row[..., 0]
            p0 = np.take_along_axis(row, (1 + im)[..., None], -1)[..., 0] - g0
            p1 = np.take_along_axis(row, (2 + im)[..., None], -1)[..., 0] - g0
            ok = (p0 > 1e-30) & (p1 > 1e-30)
            with np.errstate(divide="ignore", invalid="ignore"):
                lp = (1 - fm) * np.log(np.where(ok, p0, 1.0)) + fm * np.log(np.where(ok, p1, 1.0))
            pen = np.where(ok, np.exp(lp), np.maximum((1 - fm) * p0 + fm * p1, 0.0))
            g = g + wab * g0
            lpen = lpen + wab * lp
            lin = lin + wab * pen
            allok = allok & ok
    return np.clip(g + np.where(allok, np.exp(lpen), lin), 0.0, 1.0)


def _tent(grid: np.ndarray, x: float) -> list[tuple[int, float]]:
    """Linear-interpolation (tent) weights of x on a sorted grid: [(node, weight)]."""
    if grid.size == 1 or x <= grid[0]:
        return [(0, 1.0)]
    if x >= grid[-1]:
        return [(grid.size - 1, 1.0)]
    i = int(np.searchsorted(grid, x, side="right") - 1)
    f = (x - grid[i]) / (grid[i + 1] - grid[i])
    return [(i, 1.0 - f), (i + 1, f)]


def _alias_rows(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from .engine import alias_table

    prob = np.ones(q.shape, np.float32)
    alias = np.zeros(q.shape, np.uint16)
    alias[:] = np.arange(q.shape[1], dtype=np.uint16)
    for i in range(q.shape[0]):
        if q[i].sum() > 0:
            p, a = alias_table(np.maximum(q[i], 0.0) + 1e-30 * (q[i] <= 0))
            prob[i], alias[i] = p, a.astype(np.uint16)
    return prob, alias


def _shapes(acc: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pooled histograms [nodes, nch, nb^2] -> alias over the channels' mean shape, fp16 ratios [nodes, nb^2, nch]
    of each channel's shape to it (mean 1 under the alias distribution) with per-channel scales."""
    tot = acc.sum(-1)
    act = tot > 0
    S = np.where(act[..., None], acc / np.where(act, tot, 1.0)[..., None], 0.0)
    na = act.sum(-1)
    q = S.sum(1) / np.maximum(na, 1)[:, None]
    q[na == 0] = 1.0 / acc.shape[-1]
    r = np.where(q[:, None, :] > 0, S / np.where(q > 0, q, 1.0)[:, None, :], 0.0)
    scale = r.max(-1)
    rs = (r / np.where(scale > 0, scale, 1.0)[..., None]).astype(np.float16)
    prob, alias = _alias_rows(q)
    return prob, alias, np.ascontiguousarray(rs.transpose(0, 2, 1)), scale.astype(np.float32)


def cache_key(camera, settings, material_names, T, e_lo: float, e_hi: float, cfg: ArfConfig) -> str:
    """Everything the tables depend on (host data only): the camera model without the matrix and crystal size (the
    tables are translation invariant), windows, energy range, physics switches, the camera materials' interaction
    tables, the generation code."""
    from .engine import kernel_source

    c, s = camera, settings
    cam = {k: v for k, v in asdict(c).items() if k not in ("pixel_cm", "n_r", "n_z", "half_u_cm", "half_v_cm",
                                                         "collimator_extent")}
    if c.energy_resolution is not None:  # a tabulated one by a digest of its values
        cam["energy_resolution"] = c.energy_resolution.key()
    mats = [n for n in material_names if n in c.materials()]
    h = hashlib.sha256()
    h.update(json.dumps({"v": ARF_VERSION, "cfg": asdict(cfg), "camera": cam, "windows": list(map(list, s.windows)),
                         "e": [round(e_lo, 4), round(e_hi, 4)], "pair": s.pair_production, "xray_yield": s.xray_yield,
                         "xray_split": s.xray_split, "materials": mats},
                        sort_keys=True, default=str).encode())
    rows = [list(material_names).index(n) for n in mats]
    for a in (T.xs, T.nc, T.nr, T.sz, T.f2, T.ray_cum, T.xray, T.xray_rest):
        h.update(np.ascontiguousarray(np.asarray(a)[rows]).tobytes())
    h.update(np.ascontiguousarray(T.ray_x2).tobytes())
    src = kernel_source()  # the generation physics; the run-time scoring code does not change the tables
    a, b = src.find("// ARF-RUNTIME-BEGIN"), src.find("// ARF-RUNTIME-END")
    h.update((src[:a] + src[b:] if 0 <= a < b else src).encode())
    return h.hexdigest()[:24]


def cache_dir(override: str | Path | None = None) -> Path:
    if override:
        return Path(override)
    from ..cache import cache_dir as root

    return root() / "arf"


# Build time: collimator chains dominate, about 7.8e-13 s per chain and keV of the highest line on the RTX 5090
# (Ac-225 SY-HE, 9 windows, up to 2563 keV: 1.7e11 chains in 346 s; Lu-177 SY-ME up to 326 keV: 3.5e10 in ~9 s)
_CHAIN_S_PER_KEV = 7.8e-13


def estimate_seconds(cfg: ArfConfig, e_lo: float, e_hi: float, fwhm, edges=()) -> float:
    g = make_grid(cfg, e_lo, e_hi, fwhm, list(edges))
    chains = g.e_coll.size * g.theta_coll.size * g.phi_coll.size * cfg.photons_coll
    det = g.e_det.size * g.theta_det.size * cfg.photons_det
    return 5.0 + chains * _CHAIN_S_PER_KEV * e_hi + det * 2e-9


def status(camera, settings, material_names, T, e_lo: float, e_hi: float, cfg: ArfConfig | None = None,
           cache: str | Path | None = None) -> dict:
    """{"ready", "key", "path", "estimate_s", "meta"}: whether the tables for this camera, these windows and this
    energy range are cached (host data only, no GPU)."""
    cfg = cfg or ArfConfig()
    key = cache_key(camera, settings, material_names, T, e_lo, e_hi, cfg)
    path = cache_dir(cache) / f"{key}.npz"
    out = {"ready": path.exists(), "key": key, "path": str(path), "meta": None, "estimate_s": None}
    if out["ready"]:
        out["meta"] = read_meta(path)
        out["ready"] = out["meta"] is not None and out["meta"].get("version") == ARF_VERSION
    if not out["ready"] and camera.energy_resolution is not None:
        edges = sorted({float(e) for e in T.xray[:, :, 0].ravel() if e > 0})
        out["estimate_s"] = estimate_seconds(cfg, e_lo, e_hi, camera.energy_resolution.fwhm_keV, edges)
    return out


def duration_text(seconds: float | None) -> str:
    s = float(seconds or 0.0)
    return f"{max(s, 1):.0f} s" if s < 90 else f"{s / 60:.0f} min" if s < 5400 else f"{s / 3600:.1f} h"


def crystal_text(cm: float) -> str:
    """Crystal thickness as the vendors quote it (3/8 in, 5/8 in, ...)."""
    inch = float(cm) / 2.54
    for frac, txt in ((0.375, "3/8"), (0.5, "1/2"), (0.625, "5/8"), (0.75, "3/4"), (1.0, "1")):
        if abs(inch - frac) < 2e-3:
            return f"{txt} in"
    return f"{inch:.3g} in"


def read_meta(path: str | Path) -> dict | None:
    try:
        with np.load(path) as z:
            return json.loads(str(z["meta"]))
    except Exception:  # noqa: BLE001 - unreadable or partial file
        return None


def list_tables(cache: str | Path | None = None) -> list[dict]:
    """Every cached table set: key, file, size, build time, creation time and what it is for (label)."""
    out = []
    for f in sorted(cache_dir(cache).glob("*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        m = read_meta(f)
        if m is None:
            continue
        out.append({"key": m.get("key", f.stem), "path": str(f), "MB": f.stat().st_size / 1e6,
                    "build_seconds": m.get("build_seconds"), "created": m.get("created"),
                    "version": m.get("version"), "current": m.get("version") == ARF_VERSION,
                    "e_range_keV": m.get("e_range_keV"), "label": m.get("label") or {}})
    return out


def _mu_coll(engine, e) -> np.ndarray:
    T, c = engine.tables, engine.camera
    m = T.index(c.collimator_material)
    rho = float(engine.materials[m].density_g_cm3)
    tot = T.xs[m].sum(axis=0).astype(np.float64)
    x = np.maximum(np.asarray(e, float), 0.0) / T.e_step
    i = np.minimum(x.astype(int), T.n_e - 2)
    f = np.where(x.astype(int) > T.n_e - 2, 1.0, x - i)
    return rho * (tot[i] + f * (tot[i + 1] - tot[i]))


def build(engine, e_lo: float, e_hi: float, cfg: ArfConfig | None = None, cache: str | Path | None = None,
          progress: Callable[[float, str], None] | None = None, label: dict | None = None) -> ArfTables:
    """Load the tables for ``engine``'s camera and windows from the cache, or generate them (GPU)."""
    cfg = cfg or ArfConfig()
    c = engine.camera
    if not c.collimator or c.geometric_only:
        raise ValueError("camera_model 'arf' needs the full collimator model (penetration and scatter)")
    if c.energy_resolution is None:
        raise ValueError("camera_model 'arf' needs an energy resolution model")
    key = cache_key(engine.camera, engine.settings, engine.material_names, engine.tables, e_lo, e_hi, cfg)
    path = cache_dir(cache) / f"{key}.npz"
    if path.exists():
        try:
            t = ArfTables.load(path)
            log.info("ARF: %s from the cache (%.0f MB)", path.name, t.nbytes / 1e6)
            return t
        except Exception as exc:  # a broken or outdated file is rebuilt
            log.warning("ARF: %s unreadable (%s), rebuilding", path, exc)
    t0 = time.time()
    T = engine.tables
    edges = sorted({float(e) for e in T.xray[:, :, 0].ravel() if e > 0})
    g = make_grid(cfg, e_lo, e_hi, c.energy_resolution.fwhm_keV, edges)
    n_win, nb2 = len(engine.settings.windows), cfg.spatial_bins ** 2
    losses = crystal_losses(engine)
    n_ch = n_win + losses.size
    say = progress or (lambda f, m: None)
    mod = engine.mod
    dummy = nvrtc.DeviceArray(4, np.float32)
    views = nvrtc.DeviceArray.from_numpy(np.array([[0.0, 1.0, 30.0, 0.0]], np.float32))
    p = engine._params(views, None, None, None, {}, (dummy, dummy), 1, 0)
    p.half_u = p.half_v = 1e4  # laterally infinite crystal: the responses are translation invariant
    p.coll_finite = 0
    p.split_w = 0.0  # one chain per launched photon
    p.rr_w = 1e-4
    p.win_erf = 1
    p.seed_lo, p.seed_hi = cfg.seed & 0xFFFFFFFF, 0x5EED0A2F
    _set_grid(p, g)
    _set_losses(p, losses)
    p.arf_on = 0

    # uncollided transmission (geometry only)
    tp = np.array([(a, b) for a in g.theta_unc for b in g.phi_unc], np.float32)
    mus = nvrtc.DeviceArray.from_numpy(g.mu.astype(np.float32))
    k_unc = mod.function("k_arf_unc")
    unc = np.zeros((tp.shape[0], 1 + g.mu.size), np.float32)
    out = nvrtc.DeviceArray((min(512, tp.shape[0]), 1 + g.mu.size), np.float32)
    for a in range(0, tp.shape[0], 512):
        b = min(tp.shape[0], a + 512)
        tpd = nvrtc.DeviceArray.from_numpy(tp[a:b])
        k_unc(b - a, 256, [p, tpd, mus, ctypes.c_int(g.mu.size), ctypes.c_int(cfg.unc_side), out])
        unc[a:b] = out.numpy()[:b - a]
        tpd.free()
    out.free()
    mus.free()
    unc = unc.reshape(g.theta_unc.size, g.phi_unc.size, 1 + g.mu.size)
    say(0.02, "ARF: collimator transmission")

    def run_nodes(kname: str, nodes: np.ndarray, n_per: int, gen: int, frac0: float, frac1: float, label: str,
                  sink: Callable[[np.ndarray, int], None]) -> None:
        """Tally every node (per launched photon) and hand each batch to ``sink(H, first_node)``."""
        k = mod.function(kname)
        batch = int(max(1, min(nodes.shape[0], 160e6 // (n_ch * nb2 * 4))))
        p.arf_gen = gen
        for a in range(0, nodes.shape[0], batch):
            b = min(nodes.shape[0], a + batch)
            nd = nvrtc.DeviceArray.from_numpy(nodes[a:b].astype(np.float32))
            tally = nvrtc.DeviceArray((b - a, n_ch, nb2), np.float32)
            p.arf_tally = tally.ptr
            p.arf_gnodes, p.arf_gstride = nd.ptr, int(nodes.shape[1])
            total = (b - a) * n_per
            i0, chunk = 0, 1 << 20
            while i0 < total:
                n = min(chunk, total - i0)
                ts = time.perf_counter()
                k(nvrtc.multiprocessors() * 16, 128, [p, nd, ctypes.c_uint32(n_per), ctypes.c_uint64(i0),
                                                      ctypes.c_uint64(n), ctypes.c_uint64(a * n_per)])
                nvrtc.synchronize()
                dt = time.perf_counter() - ts
                i0 += n
                if dt > 0:
                    chunk = int(max(1 << 14, min(4 * chunk, chunk * 0.25 / dt)))
                done = (a * n_per + i0) / (nodes.shape[0] * n_per)
                say(frac0 + (frac1 - frac0) * done, f"ARF: {label} {100 * done:.0f} %")
            H = tally.numpy().astype(np.float64) / float(n_per)
            tally.free()
            nd.free()
            sink(H, a)

    # detector response: totals per (E, theta), shapes pooled over E onto the shape grid (same theta grid)
    ntD = g.theta_det.size
    det_nodes = np.array([(e, t) for e in g.e_det for t in g.theta_det], np.float32)
    det_total = np.zeros((det_nodes.shape[0], n_ch))
    det_acc = np.zeros((g.e_det_shape.size * ntD, n_ch, nb2))

    def det_sink(H, a):
        det_total[a:a + H.shape[0]] = H.sum(-1)
        for k in range(H.shape[0]):
            i, j = divmod(a + k, ntD)
            for s, wt in _tent(g.e_det_shape, g.e_det[i]):
                det_acc[s * ntD + j] += wt * H[k]

    run_nodes("k_arf_det", det_nodes, cfg.photons_det, 1, 0.02, 0.15, "detector", det_sink)
    det_prob, det_alias, det_ratio, det_scale = _shapes(det_acc)
    del det_acc

    # collided response: totals per (E, theta, phi) conditional on a collision, shapes pooled onto the coarse grid
    coll_nodes = np.array([(e, t, f) for e in g.e_coll for t in g.theta_coll for f in g.phi_coll], np.float32)
    one_u = 1.0 - unc_interp(g, unc, coll_nodes[:, 1], coll_nodes[:, 2], _mu_coll(engine, coll_nodes[:, 0]))
    coll_total = np.zeros((coll_nodes.shape[0], n_ch))
    ntS, npS = g.theta_coll_shape.size, g.phi_coll_shape.size
    coll_acc = np.zeros((g.e_coll_shape.size * ntS * npS, n_ch, nb2))

    def coll_sink(H, a):
        for k in range(H.shape[0]):
            m = a + k
            if one_u[m] > 1e-9:
                coll_total[m] = H[k].sum(-1) / one_u[m]
            e, th, ph = coll_nodes[m]
            for i, wi in _tent(g.e_coll_shape, e):
                for j, wj in _tent(g.theta_coll_shape, th):
                    for q, wq in _tent(g.phi_coll_shape, ph):
                        coll_acc[(i * ntS + j) * npS + q] += (wi * wj * wq) * H[k]

    run_nodes("k_arf_coll", coll_nodes, cfg.photons_coll, 2, 0.15, 0.98, "collimator", coll_sink)
    coll_prob, coll_alias, coll_ratio, coll_scale = _shapes(coll_acc)
    del coll_acc
    views.free()
    dummy.free()
    nE, nEC = g.e_det.size, g.e_coll.size
    t = ArfTables(cfg=cfg, key=key, losses=losses, theta_unc=g.theta_unc, n_unc_fine=g.n_unc_fine, phi_unc=g.phi_unc,
                  mu=g.mu, unc=unc, e_det=g.e_det, theta_det=g.theta_det,
                  det_total=det_total.reshape(nE, ntD, n_ch).astype(np.float32), e_det_shape=g.e_det_shape,
                  det_prob=det_prob, det_alias=det_alias, det_ratio=det_ratio, det_scale=det_scale,
                  e_coll=g.e_coll, theta_coll=g.theta_coll, phi_coll=g.phi_coll,
                  coll_total=coll_total.reshape(nEC, g.theta_coll.size, g.phi_coll.size, n_ch).astype(np.float32),
                  e_coll_shape=g.e_coll_shape, theta_coll_shape=g.theta_coll_shape, phi_coll_shape=g.phi_coll_shape,
                  coll_prob=coll_prob, coll_alias=coll_alias, coll_ratio=coll_ratio, coll_scale=coll_scale,
                  build_seconds=time.time() - t0, label=dict(label or {}),
                  created=datetime.datetime.now().isoformat(timespec="seconds"))
    try:
        t.save(path)
    except OSError as exc:
        log.warning("ARF: could not cache %s (%s)", path, exc)
    log.info("ARF: built %s in %.0f s (%d / %d energies, %.0f MB)", path.name, t.build_seconds, nE, nEC,
             t.nbytes / 1e6)
    say(1.0, "ARF: ready")
    return t
