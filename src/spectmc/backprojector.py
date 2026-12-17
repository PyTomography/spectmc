"""Back projection by Monte Carlo: the transpose of ``Simulator.project``, built once per system and applied fast.

What it is
    For each source, the camera's complete response to a voxel (its counts in every bin of every view and window, per
    decay) is simulated at a sparse lattice of grid points, every 8th voxel. A voxel between grid points takes the
    response of the grid points around it, shifted to the voxel's own detector bin and interpolated. Nothing is fitted
    and no analytic attenuation or point-spread model is involved: scatter in the patient, septal penetration and the
    down-scatter of higher emission lines are in the response because the simulation made it. Projections
    [window, view, r, z] go back to images [source, x, y, z]; each source's part is built and kept on its own.

How it is stored and applied
    * A response is tallied on a pyramid of detector cells around the voxel's bin (5 levels of 16 x 16 cells, the
      cells doubling in size per level), separately for photons that did and did not scatter in the patient.
    * Each part's responses are written as 16 principal components per window; a grid point and view keeps 16
      coefficients. The unscattered part is stored divided by the attenuation along the central ray of its grid
      point and multiplied by each voxel's own when applied (attenuation does not interpolate well).
    * Applying a view: correlate the projection with the component kernels once (the response moves with the voxel),
      then give every voxel the coefficients interpolated from its grid points.

Cost (128 views of 128 x 128 bins, a 128^3 grid, two windows of Lu-177, an RTX 5090): 18 s of simulation and 21 s of
compression to build, 67 MB to keep, 2.6 s per back projection. One window: 27 s, 34 MB, 1.5 s.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ._engine import device as nvrtc
from .cache import cache_dir
from .camera import digest

__all__ = ["BackProjector"]

N_LEVELS, CELLS = 5, 5 * 16 * 16  # the pyramid: level l has 16 x 16 cells of 2^l bins
VERSION = 1
DEV = nvrtc.TORCH_DEVICE  # "cuda" with an NVIDIA GPU; the CPU beside the Metal and CPU backends


# ---------------------------------------------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------------------------------------------
class _Geometry:
    """Voxel grid and views of a simulator (cm, bins)."""

    def __init__(self, sim):
        eng = sim._engine
        c, ph = eng.camera, eng.phantom
        self.pix, self.n_r, self.n_z = float(c.pixel_cm), int(c.n_r), int(c.n_z)
        self.vox = np.asarray(ph.voxel_cm, np.float64)
        self.corner = np.asarray(ph.corner_cm, np.float64)
        self.shape = tuple(int(s) for s in ph.density.shape)
        b = np.deg2rad(sim.angles_deg)
        self.sb, self.cb = np.sin(b), np.cos(b)
        self.R = sim.radii_mm / 10.0
        self.n_views = b.size
        n = self.shape[0]
        if abs(self.pix / self.vox[0] - 1.0) > 0.005 or (self.n_r, self.n_z) != (n, n):
            raise NotImplementedError("the back projector needs detector bins equal to the object's voxels")
        self.u0 = -(n // 4)            # lateral bins of a view's own frame: u0 .. u0 + n_u (the grid at any angle)
        self.n_u = n - 2 * self.u0

    def centre_cm(self, ijk: np.ndarray) -> np.ndarray:
        return self.corner + (np.asarray(ijk, np.float64) + 0.5) * self.vox

    def project(self, ijk: np.ndarray):
        """Bin coordinates rho_r [n_views, n], rho_z [n] and distance to the face D [n_views, n] of voxel centres."""
        x = self.centre_cm(ijk)
        rr = (-np.outer(self.cb, x[:, 0]) + np.outer(self.sb, x[:, 1])) / self.pix + 0.5 * self.n_r
        rz = x[:, 2] / self.pix + 0.5 * self.n_z
        D = self.R[:, None] - (np.outer(self.sb, x[:, 0]) + np.outer(self.cb, x[:, 1]))
        return rr, rz, D

    def linear(self, ijk: np.ndarray) -> np.ndarray:
        ijk = np.asarray(ijk, np.int64)
        return (ijk[:, 0] * self.shape[1] + ijk[:, 1]) * self.shape[2] + ijk[:, 2]


def _lattice(axes) -> np.ndarray:
    """Voxel indices [n, 3] of the lattice with per-axis voxel indices ``axes``."""
    grids = np.meshgrid(*[np.asarray(a, np.int64) for a in axes], indexing="ij")
    return np.stack([g.ravel() for g in grids], axis=1)


def _cubic(f):
    """Catmull-Rom weights of the 4 samples around a point at fraction f between the middle two."""
    return [-0.5 * f ** 3 + f ** 2 - 0.5 * f, 1.5 * f ** 3 - 2.5 * f ** 2 + 1.0,
            -1.5 * f ** 3 + 2.0 * f ** 2 + 0.5 * f, 0.5 * f ** 3 - 0.5 * f ** 2]


# ---------------------------------------------------------------------------------------------------------------
# The lines that matter per window
# ---------------------------------------------------------------------------------------------------------------
def _line_groups(p, s, mu):
    """The effective lines of one window: (c, mu) with c = p x sensitivity. Entry 0 is the window's strongest line;
    the others are merged into clusters of nearly equal mu (within 4 %). Lines below 1e-6 of the strongest are dropped."""
    c = np.asarray(p) * np.asarray(s)
    main = int(np.argmax(c))
    rest = sorted((i for i in range(c.size) if i != main and c[i] > 1e-6 * c[main]), key=lambda i: mu[i])
    ce, me, start = [c[main]], [mu[main]], None
    for i in rest:
        if start is not None and mu[i] <= start * 1.04:
            me[-1] = (me[-1] * ce[-1] + mu[i] * c[i]) / (ce[-1] + c[i])
            ce[-1] += c[i]
        else:
            ce.append(c[i])
            me.append(mu[i])
            start = mu[i]
    return np.array(ce), np.array(me)


# ---------------------------------------------------------------------------------------------------------------
# Attenuation along the central ray, for every voxel of a view
# ---------------------------------------------------------------------------------------------------------------
class _Attenuation:
    """A = sum over the window's lines of c exp(-mu tau), tau the areal density from the voxel to the camera along
    the view's normal, averaged over the collimator's acceptance cone (the centre ray and 8 rays at 0.6 of the
    cut-off angle), so that responses next to boundaries the rays run along keep their totals."""

    def __init__(self, sim, geo: _Geometry, cone: int = 8):
        self.geo, self.cone = geo, int(cone)
        self.vox, self.pix = float(geo.vox[0]), float(geo.pix)
        self.hd = self.vox
        half = 0.5 * self.vox * geo.shape[0] * np.sqrt(2.0)
        self.nD = int(np.ceil((float(geo.R.max()) + half) / self.hd))
        self.nD += self.nD % 2
        self.dens = torch.as_tensor(np.ascontiguousarray(sim._engine.phantom.density, np.float32), device=DEV)
        lt = sim.line_table()
        self.lines = [_line_groups(lt["p"], lt["s"][:, w], lt["mu"]) for w in range(len(sim.windows))]
        if self.cone:
            cam = sim._engine.camera
            acc = float(cam.hole_cm / cam.length_cm)
            ang = np.arange(self.cone) * 2.0 * np.pi / self.cone
            tl = np.concatenate([np.zeros((1, 2)), 0.6 * acc * np.stack([np.cos(ang), np.sin(ang)], 1)])
            wt = np.concatenate([[1.0 / 6.0], np.full(self.cone, 5.0 / 6.0 / self.cone)])
            NUc, nDc, nz = geo.n_u // 2, self.nD // 2, geo.shape[2]
            Dc = (np.arange(nDc) + 0.5) * 2 * self.hd
            su = np.rint(tl[:, :1] * Dc[None] / (2 * self.pix)).astype(np.int64)
            sz = np.rint(tl[:, 1:] * Dc[None] / self.pix).astype(np.int64)
            au, az = np.arange(NUc)[None, :, None], np.arange(nz)[None, :, None]
            tt = lambda a: torch.as_tensor(a, device=DEV)
            self.c_iu = tt(np.clip(au - su[:, None, :], 0, NUc - 1))[:, :, None, :]
            self.c_iz = tt(np.clip(az - sz[:, None, :], 0, nz - 1))[:, None, :, :]
            self.c_ju = tt(np.clip(au + su[:, None, :], 0, NUc - 1))[:, :, None, :]
            self.c_jz = tt(np.clip(az + sz[:, None, :], 0, nz - 1))[:, None, :, :]
            self.c_id = tt(np.arange(nDc))[None, None, None, :]
            self.c_it = tt(np.arange(tl.shape[0]))[:, None, None, None]
            self.c_w = torch.as_tensor(wt, dtype=torch.float32, device=DEV)[:, None, None, None]
            self.c_sec = torch.as_tensor(np.sqrt(1.0 + (tl ** 2).sum(1)), dtype=torch.float32, device=DEV)[:, None, None, None]

    # -- the object's grid <-> a view's own frame (lateral bin, slice, depth) ---------------------------------------
    def _grid_to_view(self, v):
        geo = self.geo
        sb, cb, R = float(geo.sb[v]), float(geo.cb[v]), float(geo.R[v])
        u = (torch.arange(geo.n_u, device=DEV, dtype=torch.float32) + geo.u0 + 0.5 - geo.n_r / 2.0) * self.pix
        D = (torch.arange(self.nD, device=DEV, dtype=torch.float32) + 0.5) * self.hd
        xw = (R - D)[None, :] * sb - u[:, None] * cb
        yw = (R - D)[None, :] * cb + u[:, None] * sb
        i = (xw - float(geo.corner[0])) / self.vox - 0.5
        j = (yw - float(geo.corner[1])) / self.vox - 0.5
        nx, ny = geo.shape[0], geo.shape[1]
        return torch.stack([2.0 * j / (ny - 1) - 1.0, 2.0 * i / (nx - 1) - 1.0], dim=-1)[None]

    def _grid_from_view(self, v):
        geo = self.geo
        sb, cb, R = float(geo.sb[v]), float(geo.cb[v]), float(geo.R[v])
        x = float(geo.corner[0]) + (torch.arange(geo.shape[0], device=DEV, dtype=torch.float32) + 0.5) * self.vox
        y = float(geo.corner[1]) + (torch.arange(geo.shape[1], device=DEV, dtype=torch.float32) + 0.5) * self.vox
        X, Y = x[:, None], y[None, :]
        ui = (-X * cb + Y * sb) / self.pix + geo.n_r / 2.0 - 0.5 - geo.u0
        di = (R - (X * sb + Y * cb)) / self.hd - 0.5
        return torch.stack([2.0 * di / (self.nD - 1) - 1.0, 2.0 * ui / (geo.n_u - 1) - 1.0], dim=-1)[None]

    @staticmethod
    def _turn(vol, grid):
        """vol [nx, ny, nz] -> [n_u, nz, nD] in the view's frame."""
        out = F.grid_sample(vol.permute(2, 0, 1)[None], grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        return out[0].permute(1, 0, 2)

    def amplitude(self, v):
        """-> [n_win, nx, ny, nz]."""
        rho = self._turn(self.dens, self._grid_to_view(v))                    # [n_u, nz, nD]
        tau = self.hd * (torch.cumsum(rho, 2) - 0.5 * rho)
        A = [sum(float(ci) * torch.exp(-float(mi) * tau) for ci, mi in zip(c, mu)) for c, mu in self.lines]
        if self.cone:
            rc = F.avg_pool2d(rho.permute(1, 0, 2)[None], 2)[0].permute(1, 0, 2)          # [n_u/2, nz, nD/2]
            rt = rc[self.c_iu, self.c_iz, self.c_id]                                      # sheared, one per tilted ray
            ct = (torch.cumsum(rt, 3) - 0.5 * rt) * (2.0 * self.hd)
            dtau = ct[self.c_it, self.c_ju, self.c_jz, self.c_id] * self.c_sec
            dtau = dtau - dtau[:1]                                                         # extra areal density
            for w, (c, mu) in enumerate(self.lines):
                mub = float((c * mu).sum() / c.sum())
                Fc = (self.c_w * torch.exp(-mub * dtau)).sum(0)                            # cone average / centre ray
                A[w] = A[w] * F.interpolate(Fc[None, None], size=tuple(rho.shape), mode="trilinear", align_corners=False)[0, 0]
        A = torch.stack(A)
        out = F.grid_sample(A.permute(0, 2, 1, 3), self._grid_from_view(v).expand(A.shape[0], -1, -1, -1),
                            mode="bilinear", padding_mode="zeros", align_corners=True)
        return out.permute(0, 2, 3, 1)


# ---------------------------------------------------------------------------------------------------------------
# Simulating the responses at the grid points
# ---------------------------------------------------------------------------------------------------------------
def _simulate_responses(sim, geo: _Geometry, nodes: np.ndarray, histories_per_grid_point: float, path: Path,
                        progress: Callable[[float, str], None], chunk: int = 256) -> float:
    """The responses of the grid points, per emitted photon: float32 [n_views, n_nodes, n_win, 2, CELLS] written to
    ``path`` (part 0 unscattered in the patient, 1 scattered). One Monte Carlo run per chunk of grid points: photons
    are emitted uniformly inside the grid points' voxels and every detection is tallied relative to the bin its
    emission voxel projects to. Returns the seconds of simulation."""
    eng = sim._engine
    n_views, n_win, n_nodes = geo.n_views, len(sim.windows), nodes.shape[0]
    if eng.group_size(n_views) != n_views:
        raise NotImplementedError("the back projector's build needs every view in one group of the engine")
    n_vox = int(np.prod(geo.shape))
    rr, rz, _ = geo.project(nodes)
    ref_r, ref_z = np.floor(rr).astype(np.int32), np.floor(rz).astype(np.int32)
    lin = geo.linear(nodes)
    vox = nvrtc.DeviceArray(int(eng.settings.record_budget_bytes // 40) + 1024, np.uint32)
    out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(n_views, n_nodes, n_win, 2, CELLS))
    seconds = 0.0
    try:
        for c0 in range(0, n_nodes, chunk):
            c1 = min(n_nodes, c0 + chunk)
            nc = c1 - c0
            mask = np.zeros(geo.shape, np.bool_)
            mask.ravel()[lin[c0:c1]] = True
            node_of = np.full(n_vox, -1, np.int32)
            node_of[lin[c0:c1]] = np.arange(nc, dtype=np.int32)
            ref = np.empty((n_views, nc, 2), np.int32)
            ref[:, :, 0] = ref_r[:, c0:c1]
            ref[:, :, 1] = ref_z[None, c0:c1]
            tally = nvrtc.DeviceArray((n_views, nc, n_win, 2, CELLS), np.float32)
            d_node, d_ref = nvrtc.DeviceArray.from_numpy(node_of), nvrtc.DeviceArray.from_numpy(ref)
            eng._op = {"nn": nc, "K": tally, "node": d_node, "ref": d_ref, "vox": vox}
            eng._bp = None
            eng._alias_key = None
            n_per_view = int(round(histories_per_grid_point * nc / n_views))
            try:
                r = eng.run(sim.lines, sim.angles_deg, sim.radii_mm / 10.0, n_per_view, occupancy=mask,
                            stream_id=9200 + c0 // chunk)
                out[:, c0:c1] = tally.numpy() * np.float32(nc / n_per_view)
            finally:
                eng._op = None
                for a in (tally, d_node, d_ref):
                    a.free()
            seconds += float(r.elapsed_s)
            progress(c1 / n_nodes, f"responses of {c1} of {n_nodes} grid points")
    finally:
        vox.free()
        out.flush()
        del out
    return seconds


# ---------------------------------------------------------------------------------------------------------------
# Compression
# ---------------------------------------------------------------------------------------------------------------
def _node_inputs(geo: _Geometry, att: _Attenuation, nodes: np.ndarray):
    """Per view: the grid points' sub-bin position along the detector (phase [V, N]) and amplitude [V, W, N]."""
    x = float(geo.corner[0]) + (nodes[:, 0] + 0.5) * float(geo.vox[0])
    y = float(geo.corner[1]) + (nodes[:, 1] + 0.5) * float(geo.vox[0])
    rho = (-x[None, :] * np.asarray(geo.cb)[:, None] + y[None, :] * np.asarray(geo.sb)[:, None]) / float(geo.pix) + geo.n_r / 2.0
    phase = torch.as_tensor(rho - np.floor(rho), dtype=torch.float32, device=DEV)
    ni, nj, nk = (torch.as_tensor(nodes[:, d], device=DEV) for d in range(3))
    amp = torch.stack([att.amplitude(v)[:, ni, nj, nk] for v in range(geo.n_views)])
    return phase, amp


def _recentre(X, delta):
    """Responses X [N, W, CELLS] tallied around each point's bin -> those of a point at the middle of its bin: a shift
    by delta bins along the detector (cubic), per pyramid level."""
    N, W = X.shape[:2]
    K = X.reshape(N, W, N_LEVELS, 16, 16)
    out = torch.empty_like(K)
    a = torch.arange(16, device=X.device)
    n = torch.arange(N, device=X.device)[:, None].expand(N, 16)
    for level in range(N_LEVELS):
        s = delta / float(1 << level)
        i0 = torch.floor(s)
        M = torch.zeros((N, 16, 16), device=X.device)
        for t, w in enumerate(_cubic(s - i0)):
            col = (a[None, :] + i0[:, None].long() + t - 1).clamp(0, 15)
            M.index_put_((n, a[None, :].expand(N, 16), col), w[:, None].expand(N, 16), accumulate=True)
        out[:, :, level] = torch.einsum("nab,nwbz->nwaz", M, K[:, :, level])
    return out.reshape(N, W, CELLS)


def _fix_mass(phi, coef, mass):
    """Scale each compressed response so that its total equals the simulated one (faint wide tails carry little
    variance but real counts). phi [W, R, CELLS], coef [V, N, W, R], mass [V, N, W]."""
    rec = torch.einsum("vnwr,wr->vnw", coef, phi.sum(-1))
    s = torch.where((mass > 0) & (rec > 0), mass / rec.clamp_min(1e-30), torch.ones_like(mass)).clamp(0.8, 1.25)
    return coef * s[..., None]


def _nearest_valid(valid: np.ndarray, n: tuple[int, int, int]) -> np.ndarray:
    """valid [V, N] on the lattice n -> per view, each grid point's nearest valid one (itself where valid). Grid
    points behind a view's collimator face have no response there; they take their nearest neighbour's, so that
    voxels in front of the face are not interpolated towards zero."""
    from scipy import ndimage

    fill = np.empty(valid.shape, np.int64)
    for v in range(valid.shape[0]):
        m = valid[v].reshape(n)
        if not m.any():
            fill[v] = np.arange(m.size)
            continue
        idx = ndimage.distance_transform_edt(~m, return_distances=False, return_indices=True)
        fill[v] = np.ravel_multi_index(tuple(i.ravel() for i in idx), n)
    return fill


def _compress(K: np.ndarray, rank: int, part: int, phase, amp=None, fill=None):
    """Principal components of one part's responses per window, and the coefficients per (view, grid point).
    K [V, N, W, 2, CELLS] (memory-mapped); phase [V, N]; amp [V, W, N]: divide by it first; fill [V, N]."""
    V, N, W = K.shape[:3]

    def get(v):
        X = torch.from_numpy(np.ascontiguousarray(K[v][:, :, part])).to(DEV)              # [N, W, CELLS]
        if amp is not None:
            A = amp[v].T[:, :, None]
            X = torch.where(A > 1e-12 * amp.max(), X / A.clamp_min(1e-30), torch.zeros_like(X))
        X = _recentre(X, phase[v] - 0.5)
        return X if fill is None else X[torch.as_tensor(fill[v], device=DEV)]

    cov = torch.zeros((W, CELLS, CELLS), dtype=torch.float64, device=DEV)
    for v in range(V):
        X = get(v)
        for w in range(W):
            cov[w] += (X[:, w].T @ X[:, w]).double()
    phi, kept = [], []
    for w in range(W):
        ev, evec = torch.linalg.eigh(cov[w])
        phi.append(evec[:, -rank:].T.flip(0).float())
        kept.append(float(ev[-rank:].sum() / ev.sum()))
    phi = torch.stack(phi)                                                                 # [W, rank, CELLS]
    coef = torch.zeros((V, N, W, rank), dtype=torch.float32, device=DEV)
    mass = torch.zeros((V, N, W), dtype=torch.float32, device=DEV)
    for v in range(V):
        X = get(v)
        coef[v] = torch.einsum("nwc,wrc->nwr", X, phi)
        mass[v] = X.sum(-1)
    return phi, _fix_mass(phi, coef, mass), kept


# ---------------------------------------------------------------------------------------------------------------
# The operator
# ---------------------------------------------------------------------------------------------------------------
def _pyramid_correlate(x, wts, geo: _Geometry, strides=(1, 2, 2, 4, 8)):
    """x [B, Cin, n_r, n_z] (detector bins) correlated with pyramid kernels wts [Cout, Cin, N_LEVELS, 16, 16]:
    [B, Cout, n_u, n_z], at the position of the voxel's own bin (lateral u0 .., axial 0 ..)."""
    out = None
    for level in range(N_LEVELS):
        d, s = 1 << level, strides[level]
        xp = F.pad(x, (8 * d, 8 * d, -geo.u0 + 8 * d, -geo.u0 + 8 * d))
        if s <= d:
            kb = d // s
            if s > 1:
                xp = F.avg_pool2d(xp, s, stride=s)
            if kb > 1:
                xp = F.avg_pool2d(xp, kb, stride=1)
            y = F.conv2d(xp, wts[:, :, level], dilation=kb)
        else:
            if d > 1:
                xp = F.avg_pool2d(xp, d, stride=d)
            y = F.conv2d(xp, wts[:, :, level], stride=s // d)
        if s > 1:
            y = F.interpolate(y, size=(geo.n_u + 1, geo.n_z + 1), mode="bilinear", align_corners=True)
        out = y if out is None else out + y
    return out[:, :, :geo.n_u, :geo.n_z]


class _OneSource:
    """One source's view of a simulator: what building and applying its part of the back projector needs."""

    def __init__(self, simulator, source: int):
        self.simulator, self.index = simulator, int(source)
        self.source = simulator.sources[self.index]
        self.lines = simulator.lines[self.index]
        self.photons_per_decay = float(self.lines.total)
        self.windows, self.angles_deg, self.radii_mm = simulator.windows, simulator.angles_deg, simulator.radii_mm
        self.key = simulator.source_key(self.index)

    @property
    def _engine(self):
        return self.simulator._engine

    def line_table(self) -> dict:
        return self.simulator.line_table(self.index)


class _SourceBackProjector:
    """One source's part of the back projector: [window, view, r, z] -> [x, y, z] (module docstring).

    Args:
        sim: the source's view of the simulator (``_OneSource``).
        grid_step: a grid point every this many voxels.
        histories_per_grid_point: photons simulated per grid point when building.
        components: principal components kept per part and window.
        progress: called with (fraction, message) while building.
    """

    def __init__(self, sim: _OneSource, grid_step: int = 8, histories_per_grid_point: float = 2.4e6,
                 components: int = 16, progress: Callable[[float, str], None] | None = None):
        self.simulator = sim
        geo = self.geo = _Geometry(sim)
        self.n_windows = len(sim.windows)
        axes = [np.arange(grid_step // 2, n, grid_step) for n in geo.shape]
        key = digest(sim.key, grid_step, histories_per_grid_point, components, VERSION)
        self.folder = cache_dir() / "backprojectors" / f"{sim.source.first}_{key}"
        self.info = {"simulation_s": 0.0, "compression_s": 0.0, "from_cache": True}
        if not (self.folder / "operator.npz").is_file():
            self._build(axes, float(histories_per_grid_point), int(components), progress or (lambda f, m: None))
        with np.load(self.folder / "operator.npz") as z:
            t = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=DEV)
            parts = [{"phi": t(z["phi_u"]), "coef": t(z["coef_u"]), "amp": True, "lat": 3},
                     {"phi": t(z["phi_s"]), "coef": t(z["coef_s"]), "amp": False, "lat": 1}]
            self.info.update(json.loads(str(z["info"])))
        self._atten = _Attenuation(sim, geo)
        self._prepare(parts, axes)

    # -- build -------------------------------------------------------------------------------------------------------
    def _build(self, axes, histories: float, rank: int, progress) -> None:
        sim, geo = self.simulator, self.geo
        self.folder.mkdir(parents=True, exist_ok=True)
        raw = self.folder / "responses.npy"
        nodes = _lattice(axes)
        if DEV == "cuda":
            torch.cuda.empty_cache()
        t_sim = _simulate_responses(sim, geo, nodes, histories, raw, progress)
        t0 = time.perf_counter()
        K = np.load(raw, mmap_mode="r")
        att = _Attenuation(sim, geo)
        phase, amp = _node_inputs(geo, att, nodes)
        _, _, D = geo.project(nodes)                                   # [V, N] cm in front of each view's face
        behind = D <= 1.5 * float(geo.vox[0])
        fill = _nearest_valid(~behind, tuple(len(a) for a in axes))
        phi_s, coef_s, kept_s = _compress(K, rank, 1, phase, fill=fill)
        phi_u, coef_u, kept_u = _compress(K, rank, 0, phase, amp=amp, fill=fill)
        info = {"simulation_s": t_sim, "compression_s": time.perf_counter() - t0, "histories_per_grid_point": histories,
                "grid_points": int(nodes.shape[0]), "variance_kept_unscattered": kept_u, "variance_kept_scattered": kept_s,
                "grid_points_behind_a_face": float(behind.mean()), "windows_keV": sim.windows, "version": VERSION}
        np.savez(self.folder / "operator.npz", phi_u=phi_u.cpu().numpy(), coef_u=coef_u.cpu().numpy().astype(np.float16),
                 phi_s=phi_s.cpu().numpy(), coef_s=coef_s.cpu().numpy().astype(np.float16), info=json.dumps(info))
        del K, att, phase, amp, phi_s, coef_s, phi_u, coef_u
        if DEV == "cuda":
            torch.cuda.empty_cache()
        raw.unlink()                                                   # the uncompressed responses (GBs) are not kept
        self.info = {"from_cache": False}

    # -- apply -------------------------------------------------------------------------------------------------------
    def _prepare(self, parts, axes, order: int = 3) -> None:
        geo = self.geo
        self._n = [len(a) for a in axes]
        self._parts = []
        for p in parts:
            W, R = p["phi"].shape[:2]
            self._parts.append({"phi": p["phi"].reshape(W, R, 1, N_LEVELS, 16, 16).contiguous(), "amp": p["amp"],
                                "lat": p["lat"], "coef": p["coef"].reshape(p["coef"].shape[0], *self._n, W, R)})
        self._taps = []               # per axis: [(grid index per voxel, weight per voxel), ...]
        for d in range(3):
            a = np.asarray(axes[d], np.float64)
            pos = (np.arange(geo.shape[d]) - a[0]) / (a[1] - a[0])
            i0 = np.clip(np.floor(pos), 0, a.size - 2).astype(np.int64)
            f = np.clip(pos - i0, 0.0, 1.0)
            tw = [(i0, 1.0 - f), (i0 + 1, f)] if order == 1 else [(i0 + t - 1, w) for t, w in enumerate(_cubic(f))]
            self._taps.append([(torch.as_tensor(np.clip(i, 0, a.size - 1), device=DEV),
                                torch.as_tensor(w, dtype=torch.float32, device=DEV)) for i, w in tw])
        wz = torch.zeros((self._n[2], geo.shape[2]), device=DEV)
        k = torch.arange(geo.shape[2], device=DEV)
        for i, w in self._taps[2]:
            wz.index_put_((i, k), w, accumulate=True)
        self._wz = wz
        self.nbytes = sum(int(p["coef"].numel()) * 2 + int(p["phi"].numel()) * 4 for p in self._parts)

    def _view(self, v: int, g):
        """g [n_win, n_r, n_z] -> [nx, ny, nz]: the back projection of one view, per emitted photon."""
        geo = self.geo
        nx, ny, nz = geo.shape
        vox, pix = float(geo.vox[0]), float(geo.pix)
        sb, cb = float(geo.sb[v]), float(geo.cb[v])
        x = float(geo.corner[0]) + (torch.arange(nx, device=DEV, dtype=torch.float32) + 0.5) * vox
        y = float(geo.corner[1]) + (torch.arange(ny, device=DEV, dtype=torch.float32) + 0.5) * vox
        lat = ((-x[:, None] * cb + y[None, :] * sb) / pix + geo.n_r / 2.0 - 0.5 - geo.u0).reshape(-1)
        l0 = lat.floor()
        fl = (lat - l0).clamp(0.0, 1.0)
        l0 = l0.long()
        top = geo.n_u - 1
        lat_taps = {1: [(l0.clamp(0, top), 1.0 - fl), ((l0 + 1).clamp(0, top), fl)],
                    3: [((l0 + t - 1).clamp(0, top), w) for t, w in enumerate(_cubic(fl))]}
        A = self._atten.amplitude(v).reshape(self.n_windows, nx * ny, nz)
        out = torch.zeros((nx * ny, nz), device=DEV)
        for p in self._parts:
            for w in range(self.n_windows):
                if not bool(g[w].any()):
                    continue
                C = _pyramid_correlate(g[w][None, None], p["phi"][w], geo)[0].permute(1, 0, 2)   # [n_u, R, nz]
                Cs = 0.0                                                                         # [P, R, nz]
                for idx, wt in lat_taps[p["lat"]]:
                    Cs = Cs + C[idx] * wt[:, None, None]
                c = p["coef"][v, :, :, :, w]                                                     # [n0, n1, n2, R]
                T = 0.0                                                                          # [P, n2, R]
                for ia, wa in self._taps[0]:
                    for ib, wb in self._taps[1]:
                        T = T + (c[ia[:, None], ib[None, :]].reshape(nx * ny, c.shape[2], c.shape[3])
                                 * (wa[:, None] * wb[None, :]).reshape(-1, 1, 1))
                r = (torch.bmm(T, Cs) * self._wz[None]).sum(1)
                out += r * A[w] if p["amp"] else r
        return out.reshape(nx, ny, nz)

    def apply(self, g: torch.Tensor, idx: np.ndarray) -> torch.Tensor:
        """g [window, view, r, z] on the GPU for the views ``idx`` -> [x, y, z]: per voxel, the sum over bins of g x the
        expected counts in the bin per decay of this source in that voxel."""
        out = torch.zeros(self.geo.shape, dtype=torch.float32, device=DEV)
        for i, v in enumerate(idx):
            out += self._view(int(v), g[:, i])
        return out * float(self.simulator.photons_per_decay)


class BackProjector:
    """The Monte Carlo back projector of a ``Simulator``: ``images = back_projector(projections)``.

    It is the transpose of ``Simulator.project``: for projections g [window, view, r, z] it returns, for every source
    and voxel, the sum over bins of g x the expected counts in that bin per decay of the source's first nuclide in that
    voxel, [source, x, y, z]. Each source's part is built on first use for the simulator's camera, windows, views and
    patient (under a minute), then read from the cache.

    Args:
        simulator: the system.
        grid_step: a grid point every this many voxels.
        histories_per_grid_point: photons simulated per grid point when building.
        components: principal components kept per part and window.
        progress: called with (fraction, message) while building.
    """

    def __init__(self, simulator, grid_step: int = 8, histories_per_grid_point: float = 2.4e6, components: int = 16,
                 progress: Callable[[float, str], None] | None = None):
        self.simulator = simulator
        self.parts = [_SourceBackProjector(_OneSource(simulator, s), grid_step, histories_per_grid_point, components,
                                           progress) for s in range(simulator.n_sources)]
        self.geo = self.parts[0].geo
        self.n_sources, self.n_windows = simulator.n_sources, simulator.n_windows
        self.seconds, self.n_backprojections = 0.0, 0

    @property
    def info(self) -> list[dict]:
        """Per source: how its part was built (seconds of simulation and compression, grid points, variance kept)
        and whether it came from the cache."""
        return [p.info for p in self.parts]

    @property
    def folders(self) -> list:
        """Per source: where its part is kept."""
        return [p.folder for p in self.parts]

    @property
    def nbytes(self) -> int:
        """Memory the back projector holds on the GPU."""
        return sum(p.nbytes for p in self.parts)

    def __call__(self, projections, views=None):
        """Back project.

        Args:
            projections: [window, view, r, z] for the views given (all by default); numpy array or torch tensor.
            views: indices of the views the projections belong to.

        Returns:
            [source, x, y, z] of the kind ``projections`` is.
        """
        t0 = time.perf_counter()
        idx = np.arange(self.geo.n_views) if views is None else \
            np.atleast_1d(np.asarray(views.detach().cpu() if hasattr(views, "detach") else views, np.int64))
        g = torch.as_tensor(projections, dtype=torch.float32, device=DEV)
        if g.shape != (self.n_windows, len(idx), self.geo.n_r, self.geo.n_z):
            raise ValueError(f"projections must be [window, view, r, z] = "
                             f"{(self.n_windows, len(idx), self.geo.n_r, self.geo.n_z)}, got {tuple(g.shape)}")
        out = torch.stack([p.apply(g, idx) for p in self.parts])
        if DEV == "cuda":
            torch.cuda.synchronize()
        self.seconds += time.perf_counter() - t0
        self.n_backprojections += 1
        if hasattr(projections, "detach"):
            return out.to(dtype=projections.dtype, device=projections.device)
        return out.cpu().numpy()

