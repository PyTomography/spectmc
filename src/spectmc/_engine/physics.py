"""Host-side physics helpers: energy resolution, emission lines, collimator lattice.

ENERGY RESOLUTION
    FWHM in keV of the deposited energy E. Model 0: (FWHM / E at 140 keV) x 140 x sqrt(E / 140). Models 1 to 5, with
    coefficients a, b, c: 1 a + b sqrt(E + c); 2 a + b sqrt(E + c E^2); 3 a + b exp(c E); 4 a + b E; 5 a + b E + c E^2.
    Model 6: any function of E, tabulated every ``step_keV`` from 0 to ``TABULATED_TOP_KEV`` and interpolated linearly
    (``EnergyResolution.from_function``); above the top it keeps its last value.
    Intrinsic spatial resolution: FWHM(E) = FWHM(140) sqrt(140 / E).

COLLIMATOR LATTICE
    Hexagonal holes of flat-to-flat ``d``, septa ``t`` between flats: hole centres on a hexagonal lattice of pitch
    p = d + t. The three flat normals are at ``angle``, ``angle`` + 60, ``angle`` + 120 degrees from the detector's r
    (transaxial) axis; neighbour holes lie at +-p along each normal.
"""
from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

#: A tabulated energy resolution (model 6) holds the FWHM from 0 keV up to here; the highest emission line any source
#: of the decay data has is below it.
TABULATED_TOP_KEV = 3200.0


@dataclass(frozen=True)
class EnergyResolution:
    model: int = 0  # 0: 1/sqrt(E) from frac140; 1-5: the forms above, with a, b, c; 6: tabulated (samples)
    a: float = 0.0
    b: float = 0.0
    c: float = 0.0
    frac140: float = 0.1  # FWHM / E at 140 keV (model 0)
    samples: tuple = field(default=(), repr=False)  # model 6: FWHM (keV) at 0, step_keV, 2 step_keV, ... keV
    step_keV: float = field(default=1.0, repr=False)

    @classmethod
    def from_function(cls, fwhm: Callable, step_keV: float = 1.0) -> "EnergyResolution":
        """Any FWHM(E), in keV with E in keV (``lambda E: 0.1 * 140.5 * np.sqrt(E / 140.5)``), tabulated every
        ``step_keV`` from 0 to 3200 keV. The function may take an array or one energy at a time; a negative FWHM
        counts as none."""
        e = np.arange(0.0, TABULATED_TOP_KEV + 0.5 * step_keV, float(step_keV))
        try:
            v = np.broadcast_to(np.asarray(fwhm(e), float), e.shape)
        except Exception:  # a function of one energy at a time
            v = np.array([float(fwhm(x)) for x in e])
        if not np.all(np.isfinite(v[1:])):
            raise ValueError("the energy resolution function must give a finite FWHM (keV) at every energy from "
                             f"{step_keV:g} to {TABULATED_TOP_KEV:g} keV")
        v = np.where(np.isfinite(v), np.maximum(v, 0.0), 0.0)
        return cls(model=6, samples=tuple(np.round(v, 6).tolist()), step_keV=float(step_keV))

    def __call__(self, e_keV) -> np.ndarray:
        return self.fwhm_keV(e_keV)

    def key(self) -> dict:
        """What the resolution is, compactly (cache keys and records): a tabulated one by a digest of its values."""
        if self.model == 6:
            digest = hashlib.sha256(np.asarray(self.samples, np.float64).tobytes()).hexdigest()[:16]
            return {"model": 6, "step_keV": self.step_keV, "samples_sha256": digest}
        return {"model": self.model, "a": self.a, "b": self.b, "c": self.c, "frac140": self.frac140}

    def __repr__(self) -> str:
        if self.model == 6:
            return (f"EnergyResolution(tabulated, FWHM {float(self.fwhm_keV(140.0)):.2f} keV at 140 keV, "
                    f"{self.key()['samples_sha256']})")
        return f"EnergyResolution(model={self.model!r}, a={self.a!r}, b={self.b!r}, c={self.c!r}, frac140={self.frac140!r})"

    def fwhm_keV(self, e_keV) -> np.ndarray:
        e = np.asarray(e_keV, float)
        m, a, b, c = self.model, self.a, self.b, self.c
        if m == 6:
            s = np.asarray(self.samples, float)
            return np.interp(e / self.step_keV, np.arange(s.size), s)
        if m == 1:
            return a + b * np.sqrt(np.maximum(e + c, 0.0))
        if m == 2:
            return a + b * np.sqrt(np.maximum(e + c * e * e, 0.0))
        if m == 3:
            return a + b * np.exp(c * e)
        if m == 4:
            return a + b * e
        if m == 5:
            return a + b * e + c * e * e
        return self.frac140 * 140.0 * np.sqrt(np.maximum(e, 0.0) / 140.0)


@dataclass(frozen=True)
class Lines:
    energy_keV: np.ndarray
    yield_per_decay: np.ndarray

    @property
    def total(self) -> float:
        return float(self.yield_per_decay.sum())

    def above(self, cutoff_keV: float) -> "Lines":
        keep = self.energy_keV >= cutoff_keV
        return Lines(self.energy_keV[keep], self.yield_per_decay[keep])

    def only(self, line_keV: float, tolerance_keV: float = 0.05) -> "Lines":
        """The one line at ``line_keV``."""
        keep = np.abs(self.energy_keV - line_keV) <= tolerance_keV
        return Lines(self.energy_keV[keep], self.yield_per_decay[keep])

    def without(self, lines_keV, tolerance_keV: float = 0.05) -> "Lines":
        """Every line except those at ``lines_keV``."""
        keep = np.ones(self.energy_keV.size, bool)
        for line in lines_keV:
            keep &= np.abs(self.energy_keV - line) > tolerance_keV
        return Lines(self.energy_keV[keep], self.yield_per_decay[keep])

    def cdf(self) -> np.ndarray:
        c = np.cumsum(self.yield_per_decay, dtype=np.float64)
        return (c / c[-1]).astype(np.float32)


# ---------------------------------------------------------------------------------------------------------------
# Hexagonal lattice (NumPy reference of the kernel's hex_march, used by the tests)
# ---------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class HexLattice:
    hole_cm: float  # flat-to-flat
    septa_cm: float
    angle_deg: float = 0.0

    @property
    def pitch(self) -> float:
        return self.hole_cm + self.septa_cm

    def normals(self) -> np.ndarray:
        a = np.deg2rad(self.angle_deg + np.array([0.0, 60.0, 120.0]))
        return np.stack([np.cos(a), np.sin(a)], axis=1)

    def basis(self) -> np.ndarray:
        n = self.normals()
        return self.pitch * np.stack([n[0], n[1]], axis=1)  # columns a1, a2

    def binv(self) -> np.ndarray:
        return np.linalg.inv(self.basis())

    def open_fraction(self) -> float:
        return (self.hole_cm / self.pitch) ** 2

    def nearest_centre(self, p) -> np.ndarray:
        """Nearest hole centre(s) of point(s) ``p`` [..., 2]."""
        p = np.asarray(p, float)
        ab = np.rint(p @ self.binv().T)
        B = self.basis()
        best = np.full(p.shape[:-1], np.inf)
        out = np.zeros_like(p)
        for di, dj in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)]:
            c = (ab + np.array([di, dj])) @ B.T
            d = ((p - c) ** 2).sum(axis=-1)
            better = d < best
            best = np.where(better, d, best)
            out[better] = c[better]
        return out

    def in_hole(self, p) -> np.ndarray | bool:
        """Whether point(s) ``p`` [..., 2] lie inside a hole."""
        p = np.asarray(p, float)
        inside = np.all(np.abs((p - self.nearest_centre(p)) @ self.normals().T) <= 0.5 * self.hole_cm, axis=-1)
        return bool(inside) if inside.ndim == 0 else inside

    def lead_length(self, x0, g, s1: float, n_samples: int = 20000) -> float:
        """Brute-force lead length along x0 + s g, s in [0, s1] (midpoint sampling); a check for the kernel."""
        s = (np.arange(n_samples) + 0.5) * (s1 / n_samples)
        pts = np.asarray(x0, float)[None, :] + s[:, None] * np.asarray(g, float)[None, :]
        return float((~self.in_hole(pts)).sum()) * s1 / n_samples


def acceptance_deg(hole_cm: float, length_cm: float) -> float:
    """Largest angle at which a ray can cross a hexagonal hole (corner to corner), degrees."""
    return math.degrees(math.atan(hole_cm * 2.0 / math.sqrt(3.0) / length_cm))
