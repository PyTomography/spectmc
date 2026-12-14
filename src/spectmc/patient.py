"""A patient on a grid of voxels: a density and a material in each.

The simplest patient is water of each voxel's density (``Simulator(..., density=...)``): what an attenuation map gives.
``Patient.from_hu`` reads a CT in Hounsfield units instead: each voxel gets a tissue (air, lung, adipose, soft tissue or
bone, by its HU) and a density (from its HU), and the transport then uses that tissue's own cross sections at that
density. Both tables are plain lists you can replace.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ._engine import engine as E
from ._engine import xsdata as _x

__all__ = ["HU_DENSITY", "HU_TISSUES", "Patient"]

#: Tissue by Hounsfield unit: (from this HU upward, material). The materials are ICRU Report 44's (``DATA.md``).
HU_TISSUES = [(-np.inf, "air"), (-950.0, "lung"), (-120.0, "adipose"), (-20.0, "soft tissue"), (120.0, "bone")]
#: Density by Hounsfield unit: (HU, g/cm3), joined by straight lines and continued along the last one. Air at -1000,
#: water at 0, cortical bone (1.92 g/cm3) near 1500 HU at 120 kVp.
HU_DENSITY = [(-1000.0, 0.0012), (0.0, 1.0), (1500.0, 1.92)]


@dataclass(frozen=True)
class Patient:
    """A voxel grid of densities and materials, centred on the camera's axis of rotation.

    Attributes:
        density: [n, n, n] g/cm3.
        material: [n, n, n] index into ``materials``.
        materials: the materials' names (``spectmc.physics.materials()``; at most 8).
    """

    density: np.ndarray
    material: np.ndarray
    materials: list

    def __post_init__(self):
        if self.density.shape != self.material.shape or self.density.ndim != 3:
            raise ValueError("density and material are [n, n, n] grids of the same shape")
        if len(self.materials) > E.MAX_PM:
            raise ValueError(f"at most {E.MAX_PM} materials in a patient")
        if int(self.material.max()) >= len(self.materials):
            raise ValueError("a material index has no material")
        for name in self.materials:
            _x.load_material(name)

    @classmethod
    def from_density(cls, density, material: str = "water") -> "Patient":
        """Every voxel is ``material`` at the voxel's density."""
        d = np.ascontiguousarray(np.asarray(density), np.float32)
        return cls(d, np.zeros(d.shape, np.uint8), [str(material)])

    @classmethod
    def from_hu(cls, hu, tissues: Sequence = HU_TISSUES, density: Sequence = HU_DENSITY) -> "Patient":
        """A CT in Hounsfield units, on the simulation's grid.

        Args:
            hu: [n, n, n] Hounsfield units.
            tissues: [(from this HU upward, material), ...], ascending; the first entry's HU is not used (it holds
                everything below the second).
            density: [(HU, g/cm3), ...], ascending: the density is read off the straight lines through these points
                (and along the last line above them), never below air's 0.0012.
        """
        hu = np.asarray(hu, np.float32)
        names = [str(n) for _, n in tissues]
        edges = np.array([float(h) for h, _ in tissues][1:], np.float32)
        if np.any(np.diff(edges) <= 0):
            raise ValueError("tissues must be in ascending order of HU")
        unique = list(dict.fromkeys(names))
        index = np.array([unique.index(n) for n in names], np.uint8)[np.searchsorted(edges, hu, side="right")]
        h, rho = (np.array(v, np.float64) for v in zip(*density))
        if np.any(np.diff(h) <= 0):
            raise ValueError("density must be in ascending order of HU")
        d = np.interp(hu, h, rho)
        if h.size > 1:
            above = hu > h[-1]
            d = np.where(above, rho[-1] + (hu - h[-1]) * (rho[-1] - rho[-2]) / (h[-1] - h[-2]), d)
        return cls(np.ascontiguousarray(np.maximum(d, 0.0012), np.float32), np.ascontiguousarray(index), unique)

    def mu(self, energy_keV: float) -> np.ndarray:
        """The linear attenuation coefficient of every voxel at ``energy_keV``, 1/cm: its density times its material's
        mass attenuation coefficient."""
        per = np.array([float(_x.load_material(n).mu_mass(energy_keV)) for n in self.materials], np.float32)
        return self.density * per[self.material]

    def shares(self) -> dict:
        """{material: the share of the voxels it fills}."""
        counts = np.bincount(self.material.ravel(), minlength=len(self.materials))
        return {n: float(c) / self.material.size for n, c in zip(self.materials, counts)}

    def key(self) -> tuple:
        return (self.density, self.material, tuple(self.materials))
