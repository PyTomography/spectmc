"""Phantoms made of shapes: build one, look at it, simulate it.

A phantom is a list of shapes (spheres, ellipsoids, cylinders, boxes, points), each with a density, a material and an
activity concentration. Where shapes overlap, the later one replaces the earlier: a hot sphere listed after the
cylinder it sits in takes its place there. ::

    phantom = phantoms.Phantom([
        phantoms.Cylinder(radius_mm=100, length_mm=200, activity=50),              # water, 50 kBq/mL
        phantoms.Sphere(radius_mm=20, center_mm=(40, 0, 0), activity=500),         # a hot sphere in it
    ])
    grid = phantom.voxelize(shape=(128, 128, 128), voxel_mm=4.0)                   # to look at: grid.density, grid.activity
    simulator = spectmc.Simulator(camera, ["Lu-177"], windows, angles_deg, radii_mm, phantom=phantom, pixel_mm=4.0,
                                  bins=128)

The simulation does not use a grid: photons are born uniformly inside the true shapes and attenuated along the exact
lengths of their paths through them. ``voxelize`` is for looking at a phantom, and for handing the same object to a
reconstruction.

Built in: ``sphere_in_cylinder``, ``nema_iq``, ``uniform_cylinder``, ``point_sources``.

Coordinates are mm from the camera's axis of rotation (z) at the centre of its field of view; x and y are transaxial,
and a view at angle 0 looks along -y from a detector at +y. Densities in g/cm3; activities in kBq/mL (a number, or one
per source of the simulator); a point's activity in MBq.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from ._engine import engine as E

__all__ = ["Box", "Cylinder", "Ellipsoid", "Phantom", "Point", "Sphere", "nema_iq", "point_sources",
           "sphere_in_cylinder", "uniform_cylinder"]

_AXES = {"x": 0, "y": 1, "z": 2}


def _three(v, what: str) -> tuple[float, float, float]:
    out = tuple(float(x) for x in v)
    if len(out) != 3:
        raise ValueError(f"{what} is (x, y, z) in mm")
    return out


def _activity(a) -> tuple[float, ...]:
    out = tuple(float(x) for x in np.atleast_1d(np.asarray(a, float)))
    if any(x < 0 for x in out):
        raise ValueError("activities must not be negative")
    return out


@dataclass(frozen=True)
class _Solid:
    """What every shape with a volume has."""

    center_mm: tuple = (0.0, 0.0, 0.0)
    density: float = 1.0            # g/cm3
    activity: float | tuple = 0.0   # kBq/mL: a number, or one per source
    material: str = "water"
    name: str = ""

    def _half_mm(self) -> tuple[float, float, float]:
        raise NotImplementedError

    def _row(self) -> list[float]:
        raise NotImplementedError

    @property
    def volume_mL(self) -> float:
        raise NotImplementedError

    def contains(self, x, y, z) -> np.ndarray:
        raise NotImplementedError

    def _sample(self, rng, n: int) -> np.ndarray:
        raise NotImplementedError

    def _local(self, x, y, z):
        c = _three(self.center_mm, "center_mm")
        return np.asarray(x, float) - c[0], np.asarray(y, float) - c[1], np.asarray(z, float) - c[2]

    def _label(self) -> str:
        return self.name or type(self).__name__.lower()


@dataclass(frozen=True)
class Ellipsoid(_Solid):
    """An ellipsoid with semi-axes ``semi_axes_mm`` along x, y and z."""

    semi_axes_mm: tuple = (10.0, 10.0, 10.0)

    def _half_mm(self):
        return _three(self.semi_axes_mm, "semi_axes_mm")

    def _row(self):
        return [E.SHAPE_TYPES["ellipsoid"], *_three(self.center_mm, "center_mm"), *self._half_mm(), 0.0]

    @property
    def volume_mL(self) -> float:
        a, b, c = self._half_mm()
        return 4.0 / 3.0 * math.pi * a * b * c / 1000.0

    def contains(self, x, y, z):
        px, py, pz = self._local(x, y, z)
        a, b, c = self._half_mm()
        return (px / a) ** 2 + (py / b) ** 2 + (pz / c) ** 2 <= 1.0

    def _sample(self, rng, n):
        d = rng.normal(size=(n, 3))
        d *= (rng.random(n) ** (1.0 / 3.0) / np.linalg.norm(d, axis=1))[:, None]
        return d * np.array(self._half_mm()) + np.array(_three(self.center_mm, "center_mm"))


@dataclass(frozen=True)
class Sphere(Ellipsoid):
    """A sphere of radius ``radius_mm``: ``Sphere(radius_mm=18.5, center_mm=(57, 0, 0), activity=600)``."""

    radius_mm: float = 10.0
    semi_axes_mm: tuple = field(default=(), repr=False)

    def _half_mm(self):
        return (float(self.radius_mm),) * 3


@dataclass(frozen=True)
class Cylinder(_Solid):
    """A cylinder of radius ``radius_mm`` and length ``length_mm`` along ``axis`` ("x", "y" or "z")."""

    radius_mm: float = 100.0
    length_mm: float = 200.0
    axis: str = "z"

    def _half_mm(self):
        h = [float(self.radius_mm)] * 3
        h[_AXES[self.axis]] = 0.5 * float(self.length_mm)
        return tuple(h)

    def _row(self):
        return [E.SHAPE_TYPES["cylinder"], *_three(self.center_mm, "center_mm"), float(self.radius_mm),
                float(self.radius_mm), 0.5 * float(self.length_mm), float(_AXES[self.axis])]

    @property
    def volume_mL(self) -> float:
        return math.pi * float(self.radius_mm) ** 2 * float(self.length_mm) / 1000.0

    def contains(self, x, y, z):
        p = self._local(x, y, z)
        a = _AXES[self.axis]
        r2 = sum(p[k] ** 2 for k in range(3) if k != a)
        return (np.abs(p[a]) <= 0.5 * float(self.length_mm)) & (r2 <= float(self.radius_mm) ** 2)

    def _sample(self, rng, n):
        r, phi = float(self.radius_mm) * np.sqrt(rng.random(n)), 2.0 * math.pi * rng.random(n)
        out = np.empty((n, 3))
        a = _AXES[self.axis]
        others = [k for k in range(3) if k != a]
        out[:, a] = (rng.random(n) - 0.5) * float(self.length_mm)
        out[:, others[0]], out[:, others[1]] = r * np.cos(phi), r * np.sin(phi)
        return out + np.array(_three(self.center_mm, "center_mm"))


@dataclass(frozen=True)
class Box(_Solid):
    """A box with sides ``size_mm`` along x, y and z."""

    size_mm: tuple = (100.0, 100.0, 100.0)

    def _half_mm(self):
        return tuple(0.5 * v for v in _three(self.size_mm, "size_mm"))

    def _row(self):
        return [E.SHAPE_TYPES["box"], *_three(self.center_mm, "center_mm"), *self._half_mm(), 0.0]

    @property
    def volume_mL(self) -> float:
        return float(np.prod(_three(self.size_mm, "size_mm"))) / 1000.0

    def contains(self, x, y, z):
        px, py, pz = self._local(x, y, z)
        a, b, c = self._half_mm()
        return (np.abs(px) <= a) & (np.abs(py) <= b) & (np.abs(pz) <= c)

    def _sample(self, rng, n):
        return (rng.random((n, 3)) - 0.5) * np.array(_three(self.size_mm, "size_mm")) + np.array(
            _three(self.center_mm, "center_mm"))


@dataclass(frozen=True)
class Point:
    """A point source: ``Point((0, 0, 0), activity_MBq=1)``. It has no extent, so it attenuates nothing; it sits in
    whatever shape holds its position."""

    position_mm: tuple = (0.0, 0.0, 0.0)
    activity_MBq: float | tuple = 1.0   # a number, or one per source
    name: str = ""

    def _label(self) -> str:
        return self.name or "point"


@dataclass(frozen=True)
class Voxels:
    """A phantom on a grid, for looking at (``Phantom.voxelize``).

    Attributes:
        density: [nx, ny, nz] g/cm3.
        activity: [source, nx, ny, nz] kBq/mL.
        material: [nx, ny, nz] index into ``materials`` (the material at each voxel's centre).
        materials: the materials' names.
        voxel_mm: the voxel size.
    """

    density: np.ndarray
    activity: np.ndarray
    material: np.ndarray
    materials: list
    voxel_mm: float

    @property
    def activity_MBq(self) -> np.ndarray:
        """Per source, the activity on the grid."""
        return self.activity.reshape(self.activity.shape[0], -1).sum(axis=1) * (self.voxel_mm / 10.0) ** 3 / 1000.0


class Phantom:
    """Shapes, in the order given: where they overlap, a later shape replaces an earlier one.

    Args:
        shapes: ``Sphere``, ``Ellipsoid``, ``Cylinder``, ``Box`` and ``Point`` objects (at most 32).
        name: for its description.
    """

    def __init__(self, shapes: Sequence, name: str = "phantom"):
        self.shapes = list(shapes)
        self.name = str(name)
        if not 0 < len(self.shapes) <= E.MAX_SHAPES:
            raise ValueError(f"a phantom has 1 to {E.MAX_SHAPES} shapes")
        for s in self.shapes:
            if not isinstance(s, (_Solid, Point)):
                raise TypeError(f"{s!r} is not a shape")
            if isinstance(s, _Solid) and (min(s._half_mm()) <= 0 or s.density < 0):
                raise ValueError(f"{s!r}: sizes must be positive and the density not negative")
        self.solids = [s for s in self.shapes if isinstance(s, _Solid)]
        self.points = [s for s in self.shapes if isinstance(s, Point)]
        per = [len(_activity(s.activity if isinstance(s, _Solid) else s.activity_MBq)) for s in self.shapes]
        self.n_sources = max(per)
        if any(n not in (1, self.n_sources) for n in per):
            raise ValueError("an activity is one number, or one per source: the same count in every shape")
        self.materials = list(dict.fromkeys(s.material for s in self.solids)) or ["water"]
        if len(self.materials) > E.MAX_PM:
            raise ValueError(f"at most {E.MAX_PM} materials in a phantom")
        self._volumes = None

    # -- geometry --------------------------------------------------------------------------------------------------
    def _activities(self, s) -> np.ndarray:
        """[n_sources]: a solid's kBq/mL, a point's MBq."""
        a = _activity(s.activity if isinstance(s, _Solid) else s.activity_MBq)
        return np.array(a * self.n_sources if len(a) == 1 else a)

    def which(self, x, y, z) -> np.ndarray:
        """The index (into ``solids``) of the shape each point is in, -1 outside every shape."""
        x = np.asarray(x, float)
        out = np.full(np.broadcast(x, y, z).shape, -1, np.int16)
        for i, s in enumerate(self.solids):
            out[s.contains(x, y, z)] = i
        return out

    @property
    def extent_mm(self) -> float:
        """The half-size of the smallest cube centred on the axis that holds every shape."""
        reach = [np.abs(np.array(s.center_mm, float)) + np.array(s._half_mm()) for s in self.solids]
        reach += [np.abs(np.array(p.position_mm, float)) for p in self.points]
        return float(np.max(reach))

    @property
    def volumes_mL(self) -> np.ndarray:
        """Per solid shape, the volume that is its own (not replaced by a later shape). Exact for a shape no later
        shape touches; otherwise from two million points drawn in it (to about 0.05 %)."""
        if self._volumes is None:
            rng = np.random.default_rng(12345)
            out = []
            for i, s in enumerate(self.solids):
                lo, hi = np.array(s.center_mm, float) - s._half_mm(), np.array(s.center_mm, float) + s._half_mm()
                touched = any(np.all(np.array(t.center_mm, float) - t._half_mm() < hi)
                              and np.all(np.array(t.center_mm, float) + t._half_mm() > lo) for t in self.solids[i + 1:])
                share = 1.0
                if touched:
                    kept, n = 0, 0
                    for _ in range(8):
                        p = s._sample(rng, 250_000)
                        kept += int((self.which(p[:, 0], p[:, 1], p[:, 2]) == i).sum())
                        n += p.shape[0]
                    share = kept / n
                out.append(s.volume_mL * share)
            self._volumes = np.array(out)
        return self._volumes

    @property
    def activity_MBq(self) -> np.ndarray:
        """Per source, the phantom's activity: each shape's own volume times its concentration, and the points."""
        total = np.zeros(self.n_sources)
        for s, v in zip(self.solids, self.volumes_mL):
            total += self._activities(s) * v / 1000.0
        for p in self.points:
            total += self._activities(p)
        return total

    def describe(self) -> str:
        """One line per shape: what it is, its own volume, its density and material, its activity."""
        rows = [f"{self.name}: {' + '.join(f'{a:.4g} MBq' for a in self.activity_MBq)}"]
        for s, v in zip(self.solids, self.volumes_mL):
            size = " x ".join(f"{2 * h:g}" for h in s._half_mm())
            act = ", ".join(f"{a:g}" for a in self._activities(s))
            rows.append(f"  {s._label():20s} {size:>17s} mm at {tuple(round(float(c), 1) for c in s.center_mm)}, "
                        f"{v:9.2f} mL of its own, {s.material} {s.density:g} g/cm3, {act} kBq/mL")
        for p in self.points:
            act = ", ".join(f"{a:g}" for a in self._activities(p))
            rows.append(f"  {p._label():20s} at {tuple(round(float(c), 1) for c in p.position_mm)}, {act} MBq")
        return "\n".join(rows)

    def __repr__(self) -> str:
        return f"Phantom({self.name!r}, {len(self.solids)} shapes, {len(self.points)} points)"

    # -- on a grid, to look at ---------------------------------------------------------------------------------------
    def voxelize(self, shape: Sequence[int] | int = 128, voxel_mm: float | None = None, supersample: int = 3) -> Voxels:
        """The phantom on a grid centred on the axis of rotation.

        Args:
            shape: the grid, (nx, ny, nz) or one number for a cube.
            voxel_mm: the voxel size (default: the grid just holds the phantom).
            supersample: each voxel's density and activity are the mean over this many points along each axis, so a
                surface that crosses a voxel shows as a partial value.

        Returns:
            Voxels: ``density`` (g/cm3), ``activity`` [source, ...] (kBq/mL), ``material``. A point's activity goes to
            the voxel that holds it.
        """
        shape = (int(shape),) * 3 if np.isscalar(shape) else tuple(int(n) for n in shape)
        if voxel_mm is None:
            voxel_mm = 2.0 * 1.05 * max(self.extent_mm, 1.0) / min(shape)
        voxel_mm, k = float(voxel_mm), max(1, int(supersample))
        dens_of = np.array([s.density for s in self.solids] + [0.0])
        act_of = np.array([self._activities(s) for s in self.solids] + [np.zeros(self.n_sources)])     # [solid, source]
        mat_of = np.array([self.materials.index(s.material) for s in self.solids] + [0], np.uint8)
        density = np.zeros(shape, np.float32)
        activity = np.zeros((self.n_sources, *shape), np.float32)
        material = np.zeros(shape, np.uint8)
        axes = [(np.arange(n) - n / 2) * voxel_mm for n in shape]                                # low edges
        offsets = (np.arange(k) + 0.5) / k * voxel_mm
        y, z = axes[1][:, None] + 0.0, axes[2][None, :] + 0.0
        for i in range(shape[0]):                           # one slab at a time: memory stays small
            d = np.zeros(shape[1:])
            a = np.zeros((self.n_sources, *shape[1:]))
            for ox in offsets:
                for oy in offsets:
                    for oz in offsets:
                        w = self.which(axes[0][i] + ox, y + oy, z + oz)
                        d += dens_of[w]
                        a += np.moveaxis(act_of[w], -1, 0)
            density[i], activity[:, i] = d / k ** 3, a / k ** 3
            material[i] = mat_of[self.which(axes[0][i] + 0.5 * voxel_mm, y + 0.5 * voxel_mm, z + 0.5 * voxel_mm)]
        for p in self.points:
            idx = [int(np.floor(c / voxel_mm + n / 2)) for c, n in zip(p.position_mm, shape)]
            if all(0 <= j < n for j, n in zip(idx, shape)):
                activity[(slice(None), *idx)] += self._activities(p) * 1000.0 / (voxel_mm / 10.0) ** 3
        return Voxels(density, activity, material, list(self.materials), voxel_mm)

    def show(self, voxel_mm: float = 2.0, source: int = 0):
        """Three planes through the phantom, density on top and activity below (needs matplotlib). Returns the figure.
        The density is drawn as a CT is, denser brighter on black; the activity dark on white.

        The planes pass through the centre of the shape with the highest activity (the largest, if several share it;
        the centre of the field of view in a phantom without activity)."""
        import matplotlib.pyplot as plt

        n = int(2 * math.ceil(1.05 * max(self.extent_mm, 16.0 * voxel_mm) / voxel_mm))   # at least 32 voxels across
        v = self.voxelize(n, voxel_mm, supersample=2)
        act = v.activity[source]
        hot = [(float(self._activities(s)[source]), s.volume_mL, tuple(s.center_mm)) for s in self.solids]
        hot += [(np.inf, 0.0, tuple(p.position_mm)) for p in self.points if self._activities(p)[source] > 0]
        best = max(hot, key=lambda t: t[:2]) if hot else (0.0, 0.0, (0.0, 0.0, 0.0))   # the largest of the hottest
        centre = best[2] if best[0] > 0 else (0.0, 0.0, 0.0)
        c = tuple(int(np.clip(np.floor(x / voxel_mm + n / 2), 0, n - 1)) for x in centre)
        half = n * voxel_mm / 2
        fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.6), constrained_layout=True)
        planes = [("transaxial (x, y)", lambda a: a[:, :, c[2]].T, "x (mm)", "y (mm)"),
                  ("coronal (x, z)", lambda a: a[:, c[1], :].T, "x (mm)", "z (mm)"),
                  ("sagittal (y, z)", lambda a: a[c[0], :, :].T, "y (mm)", "z (mm)")]
        for row, (image, label, cmap) in enumerate([(v.density, "density (g/cm³)", "gray"),
                                                    (act, "activity (kBq/mL)", "Greys")]):
            for ax, (title, cut, xl, yl) in zip(axes[row], planes):
                im = ax.imshow(cut(image), cmap=cmap, origin="lower", extent=(-half, half, -half, half),
                               vmin=0, vmax=float(image.max()) or 1.0, interpolation="nearest")
                ax.set(title=title if row == 0 else "", xlabel=xl, ylabel=yl)
            fig.colorbar(im, ax=axes[row], label=label, fraction=0.025)
        return fig

    # -- for the simulation --------------------------------------------------------------------------------------------
    def _rows(self) -> np.ndarray:
        """The kernel's shapes [n, SHAPE_FIELDS] (cm, g/cm3): the solids in order, then the points."""
        rows = np.zeros((len(self.shapes), E.SHAPE_FIELDS), np.float32)
        for i, s in enumerate(self.solids):
            r = s._row()                                    # type, centre, half sizes (mm), axis
            rows[i, 0] = r[0]
            rows[i, 1:7] = np.array(r[1:7]) / 10.0
            rows[i, 7], rows[i, 8], rows[i, 9] = r[7], s.density, self.materials.index(s.material)
        for j, p in enumerate(self.points):
            i = len(self.solids) + j
            rows[i, 0] = E.SHAPE_TYPES["point"]
            rows[i, 1:4] = np.array(_three(p.position_mm, "position_mm")) / 10.0
        return rows

    def _emission(self, source: int) -> tuple[np.ndarray, float]:
        """For one source: each row's share of the photons proposed in it (a solid's whole volume times its
        concentration; a point's activity), and the decays per second of the phantom (its own volumes)."""
        full = np.array([self._activities(s)[source] * s.volume_mL * 1000.0 for s in self.solids]
                        + [self._activities(p)[source] * 1e6 for p in self.points])
        return full, float(self.activity_MBq[source]) * 1e6

    def key(self) -> str:
        """Identifies the phantom (cache keys)."""
        return repr([(type(s).__name__, s) for s in self.shapes])


# ---------------------------------------------------------------------------------------------------------------------
# Built in
# ---------------------------------------------------------------------------------------------------------------------
def uniform_cylinder(radius_mm: float = 100.0, length_mm: float = 200.0, activity=50.0, density: float = 1.0) -> Phantom:
    """A cylinder of water along the axis of rotation with a uniform activity (kBq/mL)."""
    return Phantom([Cylinder(radius_mm=radius_mm, length_mm=length_mm, activity=activity, density=density,
                             name="cylinder")], name="uniform cylinder")


def sphere_in_cylinder(sphere_radius_mm: float = 20.0, sphere_activity=500.0, sphere_center_mm=(0.0, 0.0, 0.0),
                       cylinder_radius_mm: float = 100.0, cylinder_length_mm: float = 200.0,
                       background_activity=50.0) -> Phantom:
    """A hot sphere in a cylinder of water (activities in kBq/mL)."""
    return Phantom([Cylinder(radius_mm=cylinder_radius_mm, length_mm=cylinder_length_mm, activity=background_activity,
                             name="cylinder"),
                    Sphere(radius_mm=sphere_radius_mm, center_mm=sphere_center_mm, activity=sphere_activity,
                           name="sphere")], name="sphere in a cylinder")


#: The NEMA body's six spheres: inner diameters (mm), in their order around the circle.
NEMA_SPHERES_MM = (10.0, 13.0, 17.0, 22.0, 28.0, 37.0)


def nema_iq(sphere_activity=600.0, background_activity=60.0, sphere_diameters_mm: Sequence[float] = NEMA_SPHERES_MM,
            lung_insert: bool = True) -> Phantom:
    """The NEMA NU 2 / IEC 61675-1 image quality body: six spheres around a lung insert in a body of water.

    The body's inside is 180 mm long; its cross-section is half a circle of radius 147 mm on top of a part 77 mm deep
    with rounded lower corners of radius 77 mm. The lung insert is a cylinder 50 mm across along the whole length, of
    density 0.30 g/cm3 and without activity, 35 mm above the half circle's centre: mid-height of the body, on the axis
    of rotation here. The spheres' centres are 57.2 mm from the insert's axis, 60 degrees apart, in a plane 68 mm from
    the body's lid. Walls (3 mm of PMMA, 1 mm of glass around the spheres) are left out.

    Args:
        sphere_activity, background_activity: kBq/mL (a number each, or one per source). Pass one activity per sphere
            as a list of six to fill them differently (0 for a cold sphere).
        sphere_diameters_mm: the spheres' inner diameters, in their order around the circle.
        lung_insert: False leaves the insert out.
    """
    y0 = -35.0                                              # the half circle's centre, below the insert's axis
    body = dict(density=1.0, activity=background_activity, material="water")
    per_sphere = sphere_activity if (isinstance(sphere_activity, (list, tuple))
                                     and len(sphere_activity) == len(sphere_diameters_mm)
                                     and len(sphere_diameters_mm) != 1) else [sphere_activity] * len(sphere_diameters_mm)
    shapes = [Cylinder(radius_mm=147.0, length_mm=180.0, center_mm=(0.0, y0, 0.0), name="body, upper", **body),
              Box(size_mm=(300.0, 150.0, 181.0), center_mm=(0.0, y0 - 75.0, 0.0), density=0.0012, material="air",
                  name="(air below the arc)"),
              Box(size_mm=(140.0, 77.0, 180.0), center_mm=(0.0, y0 - 38.5, 0.0), name="body, lower", **body),
              Cylinder(radius_mm=77.0, length_mm=180.0, center_mm=(-70.0, y0, 0.0), name="body, lower corner", **body),
              Cylinder(radius_mm=77.0, length_mm=180.0, center_mm=(70.0, y0, 0.0), name="body, lower corner", **body)]
    if lung_insert:
        shapes.append(Cylinder(radius_mm=25.0, length_mm=180.0, density=0.30, activity=0.0, name="lung insert"))
    z = 90.0 - 68.0
    for k, (d, a) in enumerate(zip(sphere_diameters_mm, per_sphere)):
        ang = math.radians(90.0 + 60.0 * k)
        shapes.append(Sphere(radius_mm=0.5 * float(d), center_mm=(57.2 * math.cos(ang), 57.2 * math.sin(ang), z),
                             activity=a, name=f"sphere {d:g} mm"))
    return Phantom(shapes, name="NEMA IQ body")


def point_sources(positions_mm: Sequence, activity_MBq=1.0, medium: Phantom | Sequence | None = None) -> Phantom:
    """Point sources, in air or inside a medium.

    Args:
        positions_mm: [(x, y, z), ...].
        activity_MBq: one number for every point, or one per point.
        medium: shapes (or a phantom) the points sit in, e.g. ``[Cylinder(radius_mm=100, length_mm=200)]`` for a
            cylinder of water without activity; None for air.
    """
    positions = [_three(p, "a position") for p in positions_mm]
    acts = [activity_MBq] * len(positions) if np.isscalar(activity_MBq) else list(activity_MBq)
    if len(acts) != len(positions):
        raise ValueError("one activity for every point, or one per point")
    shapes = list(medium.shapes) if isinstance(medium, Phantom) else list(medium or [])
    shapes += [Point(p, activity_MBq=a, name=f"point {k + 1}") for k, (p, a) in enumerate(zip(positions, acts))]
    return Phantom(shapes, name="point sources")
