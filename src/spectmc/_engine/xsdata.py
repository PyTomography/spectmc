"""Photon interaction data for the GPU Monte Carlo, from the library's own tables (``spectmc/data``).

WHERE THE NUMBERS COME FROM (``DATA.md``)
    Photoelectric, incoherent and coherent mass attenuation of Elam, Ravel & Sieber (2002) to 350 keV and NIST XCOM
    3.1 above it, with pair production; atomic form factors F(q) (Hubbell et al. 1975), incoherent scattering
    functions S(q), K edges, fluorescence yields, jump ratios and K lines (Elam).

WHAT THE GPU USES (per material, on a uniform 0.5 keV grid from 0 to 2700 keV; below 10 keV the 10 keV values, which
nothing reaches: photons stop far above it)
    * mass attenuation coefficients of the four processes (linear interpolation in energy);
    * Compton angular distribution: Klein-Nishina times S(x) / S(inf) (incoherent scattering function; no Doppler
      broadening). ``compton_norm`` is its integral over the sphere, so p(Omega) = KN S / N_C is a normalised pdf;
    * Rayleigh angular distribution: (1 + cos^2) / 2 F(x)^2 (the atom-fraction sum of the elements'), normalised by
      ``rayleigh_norm`` (closed form in cumulative integrals of F^2 over x^2); sampling draws x^2 from F^2 and accepts
      with (1 + cos^2) / 2;
    * K x-rays after photoabsorption: the probability that the absorption is in the K shell of element m = the share
      of m in the photoabsorption (mass fraction x Z^4 / A, divided by its jump ratio below its edge) x (1 - 1 / J_K)
      above its K edge, then the fluorescence yield and the intensity-weighted K-alpha and K-beta energies.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

HC_KEV_A = 12.398419843  # h c in keV Angstrom: x = sin(theta/2) E / HC
ME_KEV = 510.99895
DATA = Path(__file__).resolve().parent.parent / "data"


@dataclass(frozen=True)
class XrayElement:
    symbol: str
    Z: int
    omega_K: float  # K fluorescence yield
    e_ka_keV: float  # mean K-alpha energy
    e_kb_keV: float  # mean K-beta energy
    p_ka: float  # probability of K-alpha (else K-beta)
    k_edge_keV: float
    wz: float  # photoabsorption weight: mass fraction x Z^4 / A
    jump: float  # K-shell jump ratio


@dataclass(frozen=True)
class Element:
    """One element's photon interaction data, as tabulated (``elements.npz``).

    Attributes:
        symbol, Z, A: the element, its atomic number and its atomic mass (g/mol).
        energy_keV: [n] the tables' energies, 10 to 2700 keV: log-spaced, with a pair of nodes around every absorption
            edge of every element and one at the pair-production threshold.
        photoelectric, compton, coherent, pair: [n] mass attenuation coefficients, cm2/g.
        x: [m] momentum transfer sin(theta / 2) / lambda, 1/Angstrom, 0 to 30.
        form_factor: [m] the atomic form factor F(x) (Z at x = 0): coherent scattering's angular distribution is
            (1 + cos^2 theta) / 2 x F(x)^2.
        scattering_function: [m] the incoherent scattering function S(x) (0 at x = 0, Z at large x): Compton
            scattering's angular distribution is Klein-Nishina x S(x).
        k_edge_keV, fluorescence_yield, jump_ratio: the K shell's edge, the probability that a K vacancy gives an
            x-ray, and the ratio of the photoabsorption just above the edge to just below it; zeros for an element
            whose K edge is below 10 keV (its x-rays are not simulated).
        k_lines_keV, k_line_intensity: [3] K-alpha1, K-alpha2 and K-beta energies and their shares.
    """

    symbol: str
    Z: int
    A: float
    energy_keV: np.ndarray
    photoelectric: np.ndarray
    compton: np.ndarray
    coherent: np.ndarray
    pair: np.ndarray
    x: np.ndarray
    form_factor: np.ndarray
    scattering_function: np.ndarray
    k_edge_keV: float
    fluorescence_yield: float
    jump_ratio: float
    k_lines_keV: np.ndarray
    k_line_intensity: np.ndarray


#: The energy grid the transport reads every material on: 0, 0.5, ... 2700 keV. Below 10 keV a table keeps its 10 keV
#: value (no photon is followed that low).
GRID_KEV = np.arange(0.0, 2700.0 + 0.25, 0.5)
TABLE_FLOOR_KEV = 10.0


def _on_grid(energy_keV: np.ndarray, values: np.ndarray, grid: np.ndarray = GRID_KEV) -> np.ndarray:
    """A table on the transport's grid, interpolated in log-log (as attenuation tables are read)."""
    y = np.maximum(np.asarray(values, np.float64), 1e-300)
    return np.exp(np.interp(np.log(np.maximum(grid, TABLE_FLOOR_KEV)), np.log(np.asarray(energy_keV, np.float64)),
                            np.log(y)))


@dataclass
class Material:
    """A material as the transport reads it: everything a photon's fate in it is drawn from.

    Attributes:
        name, density_g_cm3: its name and nominal density (a patient's voxels and a phantom's shapes carry their own
            density; the camera's parts have this one).
        energy_keV: [5401] 0, 0.5, ... 2700 keV.
        photo, compton, coherent, pair: [5401] mass attenuation coefficients, cm2/g (``mu_mass`` interpolates).
        x_mom: [4096] momentum transfer sin(theta / 2) / lambda, 1/Angstrom, 0 to 30.
        s_ratio: [4096] the incoherent scattering function over its value at the table's end (S / Z for an element).
        ff2: [4096] the squared form factor (the atom-fraction sum of the elements').
        xrays: the elements whose K x-rays are simulated (K edge above 10 keV), at most three.
        wz_rest: the photoabsorption weight (mass fraction x Z^4 / A) of the other elements.
        composition, mass_fractions: the elements and their mass fractions (empty for a material given as tables).
    """

    name: str
    density_g_cm3: float
    energy_keV: np.ndarray  # 0, 0.5, 1, ... keV
    photo: np.ndarray  # cm2/g
    compton: np.ndarray
    coherent: np.ndarray
    pair: np.ndarray
    x_mom: np.ndarray  # 1/Angstrom
    s_ratio: np.ndarray  # incoherent scattering function / its value at the table's end
    ff2: np.ndarray  # form factor squared (atom-fraction sum of the elements')
    xrays: list[XrayElement] = field(default_factory=list)
    wz_rest: float = 0.0  # photoabsorption weight of the elements without K x-rays
    composition: list[str] = field(default_factory=list)
    mass_fractions: list[float] = field(default_factory=list)

    @property
    def total(self) -> np.ndarray:
        return self.photo + self.compton + self.coherent + self.pair

    def mu_mass(self, e_keV, kind: str = "total") -> np.ndarray:
        """Mass attenuation coefficient (cm2/g) at ``e_keV`` (linear interpolation, as the kernel); ``kind`` is
        "total", "photo", "compton", "coherent" or "pair"."""
        tab = self.total if kind == "total" else getattr(self, kind)
        return np.interp(np.asarray(e_keV, float), self.energy_keV, tab)

    def s_over_z(self, x) -> np.ndarray:
        return np.interp(np.asarray(x, float), self.x_mom, self.s_ratio, right=1.0)

    def f2(self, x) -> np.ndarray:
        x = np.asarray(x, float)
        f = np.interp(x, self.x_mom, self.ff2)
        tail = x > self.x_mom[-1]  # beyond the table: F ~ x^-2
        if np.any(tail):
            f = np.where(tail, self.ff2[-1] * (self.x_mom[-1] / np.maximum(x, 1e-30)) ** 4, f)
        return f

    # -- making one ------------------------------------------------------------------------------------------------
    @classmethod
    def from_elements(cls, name: str, density_g_cm3: float, mass_fractions: dict) -> "Material":
        """A compound or mixture of elements: ``Material.from_elements("pmma", 1.19, {"H": 0.0805, "C": 0.5998,
        "O": 0.3196})``.

        Attenuation coefficients add by mass fraction; the scattering function and the squared form factor by atom
        fraction; K x-rays come from the elements with a K edge above 10 keV (the three with the most photoabsorption).
        """
        symbols = list(mass_fractions)
        w = np.array([float(mass_fractions[s]) for s in symbols])
        if w.size == 0 or np.any(w < 0) or not w.sum() > 0:
            raise ValueError("mass fractions must be positive")
        w = w / w.sum()
        els = [element(s) for s in symbols]
        e = els[0].energy_keV
        mix = lambda k: _on_grid(e, sum(wi * getattr(el, k) for wi, el in zip(w, els)))
        pair = mix("pair")
        pair[GRID_KEV <= 2.0 * ME_KEV] = 0.0
        atoms = w / np.array([el.A for el in els])
        atoms = atoms / atoms.sum()
        S = sum(a * el.scattering_function for a, el in zip(atoms, els))
        F2 = sum(a * el.form_factor ** 2 for a, el in zip(atoms, els))
        xrays, rest = [], 0.0
        for wi, el in zip(w, els):
            wz = float(wi * el.Z ** 4 / el.A)
            if el.k_edge_keV > 0:
                i = el.k_line_intensity
                xrays.append(XrayElement(symbol=el.symbol, Z=el.Z, omega_K=el.fluorescence_yield,
                                         e_ka_keV=float((el.k_lines_keV[:2] * i[:2]).sum() / i[:2].sum()),
                                         e_kb_keV=float(el.k_lines_keV[2]), p_ka=float(i[:2].sum() / i.sum()),
                                         k_edge_keV=el.k_edge_keV, wz=wz, jump=el.jump_ratio))
            else:
                rest += wz
        xrays.sort(key=lambda x: -x.wz)
        rest += sum(x.wz for x in xrays[MAX_XRAY_ELEMENTS:])
        return cls(name=str(name), density_g_cm3=float(density_g_cm3), energy_keV=GRID_KEV, photo=mix("photoelectric"),
                   compton=mix("compton"), coherent=mix("coherent"), pair=pair, x_mom=els[0].x, s_ratio=S / S[-1],
                   ff2=F2, xrays=xrays[:MAX_XRAY_ELEMENTS], wz_rest=rest, composition=symbols,
                   mass_fractions=[float(v) for v in w])

    @classmethod
    def from_tables(cls, name: str, density_g_cm3: float, energy_keV, photoelectric, compton, coherent, pair=None,
                    angles_like: str = "water", x=None, scattering_function=None, form_factor_squared=None,
                    xrays_like: str | None = None) -> "Material":
        """A material from your own attenuation tables: mass attenuation coefficients (cm2/g) of each process at
        ``energy_keV`` (ascending, covering the energies simulated; they are read in log-log and held constant beyond
        the table's ends).

        The directions photons scatter into need two more functions of the momentum transfer ``x`` =
        sin(theta / 2) / lambda (1/Angstrom): the incoherent ``scattering_function`` S(x) (any scale: its ratio to its
        last value is used) and the ``form_factor_squared`` F(x)^2. Give all three, or neither and they are taken
        from the library's material ``angles_like``. K x-rays are those of the library's material ``xrays_like``
        (none by default).
        """
        e = np.asarray(energy_keV, np.float64)
        if e.ndim != 1 or e.size < 2 or np.any(np.diff(e) <= 0):
            raise ValueError("energy_keV must be ascending")
        tables = {}
        for key, values in (("photo", photoelectric), ("compton", compton), ("coherent", coherent),
                            ("pair", np.zeros_like(e) if pair is None else pair)):
            v = np.asarray(values, np.float64)
            if v.shape != e.shape or np.any(v < 0) or not np.all(np.isfinite(v)):
                raise ValueError(f"{key}: one finite value >= 0 (cm2/g) per energy")
            tables[key] = np.where(_on_grid(e, v) > 1e-200, _on_grid(e, v), 0.0)
        tables["pair"][GRID_KEV <= 2.0 * ME_KEV] = 0.0
        like = load_material(angles_like)
        given = [a is not None for a in (x, scattering_function, form_factor_squared)]
        if any(given) and not all(given):
            raise ValueError("give x, scattering_function and form_factor_squared together, or none of them")
        if all(given):
            xs, S, F2 = (np.asarray(a, np.float64) for a in (x, scattering_function, form_factor_squared))
            if not (xs.shape == S.shape == F2.shape) or np.any(np.diff(xs) <= 0) or not S[-1] > 0:
                raise ValueError("x ascending, with one scattering_function and form_factor_squared value each")
            s_ratio = np.interp(like.x_mom, xs, S / S[-1], right=1.0)
            ff2 = np.interp(like.x_mom, xs, F2)
            beyond = like.x_mom > xs[-1]                           # F^2 falls as x^-4 beyond the table
            ff2[beyond] = F2[-1] * (xs[-1] / like.x_mom[beyond]) ** 4
        else:
            s_ratio, ff2 = like.s_ratio, like.ff2
        xr = load_material(xrays_like) if xrays_like else None
        return cls(name=str(name), density_g_cm3=float(density_g_cm3), energy_keV=GRID_KEV, x_mom=like.x_mom,
                   s_ratio=s_ratio, ff2=ff2, xrays=list(xr.xrays) if xr else [], wz_rest=xr.wz_rest if xr else 1.0,
                   **tables)


@lru_cache(maxsize=1)
def _element_tables() -> dict:
    with np.load(DATA / "elements.npz") as z:
        return {k: z[k] for k in z.files}


def element_symbols() -> list[str]:
    """The elements the library has tables for, by atomic number."""
    z = _element_tables()
    return [str(s) for _, s in sorted(zip(z["atomic_number"], z["symbols"]))]


@lru_cache(maxsize=64)
def element(symbol: str) -> Element:
    """One element's tables."""
    z = _element_tables()
    symbols = [str(s) for s in z["symbols"]]
    if symbol not in symbols:
        raise KeyError(f"no element {symbol!r}; the library has {', '.join(symbols)}")
    j = symbols.index(symbol)
    return Element(symbol=symbol, Z=int(z["atomic_number"][j]), A=float(z["atomic_mass"][j]),
                   energy_keV=z["energy_keV"], photoelectric=z["mu_photo"][j], compton=z["mu_incoherent"][j],
                   coherent=z["mu_coherent"][j], pair=z["mu_pair"][j], x=z["form_factor_q"],
                   form_factor=z["form_factor"][j], scattering_function=z["scatter_function"][j],
                   k_edge_keV=float(z["k_edge_keV"][j]), fluorescence_yield=float(z["k_fluorescence_yield"][j]),
                   jump_ratio=float(z["k_jump_ratio"][j]), k_lines_keV=z["k_line_keV"][j],
                   k_line_intensity=z["k_line_intensity"][j])


@lru_cache(maxsize=1)
def _recipes() -> dict:
    """The library's materials: name -> {"density_g_cm3", "mass_fractions": {symbol: fraction}, "source"}."""
    return json.loads((DATA / "materials.json").read_text())


_REGISTERED: dict[str, Material] = {}   # materials added with register()
_BUILT: dict[str, Material] = {}


def material_names() -> list[str]:
    """The materials that can be named: the library's and those registered."""
    return sorted(set(_recipes()) | set(_REGISTERED))


def register(material: Material) -> Material:
    """Make ``material`` available under its name, to a camera's parts, a patient's tissues and a phantom's shapes. A
    name of the library's own (``"water"``) is replaced, for this session."""
    if not isinstance(material, Material):
        raise TypeError("register takes a Material (Material.from_elements, Material.from_tables)")
    if material.energy_keV.shape != GRID_KEV.shape:
        raise ValueError("the material is not on the transport's energy grid: make it with Material.from_tables")
    _REGISTERED[material.name] = material
    return material


def unregister(name: str) -> None:
    """Forget a registered material (a replaced library material is the library's again)."""
    _REGISTERED.pop(name, None)


def load_material(name: str) -> Material:
    """The material ``name`` on the kernel's energy grid."""
    if name in _REGISTERED:
        return _REGISTERED[name]
    if name not in _BUILT:
        recipes = _recipes()
        if name not in recipes:
            raise KeyError(f"no material {name!r}; there are {material_names()}")
        r = recipes[name]
        _BUILT[name] = Material.from_elements(name, r["density_g_cm3"], r["mass_fractions"])
    return _BUILT[name]


# ---------------------------------------------------------------------------------------------------------------
# Angular distributions
# ---------------------------------------------------------------------------------------------------------------
def klein_nishina(e_keV, mu) -> np.ndarray:
    """Klein-Nishina dsigma/dOmega / r_e^2 = 0.5 (k'/k)^2 (k'/k + k/k' - sin^2)."""
    k = np.asarray(e_keV, float) / ME_KEV
    mu = np.asarray(mu, float)
    r = 1.0 / (1.0 + k * (1.0 - mu))
    return 0.5 * r * r * (r + 1.0 / r - (1.0 - mu * mu))


def x_of(e_keV, mu) -> np.ndarray:
    """Momentum transfer x = sin(theta/2) / lambda (1/Angstrom)."""
    return np.asarray(e_keV, float) / HC_KEV_A * np.sqrt(np.clip(0.5 * (1.0 - np.asarray(mu, float)), 0.0, 1.0))


def compton_norm(mat: Material, e_keV: np.ndarray, n_mu: int = 512) -> np.ndarray:
    """N_C(E) = integral over the sphere of KN(E, theta) S(x) / S(inf) (units r_e^2 sr)."""
    xg, wg = np.polynomial.legendre.leggauss(n_mu)
    e = np.asarray(e_keV, float)[:, None]
    f = klein_nishina(e, xg[None]) * mat.s_over_z(x_of(e, xg[None]))
    return 2.0 * np.pi * (f * wg[None]).sum(axis=1)


def rayleigh_grid(n: int = 1024, x_max: float = 400.0) -> np.ndarray:
    """x^2 grid for the Rayleigh tables: x = 0 and log-spaced 1e-3 .. x_max (1/Angstrom)."""
    x = np.concatenate([[0.0], np.geomspace(1e-3, x_max, n - 1)])
    return x * x


def rayleigh_cumulative(mat: Material, x2: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cumulative integrals A_n(X) = int_0^X y^n F^2(sqrt y) dy (n = 0, 1, 2) on the grid ``x2`` (trapezoid on a
    4x refined grid, then sampled back)."""
    fine = np.interp(np.linspace(0, x2.size - 1, 4 * (x2.size - 1) + 1), np.arange(x2.size), x2)
    g = mat.f2(np.sqrt(fine))
    out = []
    for n in range(3):
        h = g * fine ** n
        c = np.concatenate([[0.0], np.cumsum(0.5 * (h[1:] + h[:-1]) * np.diff(fine))])
        out.append(c[::4].copy())
    return out[0], out[1], out[2]


def rayleigh_norm(mat: Material, e_keV: np.ndarray, x2: np.ndarray | None = None) -> np.ndarray:
    """N_R(E) = integral over the sphere of (1 + cos^2)/2 F^2. With y = x^2, cos = 1 - 2 y / ym (ym = (E/hc)^2):
    N_R = 2 pi (2 / ym) [A0 - 2 A1 / ym + 2 A2 / ym^2] evaluated at ym."""
    x2 = rayleigh_grid() if x2 is None else x2
    a0, a1, a2 = rayleigh_cumulative(mat, x2)
    ym = (np.asarray(e_keV, float) / HC_KEV_A) ** 2
    ym = np.maximum(ym, 1e-12)
    A0 = np.interp(ym, x2, a0)
    A1 = np.interp(ym, x2, a1)
    A2 = np.interp(ym, x2, a2)
    return 2.0 * np.pi * (2.0 / ym) * (A0 - 2.0 * A1 / ym + 2.0 * A2 / ym ** 2)


def xray_probability(mat: Material, e_keV: float) -> list[tuple[XrayElement, float]]:
    """[(element, probability that a photoabsorption at e_keV emits a K x-ray of that element)]."""
    denom = mat.wz_rest + sum(x.wz * (1.0 if e_keV > x.k_edge_keV else 1.0 / x.jump) for x in mat.xrays)
    out = []
    for x in mat.xrays:
        p = 0.0
        if e_keV > x.k_edge_keV and denom > 0:
            p = x.wz / denom * (1.0 - 1.0 / x.jump) * x.omega_K
        out.append((x, p))
    return out


# ---------------------------------------------------------------------------------------------------------------
# Tables for the GPU
# ---------------------------------------------------------------------------------------------------------------
T_X0 = 1e-3  # S and F^2 tabulated on t = log(x + T_X0)
N_T = 2048
T_MAX_X = 400.0
N_RAY = 1024
XRAY_FIELDS = 8  # per element: k_edge, wz, jump, omega, p_ka, e_ka, e_kb, unused
MAX_XRAY_ELEMENTS = 3


@dataclass
class GpuTables:
    """Host arrays laid out for the kernel (``engine`` uploads them)."""

    names: list[str]
    e_step: float
    n_e: int
    xs: np.ndarray  # [n_mat, 4, n_e] cm2/g: photo, compton, coherent, pair
    nc: np.ndarray  # [n_mat, n_e] Compton normalisation
    nr: np.ndarray  # [n_mat, n_e] Rayleigh normalisation
    sz: np.ndarray  # [n_mat, N_T] S/S(inf) on the t grid
    f2: np.ndarray  # [n_mat, N_T] F^2 on the t grid
    t0: float
    dt: float
    ray_x2: np.ndarray  # [N_RAY]
    ray_cum: np.ndarray  # [n_mat, N_RAY] cumulative F^2 in x^2
    xray: np.ndarray  # [n_mat, MAX_XRAY_ELEMENTS, XRAY_FIELDS]
    xray_rest: np.ndarray  # [n_mat]
    density: np.ndarray  # [n_mat] nominal densities

    def index(self, name: str) -> int:
        return self.names.index(name)


def build_tables(materials: list[Material]) -> GpuTables:
    e = materials[0].energy_keV
    for m in materials[1:]:
        if m.energy_keV.shape != e.shape or not np.allclose(m.energy_keV, e):
            raise ValueError(f"Material {m.name} uses another energy grid")
    step = float(e[1] - e[0])
    if not np.allclose(np.diff(e), step):
        raise ValueError("Cross-section energy grid is not uniform")
    n_mat = len(materials)
    xs = np.stack([np.stack([m.photo, m.compton, m.coherent, m.pair]) for m in materials]).astype(np.float32)
    e_eval = np.maximum(e, 1.0)
    nc = np.stack([compton_norm(m, e_eval) for m in materials]).astype(np.float32)
    x2 = rayleigh_grid(N_RAY, T_MAX_X)
    nr = np.stack([rayleigh_norm(m, e_eval, x2) for m in materials]).astype(np.float32)
    t0 = math.log(T_X0)
    dt = (math.log(T_MAX_X + T_X0) - t0) / (N_T - 1)
    xt = np.exp(t0 + dt * np.arange(N_T)) - T_X0
    sz = np.stack([m.s_over_z(xt) for m in materials]).astype(np.float32)
    f2 = np.stack([m.f2(xt) for m in materials]).astype(np.float32)
    cum = np.stack([rayleigh_cumulative(m, x2)[0] for m in materials]).astype(np.float32)
    xr = np.zeros((n_mat, MAX_XRAY_ELEMENTS, XRAY_FIELDS), np.float32)
    rest = np.zeros(n_mat, np.float32)
    for i, m in enumerate(materials):
        rest[i] = m.wz_rest
        for j, x in enumerate(m.xrays[:MAX_XRAY_ELEMENTS]):
            xr[i, j] = [x.k_edge_keV, x.wz, x.jump, x.omega_K, x.p_ka, x.e_ka_keV, x.e_kb_keV, 0.0]
    return GpuTables(names=[m.name for m in materials], e_step=step, n_e=int(e.size), xs=xs, nc=nc, nr=nr, sz=sz,
                     f2=f2, t0=t0, dt=dt, ray_x2=x2.astype(np.float32), ray_cum=cum, xray=xr, xray_rest=rest,
                     density=np.array([m.density_g_cm3 for m in materials], np.float32))
