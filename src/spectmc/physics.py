"""The physics data behind the simulation: read it, plot it, replace it.

Everything a photon's fate is drawn from is in three files of the package (``DATA.md`` gives their sources):

``elements.npz``
    Per element (``physics.element("Pb")``): mass attenuation coefficients of photoelectric absorption, Compton
    (incoherent) scattering, coherent (Rayleigh) scattering and pair production from 10 to 2700 keV; the atomic form
    factor F(x) and the incoherent scattering function S(x); the K shell's edge, fluorescence yield, jump ratio and
    x-ray lines.
``materials.json``
    The materials (``physics.material("water")``): a density and the mass fractions of its elements. A material's
    tables are built from its elements' when it is first used.
``nuclides.json``
    Decay data (``spectmc.source("Lu-177")``, ``physics.nuclide("Lu-177")``): half-lives, decay branches and photon
    emissions.

Your own data goes in the same way: ``Material.from_elements`` for another composition, ``Material.from_tables`` for
your own attenuation tables, then ``physics.register`` to use it by name in a camera, a patient or a phantom.
"""
from __future__ import annotations

import numpy as np

from . import decay as _decay
from ._engine import xsdata as _x
from ._engine.xsdata import Element, Material, XrayElement, register, unregister

__all__ = ["Element", "Material", "XrayElement", "coherent_angular_pdf", "compton_angular_pdf", "compton_energy",
           "element", "elements", "material", "materials", "nuclide", "register", "unregister", "xray_probabilities"]

ME_KEV = _x.ME_KEV


def elements() -> list[str]:
    """The elements the library has tables for."""
    return _x.element_symbols()


def element(symbol: str) -> Element:
    """One element's tables as they are stored (``Element``)."""
    return _x.element(symbol)


def materials() -> dict:
    """The materials that can be named: {name: {"density_g_cm3", "mass_fractions", "source"}} for the library's, and
    {"density_g_cm3", "registered": True} for those added with ``register``."""
    out = {n: dict(r) for n, r in _x._recipes().items()}
    for n, m in _x._REGISTERED.items():
        out[n] = {"density_g_cm3": m.density_g_cm3, "mass_fractions": dict(zip(m.composition, m.mass_fractions)),
                  "registered": True}
    return dict(sorted(out.items()))


def material(name: str) -> Material:
    """A material as the transport reads it (``Material``): its tables on the 0.5 keV grid."""
    return _x.load_material(name)


def nuclide(name: str) -> dict:
    """One nuclide's decay data as stored: {"half_life_s", "branches", "photons": [[keV, photons per decay], ...],
    ...}."""
    return _decay.nuclide_record(name)


def compton_energy(energy_keV, cos_theta):
    """The energy (keV) of a photon of ``energy_keV`` after Compton scattering through an angle of cosine
    ``cos_theta`` (a free electron at rest: no Doppler broadening)."""
    e = np.asarray(energy_keV, float)
    return e / (1.0 + e / ME_KEV * (1.0 - np.asarray(cos_theta, float)))


def compton_angular_pdf(material_name: str, energy_keV: float, cos_theta) -> np.ndarray:
    """Probability per steradian that a Compton scatter in the material sends a photon of ``energy_keV`` through an
    angle of cosine ``cos_theta``: Klein-Nishina x S(x) / S(inf), normalised over the sphere (what the kernel draws
    from)."""
    m = material(material_name)
    mu = np.asarray(cos_theta, float)
    f = _x.klein_nishina(energy_keV, mu) * m.s_over_z(_x.x_of(energy_keV, mu))
    return f / float(_x.compton_norm(m, np.array([float(energy_keV)]))[0])


def coherent_angular_pdf(material_name: str, energy_keV: float, cos_theta) -> np.ndarray:
    """Probability per steradian that a coherent (Rayleigh) scatter in the material turns a photon of ``energy_keV``
    through an angle of cosine ``cos_theta``: (1 + cos^2) / 2 x F(x)^2, normalised over the sphere."""
    m = material(material_name)
    mu = np.asarray(cos_theta, float)
    f = 0.5 * (1.0 + mu * mu) * m.f2(_x.x_of(energy_keV, mu))
    return f / float(_x.rayleigh_norm(m, np.array([float(energy_keV)]))[0])


def xray_probabilities(material_name: str, energy_keV: float) -> dict:
    """{element: the probability that a photoabsorption at ``energy_keV`` in the material is followed by a K x-ray of
    that element} (elements with a K edge above 10 keV)."""
    return {x.symbol: float(p) for x, p in _x.xray_probability(material(material_name), float(energy_keV))}
