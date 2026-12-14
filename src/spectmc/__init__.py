"""spectmc: Monte Carlo projection and back projection for SPECT on the GPU.

A problem is a set of sources (one image each) seen through a set of energy windows; a source is a nuclide, alone or
with its daughters, named in words. One source and one window is the smallest case of it.

    camera = spectmc.Camera(spectmc.Collimator(hole_diameter_mm=4.0, septal_thickness_mm=2.0, hole_length_mm=59.7),
                            crystal_mm=9.525, energy_resolution=lambda E: 0.099 * 140.5 * (E / 140.5) ** 0.5,
                            intrinsic_fwhm_mm=3.8)                     # energy resolution: any FWHM(E), keV
    simulator = spectmc.Simulator(camera,
                                  sources=["Ac-225 + daughters before Bi-213", "Bi-213 + daughters"],
                                  windows=[(195.0, 240.0), (396.0, 484.0)],
                                  angles_deg=angles_deg, radii_mm=radii_mm, density=density, voxel_mm=4.7952)
    spectrum = simulator.spectrum(decays, histories_per_view=2e6)  # counts per keV in one view, photon by photon
    counts = simulator.project(decays, histories_per_view=2e6)   # [source, x, y, z] -> [window, view, r, z], from the ARF
    parts = simulator.project(decays, 2e6, arf=False, components=True)  # photon by photon, as a matrix of what happened
    back_projector = simulator.backprojector()                   # built once, then cached
    images = back_projector(counts)                              # [window, view, r, z] -> [source, x, y, z]

``spectmc.psf_kernels`` gives the camera's response to a point in air at any distance, the kernels an analytic system
matrix convolves with. The library depends on NumPy, SciPy and PyTorch (for its CUDA runtime and the back projector's
tensor maths) and on nothing else: the camera is described by numbers, and the physics data it needs are inside it
(``DATA.md``).
"""
from .backprojector import BackProjector
from .cache import cache_dir
from .camera import AngularResponse, Camera, Collimator, EnergyResolution, angular_response, camera_table, energy_resolution
from . import dicom, phantoms, physics
from .decay import Source, nuclides, source, sources
from .patient import Patient
from .phantoms import Phantom
from .psf import PSFKernels, psf_kernels
from .simulator import Components, Simulator, Spectrum
from ._engine.xsdata import load_material as _load_material
from ._engine.xsdata import material_names as materials


def mass_attenuation(material: str, energy_keV):
    """A material's mass attenuation coefficient (cm2/g) at ``energy_keV``, from the data the transport uses: e.g. a
    patient's density is an attenuation map divided by water's."""
    return _load_material(material).mu_mass(energy_keV)


__version__ = "0.3.0"
__all__ = ["AngularResponse", "BackProjector", "Camera", "Collimator", "Components", "EnergyResolution", "PSFKernels", "Patient", "Phantom", "Simulator", "Source",
           "Spectrum", "angular_response", "cache_dir", "camera_table", "energy_resolution", "mass_attenuation", "materials", "nuclides",
           "phantoms", "physics", "psf_kernels", "source", "sources"]
