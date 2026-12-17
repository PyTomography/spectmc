# spectmc

A Monte Carlo SPECT simulator on the GPU.

Describe a gamma camera, an object and its radioactive sources, and `spectmc` gives what the camera records: energy
spectra, projections in every energy window, and what happened to each photon on the way (scatter in the object,
geometric response, septal penetration, collimator scatter, lead x-rays, backscatter). It also gives the transpose of its projection, so that
images can be reconstructed with the simulation as their whole system model, and the camera's response to a point at
any distance, the kernels of an analytic system matrix.

It is a stand-alone library. It is told the camera and the scan as numbers and arrays, and it carries its own physics
data, which you can read, plot and replace. It imports nothing from PyTomography, spectarf, SIMIND or any other
imaging package; reconstruction packages call it.

**Documentation and tutorials:** the `docs/` folder of the [repository](https://github.com/PyTomography/spectmc) (build with `python -m sphinx -b html docs docs/_build/html`). The eight
tutorials are also plain scripts in `docs/tutorials/src`.

## Install

```
pip install torch --index-url https://download.pytorch.org/whl/cu128     # a CUDA build of PyTorch
pip install spectmc
```

On Windows and Linux it needs an NVIDIA GPU and a CUDA build of PyTorch: install that first, because on Windows
`pip install torch` alone gives a build without CUDA. The kernels are CUDA C++ compiled at first use with the NVRTC that PyTorch ships, so no
compiler or CUDA toolkit has to be installed. Dependencies: NumPy, SciPy, PyTorch; `pip install spectmc[plot]` adds
Matplotlib for `Phantom.show()`. Developed and tested on Windows.

On a Mac with Apple Silicon the kernels run on the Apple GPU through Metal: `pip install spectmc` is all it takes (it
installs PyObjC's Metal bindings there; no Xcode needed). The same CUDA C++ source is translated to the Metal Shading
Language at first use.

Without an NVIDIA or Apple GPU the kernels are compiled with the system's C++ compiler (`c++`) and run on the CPU's
cores, which is slow but gives the same results. `SPECTMC_BACKEND=cuda`, `metal` or `cpu` chooses.

## Use

```python
import numpy as np, spectmc
from spectmc import phantoms

camera = spectmc.Camera(
    spectmc.Collimator(hole_diameter_mm=2.94, septal_thickness_mm=1.14, hole_length_mm=40.64),   # hexagonal holes, lead
    crystal_mm=9.525,                                                   # NaI, with 1 mm of aluminium in front
    energy_resolution=lambda E: 0.099 * 140.5 * np.sqrt(E / 140.5),     # FWHM in keV: any function of the energy
    intrinsic_fwhm_mm=3.8,                                              # at 140 keV
)
phantom = phantoms.nema_iq(sphere_activity=600, background_activity=60)  # kBq/mL; shapes, simulated as shapes
simulator = spectmc.Simulator(camera, sources=["Lu-177"], windows=[(101.7, 124.3), (187.6, 229.2)],
                              angles_deg=angles, radii_mm=radii, phantom=phantom, pixel_mm=4.0, bins=128)

spectrum = simulator.spectrum(histories_per_view=1e7)                   # counts per second per keV
parts = simulator.project(histories_per_view=1e8, arf=False, components=True)   # every photon through the camera
rate = simulator.project(histories_per_view=1e8)                        # from the camera's ARF: [window, view, r, z]
```

### The routines

| Routine | Gives | Camera |
|---|---|---|
| `simulator.spectrum(...)` | the energy spectrum, by how often photons scattered in the object | photon by photon |
| `simulator.project(..., arf=False)` | counts in every window, view and bin | photon by photon |
| `components=True` on either | the same as a matrix: scatter in the object × collimator (geometric, penetration, scatter, x-rays) × backscatter | photon by photon |
| `simulator.build_arf()` | the camera's response to any photon, tabulated once and cached | |
| `simulator.project(...)` | counts in every window, view and bin | from the ARF |
| `simulator.backprojector()` | the transpose of `project` | from the ARF |
| `spectmc.psf_kernels(...)` | the response to a point at any distance | from the ARF |
| `simulator.save_dicom(...)`, `spectmc.dicom.save_ct(...)` | a scan as a DICOM NM file and its object as a CT series, for software that reconstructs from DICOM (`pip install spectmc[dicom]`) | |

### The object

| Given as | What it is |
|---|---|
| `phantom=` | a `spectmc.phantoms.Phantom`: spheres, ellipsoids, cylinders, boxes and points, simulated as shapes. It carries its activity, so the routines give counts per second. Built in: `sphere_in_cylinder`, `nema_iq`, `uniform_cylinder`, `point_sources`. |
| `density=` | a patient as water of each voxel's density, on a cubic grid (what an attenuation map gives). The routines take `decays[source, x, y, z]`. |
| `patient=` | a `spectmc.Patient`: a tissue and a density in every voxel, e.g. `Patient.from_hu(ct)`. |

### Sources × windows

A problem is set up as sources × windows: the images you want, one per source, and the energy windows you measured.
Every source can be counted in every window.

```python
simulator = spectmc.Simulator(
    camera,
    sources=["Ac-225 + daughters before Bi-213", "Bi-213 + daughters"],  # one image each
    windows=[(195.0, 240.0), (396.0, 484.0)],                            # keV: Fr-221's 218 and Bi-213's 440 keV
    angles_deg=angles, radii_mm=radii, density=density, voxel_mm=4.8)
counts = simulator.project(decays, histories_per_view=2e6)    # decays [source, x, y, z] -> counts [window, view, r, z]
back_projector = simulator.backprojector()                    # built once per system, then cached
images = back_projector(counts)                               # [window, view, r, z] -> [source, x, y, z]: the transpose
```

Projection is linear in the sources and `back_projector` is its transpose, which is all an iterative reconstruction
needs. Arrays may be NumPy arrays or PyTorch tensors; what comes back is of the same kind.

### Naming a source

A source is a nuclide, alone or with its daughters, and its name says which:

| Name | Holds |
|---|---|
| `"Lu-177"` | the nuclide alone |
| `"Ac-225 + daughters"` | Ac-225 and every daughter in equilibrium with it |
| `"Ac-225 + daughters before Bi-213"` | the same, up to and not including Bi-213: Ac-225, Fr-221, At-217 (and Rn-217) |
| `"Bi-213 + daughters"` | Bi-213 and every daughter in equilibrium with it: Bi-213, Po-213, Tl-209 |

The image of a source is the activity of its first nuclide; the other members decay where it does, at the activities
of transient equilibrium. `spectmc.source(name).describe()` lists a source's members; `spectmc.nuclides()` lists the
nuclides with decay data; `spectmc.Source.from_lines(...)` makes a source from your own lines.

### The physics data

`spectmc.physics` reads everything the transport draws from: per-element attenuation coefficients, form factors and
scattering functions (`physics.element`), the materials built from them (`physics.material`), and decay data
(`physics.nuclide`). `Material.from_elements` and `Material.from_tables` make your own, and `physics.register` puts it
to use. Sources are in [DATA.md](https://github.com/PyTomography/spectmc/blob/main/DATA.md).

## Geometry and units

Lengths are in mm, energies in keV, densities in g/cm³.

The object is a cubic grid `[n, n, n]` of voxels centred on the camera's axis of rotation, the z axis. A view at
angle b has its detector at distance R from the axis (to the collimator's face), facing it. The detector's normal is
n = (sin b, cos b, 0); its bins run along t = (−cos b, sin b, 0) (index r) and along z (index z), `n × n` bins the
size of a voxel. A point x projects to the bin coordinates (x·t)/pixel + n/2 and z/pixel + n/2.

A patient given as a density is water of each voxel's density.

## What is simulated

- **Emission**: the photon lines of each source's members at their activities (DDEP data). Lines too low to reach
  any window are left out. With several sources, the photons simulated per view are shared among them in proportion
  to the photons they emit.
- **In the patient**: photoelectric absorption, Compton scattering with the incoherent scattering function, coherent
  scattering with form factors, pair production. Up to 10 scatters are followed.
- **Toward the camera**: at the emission point and at every scatter a detection photon is sent to the camera and
  attenuated exactly along its path. Its direction is drawn from where the camera actually detects photons of that
  energy, mixed with fixed cones so that every direction stays possible; the estimate is unbiased.
- **In the camera**, photon by photon (`spectrum`, `project(arf=False)`): the collimator's hexagonal lattice (septal
  penetration, scatter and K x-rays in the lead), the cover, the crystal and the material behind it, with the
  detector's energy and intrinsic resolution; or from the camera's ARF (`project`), a table made once per camera and
  window set by that same transport.

A window receives every photon that ends in it, whatever line it started as: the 113 keV window of Lu-177 holds
backscattered 208 keV photons, the windows of Ac-225 hold the down-scatter of Tl-209's 1567 keV photons.

## What is kept on disk

The cache folder is `~/.cache/spectmc`, or the environment variable `SPECTMC_CACHE`.

| What | Made when | Time (RTX 5090) | Size |
|---|---|---|---|
| Compiled kernels | first use on a machine | about 100 s | 24 MB |
| Camera table, Lu-177, medium energy collimator, 113 and 208 keV windows | first `Simulator` for that camera and those windows | about 3 minutes | 0.8 GB |
| Camera table, Ac-225, high energy collimator, 218 and 440 keV windows (lines up to 2.5 MeV) | the same | about 7 minutes | 1.5 GB |
| Back projector of one scan (96 to 128 views) | first `backprojector()` for that scan | 25 to 44 s per source | 25 to 34 MB per source and window |
| PSF kernels of one source | first call of a kernel function for those distances | seconds | 4 bytes per kernel bin |

A camera table serves any scan with that camera, whatever the camera was called: it is found by what the camera is
made of. A request for some of a cached table's windows uses that table, so ask for all the windows of a study at
once the first time.

## Speed

Measured on an RTX 5090, 128³ grid, all views:

| | Lu-177, one window | Lu-177, two windows | Ac-225, one window | Ac-225, two windows |
|---|---|---|---|---|
| Forward projection | 2.9 to 3.4 s | 4.1 to 4.5 s | 0.6 s | 0.8 s |
| Back projection | 0.9 to 1.2 s | 1.6 to 2.1 s | 1.0 s | 1.7 s |
| Building the back projector, once per scan | 25 to 27 s | 37 to 39 s | 29 s | 44 s |
| GPU memory: the camera table | 0.4 GB | 0.8 GB | 0.8 GB | 1.6 GB |

Lu-177: 96 to 128 views at 20 million photons per view. Ac-225: 96 views at 2 million photons per view. A forward
projection's time is proportional to the photons simulated; the back projection's does not depend on them.

Photon by photon and from the ARF, measured on the same GPU with a medium energy collimator, Lu-177 in the NEMA body
and six energy windows (13 December 2026, spectmc 0.3):

| | Time |
|---|---|
| Energy spectrum, 8 × 10⁷ photons (two windows, sphere in a cylinder) | 0.9 s |
| One view, 5 × 10⁸ photons, photon by photon | 6 s |
| One view, 5 × 10⁸ photons, from the ARF | 2.9 s |
| 120 views, 1.2 × 10¹⁰ photons, from the ARF | 68 s |
| Building the ARF, six windows | 5 minutes |
| Building the ARF, Tc-99m, low energy collimator, one window | 80 s |

## The back projector

For each source, the camera's complete response to a voxel is simulated at a lattice of grid points (every 8th
voxel), stored as 16 principal components per window for the unscattered and the scattered part, and interpolated
between grid points with each voxel's own attenuation. Nothing is fitted, and no analytic attenuation or point-spread
model is involved. Each source's part is built and cached on its own.

Against a direct Monte Carlo back projection of the same projections, voxel by voxel inside the phantom: the upper
photopeak window (208 keV for Lu-177, 440 keV for Ac-225) differs by 0.9 to 1.2 % rms, the lower one (113 and
218 keV) by 1.6 to 2.8 % rms, and the operator's total is 0.7 to 2 % low.

## Checks

`pytest` runs the fast tests in a few seconds (physics data, source names and chains, a point source in air,
attenuation by water); `pytest -m slow` (three minutes) builds a small camera table and back projector and checks that
the back projector is the transpose of the projector for two sources, that sources add, and that the PSF kernels are
centred, have the collimator's sensitivity and widen with distance. `examples/project_and_backproject.py` is a
complete script.

The PSF kernels agree with spectarf 0.1.0's, which come from its own angular response functions of the same camera
(one photon energy each, points in air at 20 to 300 mm, 4.8 mm bins): sensitivity within 0.1 to 0.9 %, FWHM within
0.2 mm, and the share of counts beyond 2 FWHM within 0.7 points (46 % at 440 keV on a high energy collimator), for
Lu-177's 113 and 208 keV on a medium energy collimator and Ac-225's 218 and 440 keV on a high energy one.

Against SIMIND 8.0 with the same camera, the window totals of Tc-99m and Lu-177 sources in water phantoms differ by
1 to 3 %.

## Limits of this version

- Parallel-hole collimators with hexagonal holes.
- A patient's grid is cubic and its voxels are the detector's bins. Tested at 64³ to 256³.
- Phantoms: ellipsoids, cylinders and boxes along the axes, and points; at most 32 shapes and 8 materials.
- The back projector is for a patient given as a density (water of each voxel's density).
- No Doppler broadening of Compton scattering; electrons are not transported.
- One GPU.

## Data

The interaction data and emission lines inside the package, and where they come from, are described in
[DATA.md](https://github.com/PyTomography/spectmc/blob/main/DATA.md).

## Licence

MIT, see [LICENSE](https://github.com/PyTomography/spectmc/blob/main/LICENSE).
