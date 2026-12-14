# spectmc

**A Monte Carlo SPECT simulator on the GPU.** Describe a gamma camera, an object and its radioactive sources, and
spectmc gives what the camera records: energy spectra, projections in every energy window, and what happened to
each photon on the way.

```python
import numpy as np, spectmc
from spectmc import phantoms

camera = spectmc.Camera(
    spectmc.Collimator(hole_diameter_mm=2.94, septal_thickness_mm=1.14, hole_length_mm=40.64),
    crystal_mm=9.525,
    energy_resolution=lambda E: 0.099 * 140.5 * np.sqrt(E / 140.5),      # FWHM in keV: any function
    intrinsic_fwhm_mm=3.8)
phantom = phantoms.nema_iq(sphere_activity=600, background_activity=60)  # kBq/mL

simulator = spectmc.Simulator(camera, sources=["Lu-177"], windows=[(187.6, 229.2)],
                              angles_deg=np.arange(0, 360, 3), radii_mm=np.full(120, 250.0),
                              phantom=phantom, pixel_mm=4.0, bins=128)

spectrum = simulator.spectrum(histories_per_view=1e7)         # counts per second per keV
rate = simulator.project(histories_per_view=1e8)              # counts per second, [window, view, r, z]
```

## The routines

Everything is a routine run on a simulator. If you know SIMIND, the right-hand column says what each stands in for.

```{list-table}
:header-rows: 1
:class: routines

* - Routine
  - Gives
  - Camera
  - In SIMIND
* - `simulator.spectrum(...)`
  - the energy spectrum the camera records, by how often photons scattered in the object
  - photon by photon
  - the energy spectrum of a run
* - `simulator.project(..., arf=False)`
  - counts in every window, view and bin
  - photon by photon
  - `scattwin` with the Monte Carlo collimator
* - `components=True` on either
  - the same as a matrix: scatter in the object × what the collimator did (geometric, penetration, scatter, x-rays) × backscatter behind the crystal
  - photon by photon
  - the `penetrate` routine
* - `simulator.build_arf()`
  - the camera's response to any photon, tabulated once
  - 
  - 
* - `simulator.project(...)`
  - the same counts, read from the ARF instead of following each photon through the camera
  - from the ARF
  - `scattwin`
* - `simulator.backprojector()`
  - the transpose of `project`, which reconstruction packages such as PyTomography call
  - from the ARF
  - 
* - `spectmc.psf_kernels(...)`
  - the response to a point at any distance
  - from the ARF
  - a point source in air
```

The object is one of three things: a **phantom** of shapes, simulated as shapes (`spectmc.phantoms`); a patient as
**water of each voxel's density** (`density=`); or a patient with a **tissue in every voxel**, read from a CT
(`spectmc.Patient.from_hu`).

## Tutorials

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} Your first simulation
:link: tutorials/01_first_simulation
:link-type: doc
A camera, a phantom, and the three routines: spectrum, projections photon by photon, projections from the ARF.
:::

:::{grid-item-card} Phantoms
:link: tutorials/02_phantoms
:link-type: doc
Spheres, the NEMA body, point sources and your own: build, look at, simulate as true shapes.
:::

:::{grid-item-card} Energy spectra
:link: tutorials/03_energy_spectra
:link-type: doc
Tc-99m, In-111, Lu-177, I-131 and Ac-225 in counts per second per MBq; the energy resolution as a function.
:::

:::{grid-item-card} Components
:link: tutorials/04_components
:link-type: doc
Spectra and projections as a matrix: scatter in the object × geometric, penetration, collimator scatter, x-rays × backscatter.
:::

:::{grid-item-card} The ARF and fast projections
:link: tutorials/05_arf
:link-type: doc
Build the camera's angular response, plot it, and use it: the same projections in a fraction of the time.
:::

:::{grid-item-card} Synthetic SPECT data
:link: tutorials/06_synthetic_data
:link-type: doc
A noisy six-window acquisition of the NEMA body, with its truth and its true scatter, saved for a reconstruction
package to work on.
:::

:::{grid-item-card} The physics data
:link: tutorials/07_physics_data
:link-type: doc
Every table the simulation draws from, plotted: decay data, cross sections, form factors, scattering functions.
Then your own in their place.
:::

:::{grid-item-card} A patient from a CT
:link: tutorials/08_patient_from_ct
:link-type: doc
From Hounsfield units to a tissue, a density and cross sections in every voxel, and what it changes.
:::

:::{grid-item-card} A realistic patient
:link: tutorials/09_realistic_patient
:link-type: doc
A CT and TotalSegmentator's organ masks as the input: one simulation per organ, combined into the scans of four
time points.
:::
::::

## Install

```
pip install torch --index-url https://download.pytorch.org/whl/cu128     # a CUDA build of PyTorch
pip install -e .                                                         # from a checkout of spectmc
```

spectmc needs an NVIDIA GPU. Its kernels are CUDA C++ compiled at first use with the compiler PyTorch ships, so
no CUDA toolkit has to be installed. It depends on NumPy, SciPy and PyTorch only; the tutorials also use
Matplotlib.

```{toctree}
:hidden:
:caption: Tutorials

tutorials/01_first_simulation
tutorials/02_phantoms
tutorials/03_energy_spectra
tutorials/04_components
tutorials/05_arf
tutorials/06_synthetic_data
tutorials/07_physics_data
tutorials/08_patient_from_ct
tutorials/09_realistic_patient
```

```{toctree}
:hidden:
:caption: Reference

reference/conventions
reference/data
reference/api
```
