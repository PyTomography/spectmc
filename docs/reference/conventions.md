# Geometry, units and what is simulated

## Units

Lengths are in mm, energies in keV, densities in g/cm³. Activities are in kBq/mL in a phantom's shapes and in MBq
for a point.

| What | Unit |
|---|---|
| `decays[source, x, y, z]` for a patient | decays of the source's first nuclide in each voxel during one view (activity × time per view) |
| `project(...)` | expected counts in each bin: `[window, view, r, z]` |
| `spectrum(...)` | counts per keV over the whole detector in one view |
| either, for a phantom | per second (a phantom carries its activity) |

Decays that add up to 10⁶ are 1 MBq for one second, so the results are then in counts per second per MBq. For a
phantom, divide by `phantom.activity_MBq`.

## Geometry

The object is centred on the camera's axis of rotation, the z axis. A view at angle b has its detector at distance
R from the axis (to the collimator's face), facing it. The detector's normal is n = (sin b, cos b, 0); its bins run
along t = (−cos b, sin b, 0) (index r) and along z (index z). A point x projects to the bin coordinates
(x·t)/pixel + n/2 and z/pixel + n/2.

A patient is a cubic grid `[n, n, n]` and the detector has `n × n` bins of the voxel's size. A phantom of shapes
has no grid; the detector is given as `pixel_mm` and `bins`.

## What is simulated

- **Emission.** Every photon line of each source's members at their activities (DDEP data), isotropic. With several
  sources, the photons simulated are shared among them in proportion to the photons they emit.
- **In the object.** Photoelectric absorption, Compton scattering with the incoherent scattering function,
  coherent scattering with form factors, pair production. Up to 10 scatters are followed. In a phantom of shapes,
  photons are born uniformly inside the shapes and attenuated along the exact lengths of their paths through them.
- **Toward the camera.** At the emission point and at every scatter a detection photon is sent to the camera and
  attenuated exactly along its path. Its direction is drawn from where the camera detects photons of that energy,
  mixed with fixed cones so that every direction stays possible; the estimate is unbiased.
- **In the camera, photon by photon** (`spectrum`, `project(arf=False)`). A hexagonal lattice of holes in lead:
  the photon passes a hole, crosses septa, scatters in the lead or makes a K x-ray there. Then the cover, the
  crystal and the material behind it (where photons scatter back into the crystal), with every interaction followed
  and the energy left in the crystal blurred by the detector's energy and intrinsic resolution. With
  `components=True` each counted photon is filed by three independent facts: how often it scattered in the object,
  what the collimator did to it (geometric, penetration, scatter, x-rays), and whether any of its energy was left
  after a scatter behind the crystal (backscatter).
- **In the camera, from the ARF** (`project`). The same, read from a table made once by that transport.

A window receives every photon that ends in it, whatever line it started as.

## Limits

- Parallel-hole collimators with hexagonal holes.
- A patient's grid is cubic and its voxels are the detector's bins. Tested at 64³ to 256³.
- Phantoms: ellipsoids, cylinders and boxes along the axes, and points; at most 32 shapes and 8 materials.
- The back projector is for a patient given as a density.
- No Doppler broadening of Compton scattering; electrons are not transported (their energy is left where they
  are freed).
- One GPU.

## What is kept on disk

The cache folder is `~/.cache/spectmc`, or the environment variable `SPECTMC_CACHE` (`spectmc.cache_dir()`).

| What | Made when |
|---|---|
| Compiled kernels | first use on a machine (about two minutes) |
| A camera's ARF | first `build_arf()` for that camera and set of windows (minutes) |
| A scan's back projector | first `backprojector()` for that scan (under a minute per source) |
| PSF kernels | first call for those distances (seconds) |

An ARF is found by what the camera is made of and by the physics data it was built from, so changing either
builds a new one.
