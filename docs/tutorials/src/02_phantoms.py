# %% [markdown]
# # Phantoms: build, look, simulate
#
# A phantom is a list of **shapes**: spheres, ellipsoids, cylinders, boxes and points, each with a density, a
# material and an activity. spectmc simulates the shapes themselves. Photons are born uniformly inside a true sphere
# and attenuated along the exact length of their path through each shape; nothing is put on a grid. A grid is only
# for looking at a phantom, and for handing the same object to a reconstruction.
#
# A patient is different: it comes from a CT, so it is a grid of voxels
# ([a patient from a CT](08_patient_from_ct.ipynb)).

# %% tags=["hide-input"]
import matplotlib.pyplot as plt
import numpy as np
import spectmc
from spectmc import phantoms

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                     "axes.titlesize": 10.5, "legend.frameon": False})
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"

# %% [markdown]
# ## The built-in phantoms
#
# | Function | What it is |
# |---|---|
# | `phantoms.uniform_cylinder` | a cylinder of water with a uniform activity |
# | `phantoms.sphere_in_cylinder` | a hot sphere in a cylinder of water |
# | `phantoms.nema_iq` | the NEMA NU 2 image quality body: six spheres around a lung insert |
# | `phantoms.point_sources` | points, in air or inside a medium |
#
# Activities are in kBq/mL (a point's in MBq), lengths in mm from the centre of the camera's field of view, with z
# along the axis of rotation. `describe` lists a phantom's shapes and `show` draws three planes through it.

# %%
nema = phantoms.nema_iq(sphere_activity=600, background_activity=60)
print(nema.describe())
nema.show(voxel_mm=1.5);

# %% [markdown]
# Where shapes overlap, **the later one replaces the earlier one**. The NEMA body is a cylinder with its lower half
# cut away by a box of air, a smaller box and two corner cylinders below, then the lung insert, then the spheres.
# "Of its own" in the list is the volume a shape keeps after later shapes took their part: the body's pieces add up
# to the 9.7 litres a NEMA body holds, and a sphere that nothing replaces has exactly its own volume.

# %% [markdown]
# ## Your own
#
# Any list of shapes is a phantom. An elliptical body with two lungs, a spine of bone and two hot lesions, one of
# them in a lung:

# %%
torso = phantoms.Phantom([
    phantoms.Ellipsoid(semi_axes_mm=(160, 110, 150), density=1.0, activity=20, name="body"),
    phantoms.Ellipsoid(semi_axes_mm=(55, 65, 90), center_mm=(-75, 10, 20), density=0.26, material="lung", name="left lung"),
    phantoms.Ellipsoid(semi_axes_mm=(55, 65, 90), center_mm=(75, 10, 20), density=0.26, material="lung", name="right lung"),
    phantoms.Cylinder(radius_mm=18, length_mm=260, center_mm=(0, -75, 0), density=1.5, material="bone", name="spine"),
    phantoms.Sphere(radius_mm=15, center_mm=(-70, 20, 30), activity=400, name="lesion in the lung"),
    phantoms.Sphere(radius_mm=10, center_mm=(40, -40, -60), activity=400, name="lesion in the body"),
], name="torso")
print(torso.describe())
torso.show(voxel_mm=2.0);

# %% [markdown]
# A shape's `material` is any of `spectmc.materials()`; its density is its own. Points have no size: they emit from
# where they are and attenuate nothing.

# %%
points = phantoms.point_sources([(-60, 0, 0), (0, 0, 0), (60, 0, 40)], activity_MBq=[1, 2, 4],
                                medium=[phantoms.Cylinder(radius_mm=100, length_mm=200)])       # in water, no activity
print(points.describe())

# %% [markdown]
# ## On a grid, to look at
#
# `voxelize` gives the density (g/cm³) and the activity (kBq/mL) on any grid. A voxel that a surface crosses gets
# the mean over a few points inside it, so edges are partial values, as a scanner's image would have them.

# %%
coarse, fine = nema.voxelize(shape=64, voxel_mm=6.0), nema.voxelize(shape=256, voxel_mm=1.5)
fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), gridspec_kw={"wspace": 0.05})
for ax, grid in zip(axes, [coarse, fine]):
    k = int(round(22 / grid.voxel_mm + grid.activity.shape[-1] / 2))            # the spheres' plane, z = 22 mm
    ax.imshow(grid.activity[0, :, :, k].T, cmap="Greys", origin="lower")
    ax.set_title(f"{grid.voxel_mm:g} mm voxels: {grid.activity_MBq[0]:.1f} MBq on the grid")
    ax.axis("off")
print(f"the shapes hold {nema.activity_MBq[0]:.1f} MBq")

# %% [markdown]
# ## Simulate the shapes
#
# Give the phantom to a simulator with the detector's bins. A phantom carries its activity, so the routines need no
# `decays` and give counts per second. Lu-177 on a medium energy collimator, 208 keV window, four views of the NEMA
# body, every photon followed through the camera (`arf=False`; [the ARF tutorial](05_arf.ipynb) does it faster).
#
# The detector's energy resolution is $\mathrm{FWHM}(E) = 0.099 \times 140.5 \sqrt{E / 140.5}$ keV (9.9 % at 140.5 keV), as in the
# other tutorials.

# %%
camera = spectmc.Camera(
    spectmc.Collimator(hole_diameter_mm=2.94, septal_thickness_mm=1.14, hole_length_mm=40.64),    # medium energy
    crystal_mm=9.525, energy_resolution=lambda E: 0.099 * 140.5 * np.sqrt(E / 140.5), intrinsic_fwhm_mm=3.8)
windows = [(187.6, 229.2)]                                       # 20 % around 208.4 keV
angles_deg, radii_mm = np.array([0.0, 90.0, 180.0, 270.0]), np.full(4, 250.0)
simulator = spectmc.Simulator(camera, ["Lu-177"], windows, angles_deg, radii_mm, phantom=nema, pixel_mm=4.0, bins=128)
rate = simulator.project(histories_per_view=3e8, arf=False)      # counts per second, [window, view, r, z]
simulator.close()

fig, axes = plt.subplots(1, 4, figsize=(10.5, 2.9), gridspec_kw={"wspace": 0.04})
for ax, v in zip(axes, range(4)):
    ax.imshow(rate[0, v, 16:112, 32:96].T / nema.activity_MBq[0], cmap="Greys", origin="lower")
    ax.set_title(f"view at {angles_deg[v]:.0f}°")
    ax.axis("off")
print((rate.sum(axis=(0, 2, 3)) / nema.activity_MBq[0]).round(2), "counts per second per MBq in each view")

# %% [markdown]
# ## Shapes against their voxels
#
# The same simulation on the voxelized phantom, which is what a simulation on a grid does: a sphere that a voxel
# only partly holds is spread over the whole voxel before a photon is ever emitted. The shapes have no grid to choose.

# %%
profiles = {}
for label, grid in (("6 mm voxels", coarse), ("1.5 mm voxels", fine)):
    n, v = grid.density.shape[0], grid.voxel_mm
    decays = grid.activity * 1000 * (v / 10) ** 3                                    # per second, in each voxel
    on_grid = spectmc.Simulator(camera, ["Lu-177"], windows, angles_deg[:1], radii_mm[:1], density=grid.density,
                                voxel_mm=v)
    image = on_grid.project(decays, histories_per_view=3e8, arf=False)[0, 0]         # the detector's bins are the voxels
    on_grid.close()
    z, rows = int(round(22 / v + n / 2)), max(1, int(round(4.0 / v)))
    profiles[label] = ((np.arange(n) - n / 2 + 0.5) * v, image[:, z:z + rows].sum(axis=1) / (v * rows * v))

fig, ax = plt.subplots(figsize=(8.5, 3.4))
z = int(round(22 / 4.0 + 64))
ax.plot((np.arange(128) - 63.5) * 4.0, rate[0, 0, :, z] / 16.0 / nema.activity_MBq[0], color="0.1", lw=1.6, label="shapes")
for (label, (x, y)), colour in zip(profiles.items(), [ORANGE, BLUE]):
    ax.plot(x, y / nema.activity_MBq[0], color=colour, lw=1.2, ls="--", label=label)
ax.set(xlim=(-170, 170), xlabel="position on the detector (mm)", ylabel="counts per second per MBq per mm²",
       title="a profile through the spheres' plane, view at 0°")
ax.legend()
peak = float(rate[0, 0, :, z].max()) / 16.0
for label, (x, y) in profiles.items():
    print(f"{label}: the peak is {float(y.max()) / peak - 1:+.1%} against the shapes")

# %% [markdown]
# The peak is where the 37 and 28 mm spheres lie behind one another. The differences are small here because the
# collimator's blur at this distance, about 20 mm, is far wider than either voxel; they grow with finer collimators
# and smaller objects.
#
# ## Where next
#
# - [Energy spectra](03_energy_spectra.ipynb) and [components](04_components.ipynb) of a phantom's photons.
# - [Synthetic SPECT data](06_synthetic_data.ipynb): a whole acquisition of the NEMA body, with noise and its truth.
