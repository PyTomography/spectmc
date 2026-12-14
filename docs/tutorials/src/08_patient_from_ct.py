# %% [markdown]
# # A patient from a CT: from Hounsfield units to cross sections
#
# A phantom is made of shapes; a patient is a grid of voxels from a CT. What the simulation needs in every voxel is
# a **density** and a **material**, because a photon's chance of interacting along a step is
#
# $$\mu = \rho \times \left(\tfrac{\mu}{\rho}\right)_\text{material}(E)$$
#
# with the material's mass attenuation coefficients of the four processes (photoelectric absorption, Compton and
# coherent scattering, pair production) and its angular distributions. There are two ways to give them:
#
# - `density=`: every voxel is **water** of the voxel's density. This is what an attenuation map gives, and what
#   PyTomography's Monte Carlo reconstructions use.
# - `patient=spectmc.Patient.from_hu(hu)`: every voxel gets a **tissue** (air, lung, adipose, soft tissue or bone)
#   and a density from its Hounsfield unit, and is simulated with that tissue's own cross sections.
#
# This tutorial goes through the second, step by step, and shows what difference it makes.

# %% tags=["hide-input"]
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
import spectmc
from spectmc import phantoms, physics

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                     "axes.titlesize": 10.5, "legend.frameon": False})
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"

# %% [markdown]
# ## A CT
#
# Any CT in Hounsfield units on a cubic grid centred on the camera's axis will do (resample yours to the SPECT
# grid first, for example with `scipy.ndimage.zoom` or PyTomography's readers). So that this tutorial needs no
# data, the CT here is made from a phantom of shapes: a body with two lungs, a spine and a rib cage of bone, a layer
# of fat, and two lesions.

# %%
ribs = [phantoms.Ellipsoid(semi_axes_mm=(150, 100, 7), center_mm=(0, 0, z), density=1.35, material="bone", name="rib")
        for z in (-60, -20, 20, 60, 100)]
inside_ribs = [phantoms.Ellipsoid(semi_axes_mm=(138, 88, 9), center_mm=(0, 0, z), density=1.04, name="inside a rib")
               for z in (-60, -20, 20, 60, 100)]
torso = phantoms.Phantom([
    phantoms.Ellipsoid(semi_axes_mm=(170, 120, 160), density=0.93, material="adipose", name="fat"),
    phantoms.Ellipsoid(semi_axes_mm=(155, 105, 150), density=1.04, activity=20, name="body"),
    *ribs, *inside_ribs,
    phantoms.Ellipsoid(semi_axes_mm=(55, 62, 90), center_mm=(-72, 8, 20), density=0.26, material="lung", activity=5, name="left lung"),
    phantoms.Ellipsoid(semi_axes_mm=(55, 62, 90), center_mm=(72, 8, 20), density=0.26, material="lung", activity=5, name="right lung"),
    phantoms.Cylinder(radius_mm=20, length_mm=280, center_mm=(0, -68, 0), density=1.45, material="bone", name="spine"),
    phantoms.Sphere(radius_mm=14, center_mm=(-70, 15, 30), activity=600, name="lesion in the lung"),
    phantoms.Sphere(radius_mm=12, center_mm=(25, -30, -50), activity=600, name="lesion behind the spine"),
], name="torso")
n, voxel_mm = 128, 4.0
grid = torso.voxelize(n, voxel_mm)

# a CT of it: the scanner's own calibration turned around (-1000 HU for air, 0 for water, bone on a second slope)
hu = np.where(grid.density <= 1.0, 1000.0 * (grid.density - 1.0), (grid.density - 1.0) / 0.92 * 1500.0)
hu = hu + np.random.default_rng(0).normal(0.0, 8.0, hu.shape)     # a little noise, as a CT has
hu = hu.astype(np.float32)

# %% [markdown]
# ## From HU to a tissue and a density
#
# Two short tables do it. `HU_TISSUES` gives the tissue by ranges of HU; `HU_DENSITY` gives the density by straight
# lines between a few points, which with the default table is
#
# $$\rho(\mathrm{HU}) = \begin{cases} 1 + \dfrac{\mathrm{HU}}{1000}\,(1 - 0.0012) & \mathrm{HU} \le 0 \\[2ex] 1 + \dfrac{\mathrm{HU}}{1500}\,(1.92 - 1) & \mathrm{HU} > 0 \end{cases} \qquad \text{g/cm}^3$$

# %%
print("tissue:  ", ", ".join(f"from {lo:g} HU {name}" if np.isfinite(lo) else name for lo, name in spectmc.patient.HU_TISSUES))
print("density: ", ", ".join(f"{h:g} HU = {rho:g} g/cm3" for h, rho in spectmc.patient.HU_DENSITY))

patient = spectmc.Patient.from_hu(hu)
print({name: f"{share:.1%}" for name, share in patient.shares().items()}, "of the voxels")

# %%
z = n // 2 + 5
colours = ListedColormap(["#ffffff", "#9ecbf5", "#f6d77a", "#d98d8d", "#3b3b3b"])
fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), constrained_layout=True)
crop = (slice(18, 110), slice(28, 100))
im = axes[0].imshow(hu[crop + (z,)].T, cmap="Greys_r", origin="lower", vmin=-1000, vmax=800)
fig.colorbar(im, ax=axes[0], fraction=0.046, label="HU")
im = axes[1].imshow(patient.material[crop + (z,)].T, cmap=colours, origin="lower", vmin=-0.5, vmax=4.5, interpolation="nearest")
bar = fig.colorbar(im, ax=axes[1], fraction=0.046, ticks=range(5))
bar.ax.set_yticklabels(patient.materials, fontsize=8)
im = axes[2].imshow(patient.density[crop + (z,)].T, cmap="gray", origin="lower", vmin=0)       # as a CT: denser is brighter
fig.colorbar(im, ax=axes[2], fraction=0.046, label="g/cm³")
im = axes[3].imshow(patient.mu(208.4)[crop + (z,)].T, cmap="gray", origin="lower", vmin=0)
fig.colorbar(im, ax=axes[3], fraction=0.046, label="1/cm")
for ax, title in zip(axes, ["the CT", "tissue", "density", "attenuation at 208 keV"]):
    ax.set_title(title)
    ax.axis("off")

# %% [markdown]
# ## What the tissue changes
#
# A voxel's attenuation coefficient is its density times its tissue's mass attenuation coefficient. Per gram, the
# tissues differ from water in two ways: bone has calcium and phosphorus, whose photoelectric absorption is strong at
# low energy; and water has more hydrogen, so more electrons per gram, than fat or bone, which matters at every
# energy.

# %%
energies = np.geomspace(30, 1000, 300)
water = physics.material("water")
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"wspace": 0.27})
for name, colour in zip(["lung", "adipose", "soft tissue", "bone"], [BLUE, "#c99a00", "#d95f5f", "0.15"]):
    axes[0].semilogx(energies, physics.material(name).mu_mass(energies) / water.mu_mass(energies), color=colour, lw=1.6, label=name)
for e in (113, 208, 440):
    axes[0].axvline(e, color="0.8", lw=0.8, zorder=0)
axes[0].axhline(1, color="0.5", lw=0.8)
axes[0].set(ylim=(0.85, 1.6), xlabel="energy (keV)", ylabel="μ/ρ of the tissue ÷ μ/ρ of water",
            title="per gram, against water")
axes[0].legend(fontsize=8.5)

h = np.linspace(-1000, 1600, 400, dtype=np.float32).reshape(-1, 1, 1)
line = spectmc.Patient.from_hu(h)
for e, colour in zip([113.0, 208.4], [GREEN, BLUE]):
    axes[1].plot(h.ravel(), line.mu(e).ravel(), color=colour, lw=1.6, label=f"tissues, {e:.0f} keV")
    axes[1].plot(h.ravel(), line.density.ravel() * float(water.mu_mass(e)), color=colour, lw=1.1, ls="--",
                 label=f"water of the same density, {e:.0f} keV")
axes[1].set(xlabel="HU", ylabel="μ (1/cm)", title="a voxel's attenuation by its HU")
axes[1].legend(fontsize=8.5);

# %% [markdown]
# At Lu-177's energies the tissues are within a few per cent of water of the same density; bone is the one that
# moves, upward at low energy. That is why "water of each voxel's density" is a good patient for most SPECT, and where
# to look when it is not: low energies and a lot of bone.
#
# ## Your own tables
#
# Both tables are arguments. A scanner's own calibration points, another set of tissues, or materials of your own
# ([the physics data tutorial](07_physics_data.ipynb) makes them) go in as lists:

# %%
mine = spectmc.Patient.from_hu(
    hu,
    tissues=[(-np.inf, "air"), (-900, "lung"), (-150, "adipose"), (-30, "muscle"), (150, "bone")],
    density=[(-1000, 0.0012), (-100, 0.93), (0, 1.0), (60, 1.06), (1500, 1.92)])
print({name: f"{share:.1%}" for name, share in mine.shares().items()})

# %% [markdown]
# ## Simulate it, three ways
#
# Lu-177 in the torso: the true shapes with their own materials; the CT read into tissues; and the CT read as water
# of each voxel's density. One view from the back, where the spine and the ribs are in the way, in both photopeak
# windows, a thousand million photons each.
#
# The detector's energy resolution is $\mathrm{FWHM}(E) = 0.099 \times 140.5 \sqrt{E / 140.5}$ keV (9.9 % at 140.5 keV), as in the
# other tutorials.

# %%
camera = spectmc.Camera(
    spectmc.Collimator(hole_diameter_mm=2.94, septal_thickness_mm=1.14, hole_length_mm=40.64),
    crystal_mm=9.525, energy_resolution=lambda E: 0.099 * 140.5 * np.sqrt(E / 140.5), intrinsic_fwhm_mm=3.8)
windows = [(101.7, 124.3), (187.6, 229.2)]
scan = dict(angles_deg=[180.0], radii_mm=[250.0])
decays = grid.activity * 1000 * (voxel_mm / 10) ** 3             # per second, in each voxel
MBq = torso.activity_MBq[0]

shapes = spectmc.Simulator(camera, ["Lu-177"], windows, **scan, phantom=torso, pixel_mm=voxel_mm, bins=n)
images = {"the true shapes": shapes.project(histories_per_view=1e9)}
shapes.close()
for label, object_ in (("CT as tissues", dict(patient=patient)), ("CT as water", dict(density=patient.density))):
    simulator = spectmc.Simulator(camera, ["Lu-177"], windows, **scan, **object_, voxel_mm=voxel_mm)
    images[label] = simulator.project(decays, histories_per_view=1e9)
    simulator.close()

for w, name in enumerate(["113 keV", "208 keV"]):
    reference = images["the true shapes"][w].sum()
    print(f"{name} window: " + ", ".join(f"{label} {image[w].sum() / MBq:.3f} cps/MBq ({image[w].sum() / reference - 1:+.1%})"
                                         for label, image in images.items()))

# %%
fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.6), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1, 1, 1.5]})
vmax = float(images["the true shapes"][0].max()) / MBq
for ax, (label, image) in zip(axes, images.items()):
    ax.imshow(image[0, 0, 16:112, 24:104].T / MBq, cmap="Greys", origin="lower", vmin=0, vmax=vmax)
    ax.set_title(f"113 keV window\n{label}", fontsize=9.5)
    ax.axis("off")
rows = slice(49, 55)                                             # through the lesion near the spine
for (label, image), colour, style in zip(images.items(), ["0.1", BLUE, ORANGE], ["-", "--", "--"]):
    axes[3].plot(image[0, 0, :, rows].sum(axis=1) / MBq, color=colour, ls=style, lw=1.4, label=label)
axes[3].set(xlim=(20, 108), xlabel="detector bin", ylabel="counts per second per MBq", title="a profile through the lower lesion")
axes[3].legend(fontsize=8.5);

# %% [markdown]
# The three agree to about one per cent, in total and along the profile. Read as tissues, the CT is within half a
# per cent of the true shapes; what remains is the grid's, whose 4 mm voxels blur thin ribs and the edges of the
# lungs. Read as water, the 208 keV window comes out about one per cent low: water has more electrons per gram than
# fat, soft tissue or bone, so it attenuates slightly more. At 113 keV bone's extra photoelectric absorption works
# the other way, and in this object the two cancel.
#
# Reconstruction is PyTomography's part: its Monte Carlo system matrices call this simulator with the patient given
# as a density, made from the attenuation map.
