# %% [markdown]
# # Your first simulation
#
# A gamma camera, a phantom and a source, and three routines run on them: the **energy spectrum** the camera
# records, its **projections** with every photon followed through the camera, and the same projections from the
# camera's **ARF**, the camera's response tabulated once.
#
# Everything here takes about a minute on one NVIDIA GPU. The first run on a computer also compiles spectmc's
# kernels (about two minutes, once).

# %% tags=["hide-input"]
import time
import matplotlib.pyplot as plt
import numpy as np
import spectmc
from spectmc import phantoms

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                     "axes.titlesize": 10.5, "legend.frameon": False})
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"

# %% [markdown]
# ## The camera
#
# A camera is described by what it is made of: a lead collimator with hexagonal holes, a cover, a scintillation
# crystal and the glass behind it, and the detector's energy and intrinsic resolution. Lengths are in mm and energies
# in keV. This is a low energy high resolution collimator on a 3/8 inch NaI(Tl) crystal.
#
# The energy resolution is any function that gives the FWHM in keV at an energy in keV: here 9.9 % at 140.5 keV,
# growing as the square root of the energy,
#
# $$\mathrm{FWHM}(E) = 0.099 \times 140.5\ \mathrm{keV} \times \sqrt{\frac{E}{140.5\ \mathrm{keV}}}$$

# %%
camera = spectmc.Camera(
    spectmc.Collimator(hole_diameter_mm=1.11, septal_thickness_mm=0.16, hole_length_mm=24.05),
    crystal_mm=9.525,
    energy_resolution=lambda E: 0.099 * 140.5 * np.sqrt(E / 140.5),
    intrinsic_fwhm_mm=3.8,
)

# %% [markdown]
# ## The phantom
#
# A hot sphere in a cylinder of water, ten to one. A phantom is a list of shapes, and `show` draws three planes
# through it. The [phantoms tutorial](02_phantoms.ipynb) builds others.

# %%
phantom = phantoms.sphere_in_cylinder(sphere_radius_mm=20, sphere_activity=500, sphere_center_mm=(40, 0, 0),
                                      cylinder_radius_mm=100, cylinder_length_mm=200, background_activity=50)  # kBq/mL
print(phantom.describe())
phantom.show();

# %% [markdown]
# ## The simulator
#
# A simulator joins the camera to **sources** (here one, Tc-99m), **energy windows** (one, 15 % wide around
# 140.5 keV), an orbit (60 views, the collimator's face 150 mm from the axis) and the object. With a phantom of
# shapes it also needs the detector's bins. Making it builds nothing.

# %%
windows = [(129.96, 151.04)]                                     # keV
angles_deg = np.arange(0.0, 360.0, 6.0)
simulator = spectmc.Simulator(camera, sources=["Tc-99m"], windows=windows, angles_deg=angles_deg,
                              radii_mm=np.full(angles_deg.size, 150.0), phantom=phantom, pixel_mm=4.0, bins=128)
print(simulator)
MBq = phantom.activity_MBq[0]

# %% [markdown]
# ## Routine 1: the energy spectrum
#
# `spectrum` follows every photon through the patient, the collimator and the crystal, one by one, and records the
# energy each leaves in the crystal. A phantom carries its own activity, so the result is in counts per second; divided
# by the activity it is in counts per second per MBq, per keV. It comes split by what happened in the phantom.

# %%
start = time.perf_counter()
spectrum = simulator.spectrum(histories_per_view=5e6, views=[0, 15, 30, 45])
print(f"{4 * 5e6:.0e} photons in {time.perf_counter() - start:.1f} s")

fig, ax = plt.subplots(figsize=(8.5, 3.6))
ax.axvspan(*windows[0], color="0.92", zorder=0)
ax.semilogy(spectrum.energy_keV, spectrum["total"] / MBq, color="0.1", lw=1.6, label="every photon")
ax.semilogy(spectrum.energy_keV, spectrum["unscattered"] / MBq, color=BLUE, lw=1.3, label="not scattered in the phantom")
ax.semilogy(spectrum.energy_keV, spectrum["scattered"] / MBq, color=ORANGE, lw=1.3, label="scattered in the phantom")
ax.set(xlim=(20, 170), ylim=(1e-3, 20), xlabel="energy (keV)", ylabel="counts per second per MBq per keV",
       title="Tc-99m in the phantom (grey: the energy window)")
ax.legend();

# %% [markdown]
# The 140.5 keV photopeak, the photons that scattered in the water below it, and around 75 keV the K x-rays of the
# collimator's lead. Photons that never scattered in the phantom still give counts below the photopeak: they scattered
# in the camera, or left part of their energy in it. The [components tutorial](04_components.ipynb) takes that apart.

# %% [markdown]
# ## Routine 2: projections, photon by photon
#
# `project(arf=False)` follows photons in the same way and counts those that end in each window, in every view and
# detector bin. Projections need many more photons than a spectrum to be smooth, because they are spread over
# thousands of bins.

# %%
start = time.perf_counter()
rate, scattered = simulator.project(histories_per_view=2e8, arf=False, return_scatter=True)     # counts per second
seconds_transport = time.perf_counter() - start
print(f"{2e8 * angles_deg.size:.1e} photons in {seconds_transport:.0f} s")
print(f"{rate.sum() / angles_deg.size / MBq:.1f} counts per second per MBq in a view, "
      f"{scattered.sum() / rate.sum():.1%} of them scattered in the phantom")

# %% [markdown]
# Four of the sixty views: all the counts above, and below them the part that scattered in the phantom, which no
# measurement can separate.

# %%
crop = slice(32, 96)
fig, axes = plt.subplots(2, 4, figsize=(10.5, 5.4), constrained_layout=True)
for row, (images, label) in enumerate([(rate, "all counts"), (scattered, "scattered in the phantom")]):
    vmax = float(images.max()) / MBq
    for ax, v in zip(axes[row], [0, 15, 30, 45]):
        im = ax.imshow(images[0, v, crop, crop].T / MBq, cmap="Greys", origin="lower", vmin=0, vmax=vmax)
        ax.set_title(f"{label}, {angles_deg[v]:.0f}°", fontsize=9.5)
        ax.axis("off")
    fig.colorbar(im, ax=axes[row], shrink=0.85, label="counts per second\nper MBq per bin")

# %% [markdown]
# ## Routine 3: projections from the camera's ARF
#
# The ARF (angular response function) is the camera's response to a photon of any energy from any direction,
# tabulated once by that same photon by photon transport; a simulation then reads each photon's counts from the
# table instead of following it through the holes. `build_arf` makes it (a minute or two for this camera and
# window) and keeps it on disk, so only the first run waits.

# %%
arf = simulator.build_arf()
print("built in %.0f s" % arf["seconds"] if arf["seconds"] else "read from the cache", f"({arf['bytes'] / 1e6:.0f} MB)")

start = time.perf_counter()
rate_arf = simulator.project(histories_per_view=2e8)
seconds_arf = time.perf_counter() - start
print(f"{2e8 * angles_deg.size:.1e} photons in {seconds_arf:.0f} s; "
      f"{rate_arf.sum() / rate.sum() - 1:+.2%} in total counts against photon by photon")

# %%
view = 0
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1, 1.5]})
vmax = float(rate[0, view].max()) / MBq
for ax, image, title in zip(axes, [rate, rate_arf], ["photon by photon", "from the ARF"]):
    im = ax.imshow(image[0, view, crop, crop].T / MBq, cmap="Greys", origin="lower", vmin=0, vmax=vmax)
    ax.set_title(title)
    ax.axis("off")
fig.colorbar(im, ax=axes[:2], location="bottom", shrink=0.6, label="counts per second per MBq per bin")
rows = slice(60, 68)
axes[2].plot(rate[0, view, :, rows].sum(axis=1) / MBq, color="0.1", lw=1.4, label="photon by photon")
axes[2].plot(rate_arf[0, view, :, rows].sum(axis=1) / MBq, color=BLUE, lw=1.4, ls="--", label="from the ARF")
axes[2].set(xlim=(32, 96), xlabel="detector bin", ylabel="counts per second per MBq", title="a profile through the sphere")
axes[2].legend();

# %% [markdown]
# The two agree: the ARF holds what the photon by photon transport does. The cells above print how long each took
# on this run; [the ARF tutorial](05_arf.ipynb) looks at when each is the right tool.
#
# ## A noisy acquisition
#
# The projections are expected counts per second. An acquisition of 20 s per view is a Poisson sample of them.

# %%
counts = np.random.default_rng(0).poisson(rate_arf * 20.0)
fig, axes = plt.subplots(1, 4, figsize=(10.5, 2.9), gridspec_kw={"wspace": 0.04})
for ax, v in zip(axes, [0, 15, 30, 45]):
    ax.imshow(counts[0, v].T, cmap="Greys", origin="lower")
    ax.set_title(f"view at {angles_deg[v]:.0f}°")
    ax.axis("off")
simulator.close()

# %% [markdown]
# ## Where next
#
# - [Phantoms](02_phantoms.ipynb): build, look at and simulate your own.
# - [Energy spectra](03_energy_spectra.ipynb) of other isotopes.
# - [Components](04_components.ipynb): what the collimator and the crystal did to each photon.
# - [The ARF](05_arf.ipynb): what it holds and how it is used.
