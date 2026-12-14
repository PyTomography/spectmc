# %% [markdown]
# # The camera's ARF, and fast projections
#
# Following a photon through the collimator's holes, the lead, the crystal and the glass is exact, and it is work
# done again for every photon. The **ARF** (angular response function) does that work once. It is a table of the camera's response to a photon of any energy arriving from any direction: how many
# counts it gives in each energy window, and where on the detector, relative to the point where it met the
# collimator. It is built by the same photon by photon transport, so it holds everything the
# [components](04_components.ipynb) showed: geometric response, septal penetration, scatter and x-rays in the lead,
# the crystal, backscatter, energy and intrinsic resolution.
#
# With it, a simulation follows photons through the object only, and reads each one's counts from the table.

# %% tags=["hide-input"]
import time
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
import spectmc
from spectmc import phantoms

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                     "axes.titlesize": 10.5, "legend.frameon": False})
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"

# %% [markdown]
# ## Before the ARF: photon by photon
#
# Lu-177 in the NEMA body on a medium energy collimator, with the six energy windows of a clinical protocol: the
# 113 and 208 keV photopeaks, each with a narrow window on either side for a scatter estimate. One view, every photon
# followed through the camera.
#
# The detector's energy resolution is $\mathrm{FWHM}(E) = 0.099 \times 140.5 \sqrt{E / 140.5}$ keV (9.9 % at 140.5 keV), as in the
# other tutorials.

# %%
camera = spectmc.Camera(
    spectmc.Collimator(hole_diameter_mm=2.94, septal_thickness_mm=1.14, hole_length_mm=40.64),
    crystal_mm=9.525, energy_resolution=lambda E: 0.099 * 140.5 * np.sqrt(E / 140.5), intrinsic_fwhm_mm=3.8)
windows = {"113 keV lower": (90.4, 101.7), "113 keV": (101.7, 124.3), "113 keV upper": (124.3, 135.6),
           "208 keV lower": (166.7, 187.6), "208 keV": (187.6, 229.2), "208 keV upper": (229.2, 250.1)}
phantom = phantoms.nema_iq(sphere_activity=600, background_activity=60)
MBq = phantom.activity_MBq[0]
angles_deg = np.arange(0.0, 360.0, 3.0)                          # 120 views
simulator = spectmc.Simulator(camera, ["Lu-177"], list(windows.values()), angles_deg=angles_deg,
                              radii_mm=np.full(angles_deg.size, 250.0), phantom=phantom, pixel_mm=4.0, bins=128)

histories = 5e8
start = time.perf_counter()
slow = simulator.project(histories_per_view=histories, views=[0], arf=False)
seconds_slow = time.perf_counter() - start
print(f"photon by photon: {histories:.0e} photons in one view, {seconds_slow:.0f} s")

# %% [markdown]
# ## Building the ARF
#
# `build_arf` sends pencil beams of photons into the camera, at every energy the source's photons can have on
# arrival (Lu-177's lines and everything they scatter down to) and at every angle, and tallies where their counts
# land in each window. It is built once per camera and set of windows and kept in spectmc's cache folder
# (`spectmc.cache_dir()`); every later simulator with that camera and those windows reads it in a second.

# %%
arf = simulator.build_arf()
print("built in %.0f s" % arf["seconds"] if arf["seconds"] else "read from the cache", f"· {arf['bytes'] / 1e9:.2f} GB on the GPU")

# %% [markdown]
# ## What it holds
#
# `simulator.response` reads the table: the counts in each window per photon of a given energy reaching the
# collimator's face at polar angle θ from its normal and azimuth φ (from the direction of a neighbouring hole).

# %%
names = list(windows)
theta, phi = np.linspace(0.0, 40.0, 161), np.arange(0.0, 31.0)[:, None]
response = simulator.response(208.37, theta, phi)                # [azimuth, angle, window]
acceptance = np.degrees(np.arctan(2.94 * 2 / np.sqrt(3) / 40.64))   # corner to corner of a hole, over its length
print(f"through these holes a photon can pass without touching lead up to {acceptance:.2f}°")

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.7), gridspec_kw={"wspace": 0.27})
for name, colour in zip(["208 keV", "208 keV lower", "113 keV"], [BLUE, ORANGE, GREEN]):
    axes[0].semilogy(theta, response.mean(axis=0)[:, names.index(name)], color=colour, lw=1.6, label=f"{name} window")
axes[0].axvline(acceptance, color="0.5", lw=0.8, ls=":")
axes[0].set(xlim=(0, 40), ylim=(1e-7, 1), xlabel="angle from the collimator's normal θ (degrees)",
            ylabel="counts per photon", title="a 208.4 keV photon, by window (mean over φ)")
axes[0].legend(fontsize=8.5)
w = names.index("208 keV")
for j in [0, 10, 20, 30]:
    axes[1].semilogy(theta, response[j, :, w], lw=1.3, color=plt.cm.viridis(j / 32), label=f"φ = {j}°")
axes[1].set(xlim=(0, 40), ylim=(1e-7, 1), xlabel="θ (degrees)", title="208 keV window, by azimuth")
axes[1].legend(fontsize=8.5);

# %% [markdown]
# Inside the holes' acceptance (dotted) the response is the geometric one. Beyond it, what remains is penetration
# and scatter in the lead, three to five decades lower but spread over a far larger solid angle. A 208 keV photon
# also gives counts in the lower scatter window and even in the 113 keV window: it left only part of its energy in
# the crystal, or came back from the glass behind it. The azimuth matters little for this collimator at this energy:
# the four curves on the right differ by no more than the table's own noise.
#
# Straight down the holes, as a function of the photon's energy:

# %%
energies = np.linspace(60, 330, 271)
on_axis = simulator.response(energies, theta_deg=0.0)            # [energy, window]
fig, ax = plt.subplots(figsize=(8.5, 3.4))
for name, colour in zip(["113 keV", "208 keV", "208 keV lower", "208 keV upper"], [GREEN, BLUE, ORANGE, "0.45"]):
    ax.plot(energies, on_axis[:, names.index(name)], color=colour, lw=1.5, label=f"{name} window")
ax.set(xlabel="energy of the arriving photon (keV)", ylabel="counts per photon", title="response at θ = 0, by window")
ax.legend(fontsize=8.5);

# %% [markdown]
# ## Fast projections
#
# `project` uses the ARF by default. The same view with the same number of photons:

# %%
start = time.perf_counter()
fast = simulator.project(histories_per_view=histories, views=[0])
seconds_fast = time.perf_counter() - start
print(f"from the ARF: {seconds_fast:.1f} s; photon by photon: {seconds_slow:.0f} s\n")
print(f"{'window':16s} {'photon by photon':>17s} {'from the ARF':>13s} {'difference':>11s}   (counts per second per MBq)")
for w, name in enumerate(names):
    a, b = float(slow[w].sum()) / MBq, float(fast[w].sum()) / MBq
    print(f"{name:16s} {a:17.3f} {b:13.3f} {b / a - 1:+11.2%}")

# %%
fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.4), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1, 1.3]})
for row, name in enumerate(["208 keV", "113 keV"]):
    w = names.index(name)
    vmax = float(slow[w, 0].max()) / MBq
    for ax, image, title in zip(axes[row], [slow, fast], ["photon by photon", "from the ARF"]):
        ax.imshow(image[w, 0, 16:112, 32:96].T / MBq, cmap="Greys", origin="lower", vmin=0, vmax=vmax)
        ax.set_title(f"{name} window\n{title}")
        ax.axis("off")
    z = slice(67, 72)                                            # rows through the spheres' plane
    axes[row, 2].plot(slow[w, 0, :, z].sum(axis=1) / MBq, color="0.1", lw=1.4, label="photon by photon")
    axes[row, 2].plot(fast[w, 0, :, z].sum(axis=1) / MBq, color=BLUE, lw=1.4, ls="--", label="from the ARF")
    axes[row, 2].set(xlim=(16, 112), xlabel="detector bin", ylabel="counts per second per MBq",
                     title=f"{name} window, a profile through the spheres")
    axes[row, 2].legend(fontsize=8.5)

# %% [markdown]
# The two agree in every window, to a fraction of a per cent. With the same number of photons the ARF's image is also
# the smoother one.

# %% [markdown]
# ## The whole acquisition
#
# All 120 views in all six windows, with the part that scattered in the phantom:

# %%
start = time.perf_counter()
rate, scattered = simulator.project(histories_per_view=1e8, return_scatter=True)
print(f"{1e8 * angles_deg.size:.1e} photons, 120 views x 6 windows, in {time.perf_counter() - start:.0f} s")
for w, name in enumerate(names):
    print(f"{name:16s} {rate[w].sum() / angles_deg.size / MBq:7.3f} counts per second per MBq per view, "
          f"{scattered[w].sum() / rate[w].sum():4.0%} scattered in the phantom")

# %% [markdown]
# ## Point spread functions
#
# The response to a point in air at a distance is the ARF seen from that point. `spectmc.psf_kernels` gives it at
# any distances, in counts per decay: the kernels an analytic system matrix convolves with (PyTomography's
# `SPECTMonteCarloPSFTransform` takes them as they are).

# %%
kernels = spectmc.psf_kernels(camera, "Lu-177", [windows["208 keV"], windows["113 keV"]])
distances = np.array([50.0, 150.0, 300.0])
fig, axes = plt.subplots(2, 3, figsize=(9.5, 6.4), gridspec_kw={"wspace": 0.05, "hspace": 0.22})
for row, (kernel, name) in zip(axes, zip(kernels, ["208 keV", "113 keV"])):
    images = kernel(distances, (1.0, 1.0), (161, 161))           # [distance, r, z] on 1 mm bins
    for ax, d, image in zip(row, distances, images):
        norm = LogNorm(vmin=image.max() * 1e-3, vmax=image.max())
        ax.imshow(np.clip(image, norm.vmin, None).T, cmap="Greys", norm=norm, extent=(-80, 80, -80, 80))
        ax.set_title(f"{name} window, {d:.0f} mm\n{image.sum() * 1e6:.1f} counts per second per MBq", fontsize=9)
        ax.axis("off")
simulator.close()

# %% [markdown]
# Each image spans three decades below its peak. The 113 keV window's kernels have the wider skirt: part of what
# it counts are 208 keV photons that crossed the septa.
#
# ## When to use which
#
# | | Photon by photon (`arf=False`, `spectrum`) | From the ARF (`project`) |
# |---|---|---|
# | Needs | nothing | the ARF: minutes, once per camera and set of windows |
# | Gives | windows, spectra, components | windows (and the part scattered in the object) |
# | Use it for | spectra, components, trying cameras, checking the ARF | whole acquisitions, and what reconstruction packages take from spectmc: back projectors and PSF kernels |
