# %% [markdown]
# # Energy spectra
#
# The `spectrum` routine gives what a camera's multichannel analyser would show: counts per keV over the whole
# detector. Every photon is followed through the object, the collimator, the crystal and the glass behind it, so the
# spectrum has all of it: photopeaks, scatter from the object, the backscatter peak, iodine escape peaks, lead x-rays,
# and the down-scatter of lines far above the windows.
#
# No ARF is involved, so nothing has to be built first and any camera can be tried at once.

# %% tags=["hide-input"]
import time
import matplotlib.pyplot as plt
import numpy as np
import spectmc
from spectmc import phantoms

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                     "axes.titlesize": 10.5, "legend.frameon": False})
BLUE, ORANGE, GREEN, PURPLE = "#257de0", "#f47230", "#00b894", "#a347e1"

# %% [markdown]
# ## One spectrum
#
# Lu-177 in a hot sphere inside a cylinder of water, on a medium energy collimator. The simulator's windows are not
# used by `spectrum` (they are drawn in grey); `from_keV` is how far down photons are followed, 20 keV by default.
#
# The result is per view (the mean of the views simulated) and, for a phantom, per second. Divided by the phantom's
# activity it is in **counts per second per MBq per keV**.
#
# The detector's energy resolution, the FWHM of the energy it reports for a deposit of energy $E$:
#
# $$\mathrm{FWHM}(E) = 0.099 \times 140.5\ \mathrm{keV} \times \sqrt{\frac{E}{140.5\ \mathrm{keV}}}$$

# %%
resolution = lambda E: 0.099 * 140.5 * np.sqrt(E / 140.5)        # FWHM in keV: 9.9 % at 140.5 keV
medium_energy = spectmc.Camera(spectmc.Collimator(hole_diameter_mm=2.94, septal_thickness_mm=1.14, hole_length_mm=40.64),
                               crystal_mm=9.525, energy_resolution=resolution, intrinsic_fwhm_mm=3.8)
phantom = phantoms.sphere_in_cylinder(sphere_radius_mm=20, sphere_activity=500, background_activity=50)
MBq = phantom.activity_MBq[0]
orbit = dict(angles_deg=np.arange(0.0, 360.0, 90.0), radii_mm=np.full(4, 200.0), phantom=phantom, pixel_mm=4.0, bins=128)

windows = [(101.7, 124.3), (187.6, 229.2)]                       # 20 % around 113 and 208.4 keV
simulator = spectmc.Simulator(medium_energy, ["Lu-177"], windows, **orbit)
start = time.perf_counter()
spectrum = simulator.spectrum(histories_per_view=2e7)
print(f"{4 * 2e7:.0e} photons in {time.perf_counter() - start:.1f} s")
simulator.close()

# %%
def draw(ax, spectrum, windows, upto, title):
    E = spectrum.energy_keV
    for lo, hi in windows:
        ax.axvspan(lo, hi, color="0.92", zorder=0)
    ax.semilogy(E, spectrum["total"] / MBq, color="0.1", lw=1.6, label="every photon")
    ax.semilogy(E, spectrum["unscattered"] / MBq, color=BLUE, lw=1.2, label="not scattered in the phantom")
    for k, colour in zip([1, 2, 3], [ORANGE, GREEN, PURPLE]):
        ax.semilogy(E, spectrum[f"order {k}"] / MBq, color=colour, lw=1.0,
                    label=f"scattered {k} time" + ("s" if k > 1 else ""))
    top = float((spectrum["total"] / MBq)[E > 40].max())
    ax.set(xlim=(spectrum.from_keV, upto), ylim=(top * 2e-4, top * 2.5), xlabel="energy (keV)",
           ylabel="counts per second per MBq per keV", title=title)

fig, ax = plt.subplots(figsize=(9, 3.9))
draw(ax, spectrum, windows, 340, "Lu-177 · medium energy collimator")
ax.legend(ncol=2, fontsize=8.5);

# %% [markdown]
# What is in it, from the right: the weak 250 and 321 keV lines; the 208 keV photopeak; photons that scattered once in
# the water just under it, twice and more further down; the 113 keV photopeak, which also holds 208 keV photons
# scattered back from the glass behind the crystal; lead's K x-rays from the collimator at 73 to 85 keV and Lu-177's
# own hafnium x-rays at 55 keV.
#
# A spectrum is a `Spectrum`: `energy_keV`, `counts[source, scatter order, channel]` (order 0 did not scatter in the
# phantom), and `spectrum["total"]`, `["unscattered"]`, `["scattered"]` or `["order 2"]` for the sources together.
# `in_window` adds up a window:

# %%
for window in windows:
    total, scattered = spectrum.in_window(window), spectrum.in_window(window, "scattered")
    print(f"{window[0]:.1f}-{window[1]:.1f} keV: {total / MBq:6.2f} counts per second per MBq, "
          f"{scattered / total:.0%} scattered in the phantom")

# %% [markdown]
# ## Other isotopes, other collimators
#
# The same phantom filled with five sources, each on the collimator it is imaged with. A source is named in words:
# `"Tc-99m"` is the nuclide alone, `"Ac-225 + daughters"` holds Ac-225's whole chain in equilibrium
# (`spectmc.source(name).describe()` lists what a name holds, `spectmc.nuclides()` every nuclide with decay data).

# %%
def collimator(hole, septa, length):
    return spectmc.Camera(spectmc.Collimator(hole_diameter_mm=hole, septal_thickness_mm=septa, hole_length_mm=length),
                          crystal_mm=9.525, energy_resolution=resolution, intrinsic_fwhm_mm=3.8)

low_energy, high_energy = collimator(1.11, 0.16, 24.05), collimator(4.0, 2.0, 59.7)
cases = [  # source, collimator, photopeak windows (keV), plotted up to (keV)
    ("Tc-99m", "low energy", low_energy, [(129.96, 151.04)], 180),
    ("In-111", "medium energy", medium_energy, [(154.1, 188.3), (220.7, 269.7)], 300),
    ("Lu-177", "medium energy", medium_energy, [(101.7, 124.3), (187.6, 229.2)], 340),
    ("I-131", "high energy", high_energy, [(327.6, 400.4)], 800),
    ("Ac-225 + daughters", "high energy", high_energy, [(196.2, 239.8), (396.0, 484.0)], 1700),
]
print(spectmc.source("Ac-225 + daughters").describe())

# %%
spectra = {}
for name, label, camera, wins, upto in cases:
    simulator = spectmc.Simulator(camera, [name], wins, **orbit)
    start = time.perf_counter()
    spectra[name] = simulator.spectrum(histories_per_view=2e7)
    simulator.close()
    print(f"{name:20s} {time.perf_counter() - start:5.1f} s")

fig, axes = plt.subplots(len(cases), 1, figsize=(9, 3.1 * len(cases)), gridspec_kw={"hspace": 0.45})
for ax, (name, label, camera, wins, upto) in zip(axes, cases):
    draw(ax, spectra[name], wins, upto, f"{name} · {label} collimator")
axes[0].legend(ncol=2, fontsize=8.5);

# %% [markdown]
# I-131's 364 keV photopeak stands on the down-scatter of its 637 and 723 keV photons, which cross the septa of
# even a high energy collimator. Ac-225 itself emits almost nothing a camera can use: what is imaged are Fr-221's
# 218 keV and Bi-213's 440 keV photons, under a continuum from Tl-209's 1567 keV line.

# %%
print(f"{'source':20s} {'window (keV)':>15s} {'cps/MBq':>9s} {'scattered in the phantom':>26s}")
for name, label, camera, wins, upto in cases:
    for window in wins:
        s = spectra[name]
        print(f"{name:20s} {window[0]:7.1f}-{window[1]:5.1f} {s.in_window(window) / MBq:9.2f} "
              f"{s.in_window(window, 'scattered') / s.in_window(window):26.0%}")

# %% [markdown]
# ## Several sources at once
#
# A simulator takes a list of sources, and a phantom's shapes an activity for each. Ac-225's chain split at Bi-213
# into two sources shows which part of the chain fills each window. Here both parts are everywhere at the same
# activity (in equilibrium Bi-213's is 1.0034 times Ac-225's).

# %%
split = phantoms.sphere_in_cylinder(sphere_radius_mm=20, sphere_activity=(500, 501.7), background_activity=(50, 50.17))
ac_windows = [(196.2, 239.8), (396.0, 484.0)]
simulator = spectmc.Simulator(high_energy, ["Ac-225 + daughters before Bi-213", "Bi-213 + daughters"], ac_windows,
                              angles_deg=orbit["angles_deg"], radii_mm=orbit["radii_mm"], phantom=split, pixel_mm=4.0,
                              bins=128)
both = simulator.spectrum(histories_per_view=2e7)
simulator.close()

fig, ax = plt.subplots(figsize=(9, 3.9))
for lo, hi in ac_windows:
    ax.axvspan(lo, hi, color="0.92", zorder=0)
E = both.energy_keV
ax.semilogy(E, both["total"] / split.activity_MBq[0], color="0.1", lw=1.6, label="both")
for name, colour in zip(both.sources, [BLUE, ORANGE]):
    ax.semilogy(E, both.source(name)["total"] / split.activity_MBq[0], color=colour, lw=1.2, label=name)
top = float((both["total"] / split.activity_MBq[0])[E > 40].max())
ax.set(xlim=(20, 1700), ylim=(top * 2e-4, top * 2.5), xlabel="energy (keV)",
       ylabel="counts per second per MBq of Ac-225 per keV", title="Ac-225's chain, split at Bi-213")
ax.legend(fontsize=8.5)
for window in ac_windows:
    parts = [both.source(name).in_window(window) for name in both.sources]
    print(f"{window[0]:.1f}-{window[1]:.1f} keV: " + ", ".join(f"{n} {p / sum(parts):.0%}" for n, p in zip(both.sources, parts)))

# %% [markdown]
# ## The energy resolution is a function
#
# A camera's `energy_resolution` is any function from a deposit's energy (keV) to the FWHM (keV) of what the
# detector reports. A NaI detector's is close to a square root; a detector with a floor of electronic noise or
# one that is better at high energy is one more lambda. Three models, with $E$ and the FWHM in keV:
#
# $$\mathrm{FWHM}_1(E) = 0.099 \times 140.5 \sqrt{\frac{E}{140.5}} \qquad \mathrm{FWHM}_2(E) = 0.06 \times 140.5 \sqrt{\frac{E}{140.5}} \qquad \mathrm{FWHM}_3(E) = 3 + 0.05\,E$$

# %%
models = {"9.9 % at 140.5 keV, ∝ √E": resolution,
          "6 % at 140.5 keV, ∝ √E": lambda E: 0.06 * 140.5 * np.sqrt(E / 140.5),
          "3 keV + 5 % of E": lambda E: 3.0 + 0.05 * E}
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [1, 1.7], "wspace": 0.25})
energies = np.linspace(20, 340, 200)
for (label, fwhm), colour in zip(models.items(), ["0.1", BLUE, ORANGE]):
    camera = spectmc.Camera(spectmc.Collimator(hole_diameter_mm=2.94, septal_thickness_mm=1.14, hole_length_mm=40.64),
                            crystal_mm=9.525, energy_resolution=fwhm, intrinsic_fwhm_mm=3.8)
    simulator = spectmc.Simulator(camera, ["Lu-177"], windows, **orbit)
    s = simulator.spectrum(histories_per_view=2e7)
    simulator.close()
    axes[0].plot(energies, fwhm(energies), color=colour, lw=1.4)
    axes[1].semilogy(s.energy_keV, s["total"] / MBq, color=colour, lw=1.3, label=label)
axes[0].set(xlabel="energy (keV)", ylabel="FWHM (keV)", title="the three models")
axes[1].set(xlim=(20, 340), ylim=(2e-3, 4), xlabel="energy (keV)", ylabel="counts per second per MBq per keV",
            title="Lu-177 with each")
axes[1].legend(fontsize=8.5);

# %% [markdown]
# ## Where next
#
# - [Components](04_components.ipynb): a spectrum as a matrix, by what the collimator did and by backscatter.
# - [The physics data](07_physics_data.ipynb): the emission lines and cross sections behind these spectra.
