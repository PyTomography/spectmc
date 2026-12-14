# %% [markdown]
# # Synthetic SPECT data
#
# A complete acquisition to try reconstruction methods on: the NEMA body filled with Lu-177, 120 views in six energy
# windows, with Poisson noise. Because it is simulated, everything a measurement hides is known: the activity in
# every sphere, and which counts scattered in the phantom.
#
# The projections come from the camera's ARF ([the ARF tutorial](05_arf.ipynb) builds it for this camera and these
# windows; here it is read from the cache, or built if that tutorial was not run).

# %% tags=["hide-input"]
import time
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import spectmc
from spectmc import phantoms

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                     "axes.titlesize": 10.5, "legend.frameon": False})
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"

# %% [markdown]
# ## The acquisition
#
# A medium energy collimator, six energy windows, 120 views of 20 s.
# The detector's energy resolution is $\mathrm{FWHM}(E) = 0.099 \times 140.5 \sqrt{E / 140.5}$ keV (9.9 % at 140.5 keV), as in the
# other tutorials.

# %%
camera = spectmc.Camera(
    spectmc.Collimator(hole_diameter_mm=2.94, septal_thickness_mm=1.14, hole_length_mm=40.64),    # medium energy
    crystal_mm=9.525, energy_resolution=lambda E: 0.099 * 140.5 * np.sqrt(E / 140.5), intrinsic_fwhm_mm=3.8)
windows = {"113 keV lower": (90.4, 101.7), "113 keV": (101.7, 124.3), "113 keV upper": (124.3, 135.6),
           "208 keV lower": (166.7, 187.6), "208 keV": (187.6, 229.2), "208 keV upper": (229.2, 250.1)}
names = list(windows)
phantom = phantoms.nema_iq(sphere_activity=600, background_activity=60)          # kBq/mL
angles_deg = np.arange(0.0, 360.0, 3.0)                                          # 120 views
radii_mm = np.full(angles_deg.size, 250.0)
pixel_mm, bins, seconds_per_view = 4.0, 128, 20.0

simulator = spectmc.Simulator(camera, ["Lu-177"], list(windows.values()), angles_deg, radii_mm, phantom=phantom,
                              pixel_mm=pixel_mm, bins=bins)
start = time.perf_counter()
rate, rate_scattered = simulator.project(histories_per_view=2e8, return_scatter=True)       # counts per second
simulator.close()
print(f"{phantom.activity_MBq[0]:.0f} MBq of Lu-177; {2e8 * angles_deg.size:.1e} photons in {time.perf_counter() - start:.0f} s")

expected = rate * seconds_per_view                               # [window, view, r, z]
scattered = rate_scattered * seconds_per_view
counts = np.random.default_rng(0).poisson(expected)              # the acquisition
for w, name in enumerate(names):
    print(f"{name:14s} {counts[w].sum():>11,} counts, {scattered[w].sum() / expected[w].sum():4.0%} scattered in the phantom")

# %%
w113, w208 = names.index("113 keV"), names.index("208 keV")
fig, axes = plt.subplots(2, 5, figsize=(12, 5.0), gridspec_kw={"wspace": 0.04, "hspace": 0.12, "width_ratios": [1, 1, 1, 1, 1.6]})
for row, w in enumerate([w208, w113]):
    for ax, v in zip(axes[row], [0, 30, 60, 90]):
        ax.imshow(counts[w, v, 16:112, 36:92].T, cmap="Greys", origin="lower")
        ax.set_title(f"{names[w]} window, {angles_deg[v]:.0f}°", fontsize=9)
        ax.axis("off")
    axes[row, 4].imshow(counts[w, :, 16:112, 69], cmap="Greys", origin="lower", aspect="auto")
    axes[row, 4].set_title("sinogram of the spheres' plane", fontsize=9)
    axes[row, 4].axis("off")

# %% [markdown]
# ## What a measurement hides: the scatter
#
# The simulation knows which counts scattered in the phantom. The triple energy window estimate takes the scatter
# under a photopeak from the two narrow windows beside it: with $C$ the counts in a window and $w$ its width,
#
# $$S_\text{peak} \approx \left(\frac{C_\text{lower}}{w_\text{lower}} + \frac{C_\text{upper}}{w_\text{upper}}\right) \frac{w_\text{peak}}{2}$$
#
# Here it can be checked against the truth, bin by bin.

# %%
def triple_energy_window(data, peak):
    lower, upper = names.index(f"{peak} lower"), names.index(f"{peak} upper")
    width = lambda name: windows[name][1] - windows[name][0]
    return (data[lower] / width(f"{peak} lower") + data[upper] / width(f"{peak} upper")) * width(peak) / 2

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.5), gridspec_kw={"wspace": 0.25})
for ax, peak in zip(axes, ["208 keV", "113 keV"]):
    w = names.index(peak)
    rows = slice(60, 80)
    ax.plot(expected[w, 0, :, rows].sum(axis=1), color="0.1", lw=1.4, label="all counts")
    ax.plot(scattered[w, 0, :, rows].sum(axis=1), color=BLUE, lw=1.4, label="scattered in the phantom (truth)")
    ax.plot(triple_energy_window(expected, peak)[0, :, rows].sum(axis=1), color=ORANGE, lw=1.4, ls="--",
            label="triple energy window estimate")
    ax.set(xlim=(16, 112), xlabel="detector bin", ylabel="expected counts", title=f"{peak} window, view at 0°")
    truth, estimate = scattered[w].sum(), triple_energy_window(expected, peak).sum()
    print(f"{peak}: scatter {truth / expected[w].sum():.1%} of the counts; the estimate gives {estimate / expected[w].sum():.1%}")
axes[0].legend(fontsize=8.5);

# %% [markdown]
# In both windows the estimate follows the true scatter's shape and comes out a few points above it. It is not the
# phantom's scatter alone: the narrow windows also hold photons that scattered in the camera, and unscattered 208 keV
# photons that left only part of their energy in the crystal.

# %% [markdown]
# ## Save it
#
# The noisy counts, what they are a sample of, the truth on a grid and everything a reconstruction needs to know
# about the scan, in one file.

# %%
truth = phantom.voxelize(shape=bins, voxel_mm=pixel_mm)          # density (g/cm3) and activity (kBq/mL) on the grid
folder = Path("outputs")
folder.mkdir(exist_ok=True)
np.savez_compressed(folder / "lu177_nema_synthetic.npz", counts=counts, expected=expected.astype(np.float32),
                    scattered=scattered.astype(np.float32), window_names=np.array(names),
                    windows_keV=np.array(list(windows.values())), angles_deg=angles_deg, radii_mm=radii_mm,
                    pixel_mm=pixel_mm, seconds_per_view=seconds_per_view, true_activity_kBq_per_mL=truth.activity[0],
                    density_g_per_cm3=truth.density)
print(f"{(folder / 'lu177_nema_synthetic.npz').stat().st_size / 1e6:.0f} MB")

# %% [markdown]
# The file holds what a reconstruction needs and what it should find: load it into the reconstruction package of your
# choice. PyTomography's Monte Carlo system matrices use this same simulator as their projector.
#
# ## Save it as DICOM
#
# For software that reconstructs from DICOM, the same scan as a scanner would store it (`pip install spectmc[dicom]`).
# The projections go into one NM file, laid out as a scanner's (one detector, one rotation, a radial position for
# every view, the position tags as GE writes them), and the object into a CT series in the same frame of reference.
# PyTomography's `io.SPECT.read_dicom` gives the counts back bin for bin, with the views, windows and nuclide as
# written, and its attenuation map from the CT lies on the simulation's object. Other software has not been tried:
# the files say `spectmc` as their manufacturer, and a program that reads vendor-specific tags may want more.

# %%
study = spectmc.dicom.Study(patient_name="Simulated NEMA phantom")
simulator.save_dicom(folder / "lu177_nema.dcm", counts, seconds_per_view, window_names=names, collimator="ME", study=study)
spectmc.dicom.save_ct(folder / "lu177_nema_ct", spectmc.dicom.hu_from_density(truth.density), pixel_mm, study=study)
print(f"{(folder / 'lu177_nema.dcm').stat().st_size / 1e6:.0f} MB of projections, {len(list((folder / 'lu177_nema_ct').glob('*.dcm')))} CT slices")

# %% [markdown]
#
# ## Where next
#
# - [A patient from a CT](08_patient_from_ct.ipynb): the same, for an object that is not made of shapes.
# - [Components](04_components.ipynb): split these projections by what the collimator did to each photon.
