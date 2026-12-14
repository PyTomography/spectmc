# %% [markdown]
# # A realistic patient: a CT, organ masks and time points
#
# A patient study to try methods on, made from two things a clinic has: a **CT** and **organ masks** drawn on it.
# The CT gives the tissue and density of every voxel; the masks say where the activity is. Each organ is simulated
# once, for 1 MBq, and because projection is linear in the activity, the scans of a whole therapy cycle are then
# sums of those few simulations:
#
# $$\text{counts}(t) \sim \text{Poisson}\Big(T_\text{view} \sum_{\text{organs } i} A_i(t)\; P_i\Big)$$
#
# with $P_i$ the count rate per MBq from organ $i$ (simulated), $A_i(t)$ its activity at time $t$ (yours to choose)
# and $T_\text{view}$ the time per view. New kinetics, another time point or another injected activity need no new
# simulation.

# %% tags=["hide-input"]
import datetime
import time
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import spectmc

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                     "axes.titlesize": 10.5, "legend.frameon": False})
COLOURS = {"kidneys": "#00b894", "liver": "#f47230", "spleen": "#257de0", "bowel": "#c99a00", "bladder": "#8e5bd0",
           "lesions": "#d62728", "rest of the body": "0.45"}

# %% [markdown]
# ## The input: a CT and organ masks
#
# The CT is that of a Lu-177-PSMA SPECT/CT, from PyTomography's tutorial data (`SPECT/Lu177-PSMA-GEDisc`), and the
# organs are the ones [TotalSegmentator](https://github.com/wasserth/TotalSegmentator) drew on it, which that dataset
# holds as an RT structure set. `docs/tutorials/data/prepare_patient.py` put both on the simulation's grid, 128³
# voxels of 4.42 mm centred on the camera's axis: the CT averaged over each voxel, and one label per voxel. It also
# found the body, so that the bed gets no activity, and added two lesions by hand (spheres in the L2 vertebra and the
# left hip bone). The result is one small file:

# %%
data = np.load("../data/psma_patient.npz")
hu, labels, names, voxel_mm = data["hu"], data["labels"], [str(s) for s in data["names"]], float(data["voxel_mm"])
n = hu.shape[0]
voxel_mL = (voxel_mm / 10) ** 3
print(f"CT {hu.shape} voxels of {voxel_mm} mm, in HU; axes x to the patient's left, y to the back, z to the head")
for i, name in enumerate(names):
    print(f"  label {i}: {name:17s} {np.sum(labels == i) * voxel_mL:7.0f} mL")

# %% tags=["hide-input"]
organs = names[2:]
overlay = ListedColormap([COLOURS[name] for name in organs])
shown = np.ma.masked_less(labels.astype(float), 2)
y_cut, z_cut = int(np.argmax((labels == names.index("kidneys")).sum((0, 2)))), int(np.argmax((labels == names.index("kidneys")).sum((0, 1))))
fig, axes = plt.subplots(1, 2, figsize=(10, 5.2), constrained_layout=True)
for ax, ct, lab, origin, title in [(axes[0], hu[:, y_cut, :].T, shown[:, y_cut, :].T, "lower", "coronal"),
                                   (axes[1], hu[:, :, z_cut].T, shown[:, :, z_cut].T, "upper", "axial")]:
    ax.imshow(ct, cmap="gray", vmin=-250, vmax=350, origin=origin)
    ax.imshow(lab, cmap=overlay, vmin=1.5, vmax=len(names) - 0.5, alpha=0.6, origin=origin, interpolation="nearest")
    ax.set_title(f"the CT with the organ masks, {title}")
    ax.axis("off")
axes[1].legend(handles=[Patch(color=COLOURS[name], label=name) for name in organs], loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.02), fontsize=9, labelcolor="white");

# %% [markdown]
# ## The patient the photons see
#
# `Patient.from_hu` gives every voxel a tissue and a density from its Hounsfield unit
# ([the CT tutorial](08_patient_from_ct.ipynb) goes through the two tables behind it). The bed is in the CT, so it
# attenuates here as it does in a scan.

# %%
patient = spectmc.Patient.from_hu(hu)
print({name: f"{share:.1%}" for name, share in patient.shares().items()}, "of the voxels")

# %% [markdown]
# ## The scan
#
# The camera of the other tutorials (a medium energy collimator), Lu-177's two photopeak windows with the narrow
# windows beside them, and 96 views around the patient. The detector's energy resolution is
# $\mathrm{FWHM}(E) = 0.099 \times 140.5 \sqrt{E / 140.5}$ keV (9.9 % at 140.5 keV).

# %%
camera = spectmc.Camera(
    spectmc.Collimator(hole_diameter_mm=2.94, septal_thickness_mm=1.14, hole_length_mm=40.64),    # medium energy
    crystal_mm=9.525, energy_resolution=lambda E: 0.099 * 140.5 * np.sqrt(E / 140.5), intrinsic_fwhm_mm=3.8)
windows = {"113 keV lower": (90.4, 101.7), "113 keV": (101.7, 124.3), "113 keV upper": (124.3, 135.6),
           "208 keV lower": (166.7, 187.6), "208 keV": (187.6, 229.2), "208 keV upper": (229.2, 250.1)}
window_names = list(windows)
angles_deg = np.arange(96) * 3.75                 # the detector is behind the patient at 0° and in front at 180°
radii_mm = np.full(96, 290.0)
simulator = spectmc.Simulator(camera, ["Lu-177"], list(windows.values()), angles_deg, radii_mm,
                              patient=patient, voxel_mm=voxel_mm)

# %% [markdown]
# ## One simulation per organ
#
# Each organ is filled evenly with 1 MBq and projected. `decays` that add up to 10⁶ are 1 MBq for one second, so
# what comes back is a count rate per MBq, in every window, view and detector bin.

# %%
rate = {}                                         # organ -> counts per second per MBq, [window, view, r, z]
start = time.perf_counter()
for name in names[1:]:
    mask = labels == names.index(name)
    decays = 1e6 * mask / mask.sum()
    rate[name] = simulator.project(decays[None].astype(np.float32), histories_per_view=1e8)
    print(f"{name:17s} {rate[name][window_names.index('208 keV')].sum() / len(angles_deg):6.2f} counts per second per MBq"
          f" in the 208 keV window    ({time.perf_counter() - start:4.0f} s)")
simulator.close()

# %% tags=["hide-input"]
w208, front = window_names.index("208 keV"), 48                           # the view from the front, at 180°
fig, axes = plt.subplots(1, len(rate), figsize=(13, 3.6), gridspec_kw={"wspace": 0.03})
for ax, (name, r) in zip(axes, rate.items()):
    ax.imshow(r[w208, front, 10:118].T, cmap="Greys", origin="lower")
    ax.set_title(f"{name}\n{r[w208, front].sum():.1f} cps/MBq", fontsize=9)
    ax.axis("off")
fig.suptitle("208 keV window, from the front: each organ alone, each on its own grey scale", fontsize=10, y=0.97);

# %% [markdown]
# An organ's count rate per MBq says how much of it the camera sees: the lesion in the spine and the kidneys lie
# toward the back, so from the front they are seen through more of the patient than the bowel is.
#
# ## Time points
#
# What changes over a therapy cycle is how much activity each organ holds. Here each follows
#
# $$A_i(t) = A_{0,i}\,\big(1 - e^{-\ln 2\; t / T_{\text{in},i}}\big)\; e^{-\ln 2\; t / T_{\text{eff},i}}$$
#
# an uptake with half-time $T_\text{in}$ (left out where it is 0: the organ is full at once) and a clearance with the
# effective half-life $T_\text{eff}$, which includes Lu-177's physical decay. **The numbers below are illustrative,
# of the size a Lu-177-PSMA cycle of 7.4 GBq gives, and are not this patient's**: put in your own.

# %%
kinetics = {                     # A0 (MBq), uptake half-time (h), effective half-life (h)
    "rest of the body": (900.0, 0.0, 18.0),
    "kidneys": (190.0, 0.0, 40.0),
    "liver": (150.0, 0.0, 30.0),
    "spleen": (35.0, 0.0, 30.0),
    "bowel": (110.0, 12.0, 45.0),
    "bladder": (40.0, 0.0, 8.0),
    "lesions": (22.0, 8.0, 80.0),
}
times_h = [4.0, 24.0, 96.0, 168.0]
seconds_per_view = 15.0


def activity(name, t_h):
    a0, t_in, t_eff = kinetics[name]
    uptake = 1.0 - np.exp(-np.log(2) * t_h / t_in) if t_in > 0 else 1.0
    return a0 * uptake * np.exp(-np.log(2) * t_h / t_eff)


print("MBq at " + "".join(f"{t:>8.0f} h" for t in times_h))
for name in kinetics:
    print(f"{name:17s}" + "".join(f"{activity(name, t):10.1f}" for t in times_h))

# %% tags=["hide-input"]
t = np.linspace(0.5, 200, 400)
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for name in kinetics:
    ax.semilogy(t, activity(name, t), color=COLOURS[name], lw=1.6, label=name)
    ax.semilogy(times_h, [activity(name, v) for v in times_h], "o", color=COLOURS[name], ms=5, mec="white", mew=1)
ax.set(xlabel="hours after injection", ylabel="activity in the field of view (MBq)", ylim=(0.3, 2000),
       title="the activity of each organ, and the four scans")
ax.legend(fontsize=8.5, ncol=2, loc="upper right");

# %% [markdown]
# Each scan is the sum of the organs' rates, weighted by their activities at that time, times the time per view;
# the counts measured are a Poisson sample of it.

# %%
rng = np.random.default_rng(0)
expected = np.stack([sum(activity(name, t_h) * rate[name] for name in kinetics) * seconds_per_view for t_h in times_h])
counts = rng.poisson(expected)                    # [time, window, view, r, z]
for t_h, c in zip(times_h, counts):
    print(f"{t_h:5.0f} h: {c[w208].sum():>11,} counts in the 208 keV window, {c[window_names.index('113 keV')].sum():>11,} in the 113 keV window")

# %% tags=["hide-input"]
back = 0
fig, axes = plt.subplots(2, len(times_h), figsize=(11, 7.6), gridspec_kw={"wspace": 0.03, "hspace": 0.1})
for row, (view, side) in enumerate([(front, "from the front"), (back, "from the back")]):
    for ax, t_h, c in zip(axes[row], times_h, counts):
        image = c[w208, view, 10:118].T
        ax.imshow(image, cmap="Greys", origin="lower", vmax=np.percentile(image, 99.9))
        ax.set_title(f"{t_h:.0f} h, {side}", fontsize=9.5)
        ax.axis("off")
fig.suptitle(f"208 keV window: the counts of one view ({seconds_per_view:.0f} s) at each time point, each on its own grey scale",
             fontsize=10, y=0.93);

# %% [markdown]
# Early on the scan is mostly the activity that has not yet cleared from the body; by a week the lesions and the
# kidneys stand out, in far fewer counts. The same is true in every window:

# %% tags=["hide-input"]
fig, ax = plt.subplots(figsize=(6.4, 3.4))
for name, colour in [("208 keV", "#257de0"), ("113 keV", "#00b894"), ("208 keV lower", "#f47230")]:
    ax.semilogy(times_h, counts[:, window_names.index(name)].sum(axis=(1, 2, 3)), "o-", color=colour, lw=1.6, label=f"{name} window")
ax.set(xlabel="hours after injection", ylabel="counts in the scan", title="total counts of each scan")
ax.legend(fontsize=8.5);

# %% [markdown]
# ## Save it
#
# The four scans, what they are samples of, each organ's rate per MBq (to make other time points from), and the
# truth: the labels and the activity put into each of them.

# %%
folder = Path("outputs")
folder.mkdir(exist_ok=True)
np.savez_compressed(
    folder / "psma_patient_timepoints.npz",
    counts=counts.astype(np.uint16 if counts.max() < 65536 else np.uint32), expected=expected.astype(np.float32),
    times_h=times_h, seconds_per_view=seconds_per_view, windows_keV=np.array(list(windows.values())),
    window_names=window_names, angles_deg=angles_deg, radii_mm=radii_mm, voxel_mm=voxel_mm,
    organs=list(kinetics), rate_per_MBq=np.stack([rate[name] for name in kinetics]).astype(np.float32),
    activity_MBq=np.array([[activity(name, t_h) for name in kinetics] for t_h in times_h]),
    labels=labels, label_names=names, hu=hu, density=patient.density.astype(np.float32))
print(f"{(folder / 'psma_patient_timepoints.npz').stat().st_size / 1e6:.0f} MB")

# %% [markdown]
# ## Save the scans as DICOM
#
# For software that reconstructs from DICOM: one NM file per time point, as a scanner would store it
# (`pip install spectmc[dicom]`), and the CT the simulation used.
# The projections go into one NM file, laid out as a scanner's (one detector, one rotation, a radial position for
# every view, the position tags as GE writes them), and the object into a CT series in the same frame of reference.
# PyTomography's `io.SPECT.read_dicom` gives the counts back bin for bin, with the views, windows and nuclide as
# written, and its attenuation map from the CT lies on the simulation's object. Other software has not been tried:
# the files say `spectmc` as their manufacturer, and a program that reads vendor-specific tags may want more.
#
# `centre_mm` says where the simulated grid sits in the patient's own CT, so the files are in that CT's frame: the
# patient's original CT series lines up with them as well as the one written here.

# %%
study = spectmc.dicom.Study(patient_name="Simulated PSMA patient")
for t_h, scan in zip(times_h, counts):
    simulator.save_dicom(folder / f"scan_{t_h:03.0f}h.dcm", scan, seconds_per_view, window_names=window_names,
                         collimator="ME", centre_mm=data["centre_mm"], study=study,
                         when=study.when + datetime.timedelta(hours=t_h), description=f"Simulated scan at {t_h:.0f} h")
spectmc.dicom.save_ct(folder / "ct", hu, voxel_mm, centre_mm=data["centre_mm"], study=study)
print(sorted(p.name for p in folder.glob("scan_*h.dcm")), f"and {len(list((folder / 'ct').glob('*.dcm')))} CT slices")

# %% [markdown]
# ## With your own patient
#
# - **The CT**: any CT in Hounsfield units, resampled to a cubic grid whose voxels are the detector's bins, centred
#   on the camera's axis.
# - **The masks**: TotalSegmentator writes one mask per organ from a CT (`TotalSegmentator -i ct.nii.gz -o masks`);
#   resample them with the CT and number them into one label array. Anything else with a mask works the same way: a
#   lesion drawn by hand, or a PET image, whose voxel values then go into `decays` in place of an even filling.
# - **The activities**: one number per organ and time point. Organs that always keep the same ratio to each other can
#   share a simulation.
