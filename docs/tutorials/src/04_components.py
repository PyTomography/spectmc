# %% [markdown]
# # Components: what happened to each photon
#
# When every photon is followed through the camera, spectmc knows what happened to each one that is counted. Three
# things can be said of it, and they are independent of one another:
#
# | | | |
# |---|---|---|
# | **In the object** | unscattered | came straight from where it was emitted |
# | | scattered | scattered in the object (a spectrum keeps the number of times: order 1, 2, ...) |
# | **In the collimator** | geometric | passed through a hole without touching lead |
# | | penetration | crossed lead without interacting |
# | | scatter | scattered in the lead |
# | | x-rays | is a K x-ray made in the lead |
# | **Behind the crystal** | no backscatter | all its energy was left in the crystal on the way in |
# | | backscatter | some of it was left after scattering in the glass behind the crystal |
#
# A photon that crossed a septum can also scatter back from the glass, so backscatter is not a fifth kind of
# collimator event: it is an axis of its own. With `components=True` a spectrum or a projection comes as that
# **matrix**, and every counted photon is in exactly one of its cells, so the cells add up to the whole.
#
# | Routine | The matrix |
# |---|---|
# | `spectrum(components=True)` | `spectrum.components[source, scatter order, collimator, backscatter, energy]` |
# | `project(arf=False, components=True)` | `parts.counts[object, collimator, backscatter, window, view, r, z]` |
#
# Components need the photon by photon routines: the ARF holds all of them added together.

# %% tags=["hide-input"]
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import spectmc
from spectmc import phantoms

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                     "axes.titlesize": 10.5, "legend.frameon": False})
COLOURS = {"geometric": "#257de0", "penetration": "#f47230", "scatter": "#00b894", "x-rays": "#a347e1"}

# %% [markdown]
# ## A point source in air
#
# I-131 is the classic case: its 364 keV photons, and the 637 and 723 keV photons above them, cross the septa of
# even a high energy collimator. A 1 MBq point 100 mm in front of the camera, one view, 2 mm bins.
#
# The detector's energy resolution is $\mathrm{FWHM}(E) = 0.099 \times 140.5 \sqrt{E / 140.5}$ keV (9.9 % at 140.5 keV), as in the
# other tutorials.

# %%
resolution = lambda E: 0.099 * 140.5 * np.sqrt(E / 140.5)

def camera(hole, septa, length):
    return spectmc.Camera(spectmc.Collimator(hole_diameter_mm=hole, septal_thickness_mm=septa, hole_length_mm=length),
                          crystal_mm=9.525, energy_resolution=resolution, intrinsic_fwhm_mm=3.8)

high_energy, medium_energy, low_energy = camera(4.0, 2.0, 59.7), camera(2.94, 1.14, 40.64), camera(1.11, 0.16, 24.05)
point = phantoms.point_sources([(0, 0, 0)], activity_MBq=1.0)
window = [(327.6, 400.4)]                                        # 20 % around 364.5 keV
simulator = spectmc.Simulator(high_energy, ["I-131"], window, angles_deg=[0.0], radii_mm=[100.0], phantom=point,
                              pixel_mm=2.0, bins=128)
parts = simulator.project(histories_per_view=1e9, arf=False, components=True)
print(type(parts).__name__, parts.counts.shape, "= [object, collimator, backscatter, window, view, r, z]")
print("object:     ", parts.patient_parts)
print("collimator: ", parts.collimator_parts)
print("backscatter:", parts.backscatter_parts)

# %% [markdown]
# `parts["unscattered", "penetration", "backscatter"]` is one cell; `"all"` in a place adds that axis up, so
# `parts["all", "geometric"]` is everything that came through the holes, and `parts.total` everything. Each is
# `[window, view, r, z]`.
#
# The point's image in every cell of collimator × backscatter, on one logarithmic grey scale spanning four decades
# (counts per second per MBq), with each cell's share of the window's counts:

# %%
total = parts.total[0, 0]
norm = LogNorm(vmin=float(total.max()) * 1e-4, vmax=float(total.max()))
fig, axes = plt.subplots(2, 4, figsize=(10.5, 5.6), constrained_layout=True)
for row, back in enumerate(parts.backscatter_parts):
    for ax, name in zip(axes[row], parts.collimator_parts):
        image = parts["all", name, back][0, 0]
        im = ax.imshow(np.clip(image, norm.vmin, None).T, cmap="Greys", norm=norm, origin="lower")
        ax.set_title(f"{name}, {back}\n{image.sum() / total.sum():.1%}", fontsize=9)
        ax.axis("off")
fig.colorbar(im, ax=axes, shrink=0.7, label="counts per second per MBq per bin");

# %%
share = parts.shares()[:, :, :, 0].sum(axis=0)                   # [collimator, backscatter], this window
print(f"{'':16s}" + "".join(f"{name:>14s}" for name in parts.collimator_parts) + f"{'all':>10s}")
for b, back in enumerate(parts.backscatter_parts):
    print(f"{back:16s}" + "".join(f"{v:14.1%}" for v in share[:, b]) + f"{share[:, b].sum():10.1%}")
print(f"{'all':16s}" + "".join(f"{v:14.1%}" for v in share.sum(axis=1)) + f"{share.sum():10.1%}")

# %% [markdown]
# The geometric cell is the round spot a parallel-hole collimator is designed to give. Penetration is the six-armed
# star: along the directions between neighbouring holes a photon meets the least lead. Scatter in the lead is a wide
# halo. The lower row holds the photons of each column that also scattered back from the glass behind the crystal.
#
# The table is why backscatter is an axis of its own. It is about 5 % of this window, and almost none of it follows a
# clean pass through a hole: a 364 keV photon that scatters back leaves too little energy to stay in the window. What
# backscatters into the window are the 637 and 723 keV photons, and those reached the crystal by crossing or
# scattering in the lead.
#
# ## The spectrum as a matrix
#
# `spectrum(components=True)` gives the same split of the energy spectrum, with the object's axis by the number of
# scatters. `spectrum[patient, collimator, backscatter]` reads a cell or, with `"all"` or `"total"`, a sum of them.

# %%
spectrum = simulator.spectrum(histories_per_view=2e8, components=True)
simulator.close()
print(spectrum.components.shape, "= [source, scatter order, collimator, backscatter, energy]")

def draw(ax, spectrum, per, windows, upto, title, patient="total"):
    E = spectrum.energy_keV
    for lo, hi in windows:
        ax.axvspan(lo, hi, color="0.92", zorder=0)
    ax.semilogy(E, spectrum[patient] / per, color="0.1", lw=1.6)
    for name in spectrum.collimator_parts:
        ax.semilogy(E, spectrum[patient, name, "no backscatter"] / per, color=COLOURS[name], lw=1.2)
        ax.semilogy(E, spectrum[patient, name, "backscatter"] / per, color=COLOURS[name], lw=1.0, ls="--")
    top = float((spectrum[patient] / per)[E > 40].max())
    ax.set(xlim=(spectrum.from_keV, upto), ylim=(top * 1e-4, top * 2.5), xlabel="energy (keV)",
           ylabel="counts per second per MBq per keV", title=title)
    handles = [Line2D([], [], color="0.1", lw=1.6, label="every photon")]
    handles += [Line2D([], [], color=COLOURS[name], lw=1.2, label=name) for name in spectrum.collimator_parts]
    handles += [Line2D([], [], color="0.4", lw=1.2, label="no backscatter"),
                Line2D([], [], color="0.4", lw=1.0, ls="--", label="backscatter")]
    ax.legend(handles=handles, ncol=4, fontsize=8.5, loc="lower left")

fig, ax = plt.subplots(figsize=(9.5, 4.2))
draw(ax, spectrum, 1.0, window, 800, "I-131 point in air · high energy collimator")

# %% [markdown]
# Colour is what the collimator did; a dashed line is the same kind of photon when it also scattered back from the
# glass. How much of the 364 keV window each cell holds:

# %%
print(f"{'':16s}" + "".join(f"{name:>14s}" for name in spectrum.collimator_parts))
for back in spectrum.backscatter_parts:
    print(f"{back:16s}" + "".join(f"{spectrum.in_window(window[0], 'total', name, back) / spectrum.in_window(window[0]):14.1%}"
                                  for name in spectrum.collimator_parts))

# %% [markdown]
# ## In a phantom: all three axes
#
# The same source in a hot sphere inside a cylinder of water. Now photons also scatter in the object, and all three
# axes are in use. `shares` gives each cell's share of a window's counts, `[object, collimator, backscatter, window]`.

# %%
phantom = phantoms.sphere_in_cylinder(sphere_radius_mm=20, sphere_activity=500, background_activity=50)
MBq = phantom.activity_MBq[0]
orbit = dict(angles_deg=[0.0], radii_mm=[200.0], phantom=phantom, pixel_mm=4.0, bins=128)
simulator = spectmc.Simulator(high_energy, ["I-131"], window, **orbit)
parts = simulator.project(histories_per_view=1e9, arf=False, components=True)
in_phantom = simulator.spectrum(histories_per_view=2e8, components=True)
simulator.close()

share = parts.shares()[:, :, :, 0]                                # [object, collimator, backscatter]
for b, back in enumerate(parts.backscatter_parts):
    print(f"{back:16s}" + "".join(f"{name:>14s}" for name in parts.collimator_parts) + f"{'all':>10s}")
    for i, row in enumerate(parts.patient_parts):
        print(f"  {row:14s}" + "".join(f"{v:14.1%}" for v in share[i, :, b]) + f"{share[i, :, b].sum():10.1%}")
print(f"{'all':16s}" + "".join(f"{v:14.1%}" for v in share.sum(axis=(0, 2))) + f"{share.sum():10.1%}")

# %%
fig, axes = plt.subplots(2, 4, figsize=(10.5, 5.4), constrained_layout=True)
for i, row in enumerate(parts.patient_parts):
    for j, name in enumerate(parts.collimator_parts):
        image = parts[row, name][0, 0] / MBq                      # backscatter or not, together
        axes[i, j].imshow(image.T, cmap="Greys", origin="lower", vmin=0, vmax=max(float(image.max()), 1e-12))
        axes[i, j].set_title(f"{row}, {name}\n{image.sum():.3f} cps/MBq", fontsize=9)
        axes[i, j].axis("off")

# %% [markdown]
# Each image has its own grey scale. Only the top left one, unscattered and geometric, is the image a simple model of
# the camera describes; the rest is what a scatter correction and a measured or simulated point spread function have
# to account for.
#
# The spectrum's object axis keeps the number of scatters. The photons that did not scatter in the phantom, and
# those that scattered once, each split by collimator and backscatter:

# %%
fig, axes = plt.subplots(2, 1, figsize=(9.5, 7.6), constrained_layout=True)
draw(axes[0], in_phantom, MBq, window, 800, "I-131 in the phantom · not scattered in it", patient="unscattered")
draw(axes[1], in_phantom, MBq, window, 800, "I-131 in the phantom · scattered once in it", patient="order 1")

# %% [markdown]
# ## Choosing a collimator
#
# The 4 × 2 camera cells of a photopeak window for four pairs of source and collimator, the last one a mismatch:
# I-131 on a medium energy collimator. Hatched is the part of each colour that backscattered.

# %%
cases = [("Tc-99m · low energy", low_energy, "Tc-99m", (129.96, 151.04)),
         ("Lu-177 208 keV · medium energy", medium_energy, "Lu-177", (187.6, 229.2)),
         ("I-131 · high energy", high_energy, "I-131", (327.6, 400.4)),
         ("I-131 · medium energy", medium_energy, "I-131", (327.6, 400.4))]
rows = {}
for label, cam, source, win in cases:
    simulator = spectmc.Simulator(cam, [source], [win], **orbit)
    c = simulator.project(histories_per_view=3e8, arf=False, components=True)
    simulator.close()
    rows[label] = (c.shares()[:, :, :, 0].sum(axis=0), float(c.total.sum()) / MBq)      # [collimator, backscatter]

fig, ax = plt.subplots(figsize=(9.5, 3.1))
for k, (label, (share, cps)) in enumerate(rows.items()):
    left = 0.0
    for j, name in enumerate(c.collimator_parts):
        for b in range(2):
            v = float(share[j, b])
            ax.barh(k, v, left=left, color=COLOURS[name], height=0.62, hatch="////" if b else None,
                    edgecolor="white", linewidth=0.0, alpha=0.6 if b else 1.0)
            left += v
        if share[j].sum() > 0.07:
            ax.text(left - share[j].sum() / 2, k, f"{share[j].sum():.0%}", ha="center", va="center", color="white",
                    fontsize=9)
    ax.text(1.01, k, f"{cps:.1f} cps/MBq", va="center", fontsize=9)
ax.set(yticks=range(len(rows)), yticklabels=list(rows), xlim=(0, 1), xlabel="share of the window's counts")
ax.invert_yaxis()
handles = [Patch(color=COLOURS[name], label=name) for name in c.collimator_parts]
handles.append(Patch(facecolor="0.6", hatch="////", edgecolor="white", linewidth=0.0, label="of which backscatter"))
ax.legend(handles=handles, ncol=5, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, 1.22))
for label, (share, cps) in rows.items():
    print(f"{label:32s} backscatter {share[:, 1].sum():5.1%} of the window's counts")

# %% [markdown]
# ## Where next
#
# - [The ARF](05_arf.ipynb) holds all of these cells added together, per photon energy and direction.
# - [The physics data](07_physics_data.ipynb): the cross sections of lead and the crystal that decide these shares.
