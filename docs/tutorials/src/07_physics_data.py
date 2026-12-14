# %% [markdown]
# # The physics data: all of it, and how to use your own
#
# Everything a photon's fate is drawn from is in three small files inside the package, and `spectmc.physics` reads
# them. This tutorial plots every table, in the order a photon meets them, and then replaces some with your own.
#
# | File | Holds | Read with |
# |---|---|---|
# | `nuclides.json` | half-lives, decay branches and photon emissions of 18 nuclides | `spectmc.source`, `physics.nuclide` |
# | `elements.npz` | per element: attenuation coefficients of four processes, the form factor, the scattering function, K x-ray data | `physics.element` |
# | `materials.json` | per material: a density and the mass fractions of its elements | `physics.material` |
#
# Where each number comes from is in [Data sources](../reference/data.md). Only the last section uses the GPU.

# %% tags=["hide-input"]
import matplotlib.pyplot as plt
import numpy as np
import spectmc
from spectmc import phantoms, physics

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                     "axes.titlesize": 10.5, "legend.frameon": False})
BLUE, ORANGE, GREEN, PURPLE = "#257de0", "#f47230", "#00b894", "#a347e1"
PROCESS = {"photoelectric": BLUE, "compton": ORANGE, "coherent": GREEN, "pair": PURPLE}

# %% [markdown]
# ## 1. Emission: decay data
#
# A photon starts as one of its source's emission lines. `physics.nuclide` gives a nuclide's record as stored: the
# recommended data of the Decay Data Evaluation Project (DDEP), unmodified.

# %%
record = physics.nuclide("Lu-177")
print(f"half-life {record['half_life_s'] / 86400:.3f} days; decays: {record['branches']}; evaluation: {record['evaluation']}")
print("photons per decay:", ", ".join(f"{e:.1f} keV {y:.4f}" for e, y in record["photons"] if y > 0.002))

# %% [markdown]
# A **source** is what a simulator is given: a nuclide alone, or with the daughters that are in equilibrium with
# it. Its lines are its members' emissions at their activities, per decay of the first nuclide.

# %%
chain = spectmc.source("Ac-225 + daughters")
print(chain.describe())

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.3), gridspec_kw={"wspace": 0.25})
for ax, name, upto in zip(axes, ["Lu-177", "Ac-225 + daughters"], [340, 1650]):
    lines = spectmc.source(name).lines
    ax.vlines(lines.energy_keV, 1e-5, lines.yield_per_decay, color=BLUE, lw=1.3)
    ax.set(yscale="log", xlim=(0, upto), ylim=(1e-4, 1), xlabel="energy (keV)", ylabel="photons per decay", title=name)

# %% [markdown]
# ## 2. Elements: the attenuation coefficients
#
# Along its way a photon can be absorbed (photoelectric), scatter off an electron and lose energy (Compton), scatter
# off a whole atom and keep it (coherent, or Rayleigh), or above 1022 keV make an electron and a positron (pair
# production). The chance of each per gram of matter crossed is a mass attenuation coefficient, in cm²/g, tabulated
# per element from 10 to 2700 keV.

# %%
print("elements:", ", ".join(physics.elements()))
fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), gridspec_kw={"wspace": 0.28})
for ax, symbol in zip(axes, ["O", "I", "Pb"]):
    el = physics.element(symbol)
    for process, colour in PROCESS.items():
        ax.loglog(el.energy_keV, np.maximum(getattr(el, process), 1e-12), color=colour, lw=1.5, label=process)
    ax.set(xlim=(10, 2700), ylim=(1e-4, 2e2), xlabel="energy (keV)", title=f"{symbol} (Z = {el.Z})")
axes[0].set_ylabel("mass attenuation coefficient (cm²/g)")
axes[0].legend(fontsize=8.5);

# %% [markdown]
# The steps in iodine's and lead's photoelectric absorption are their K edges, at 33.2 and 88.0 keV: above the edge
# a photon can free a K-shell electron (lead's smaller steps near 15 keV are its L edges). The tables have a pair of
# energies on either side of every edge so that the step stays a step.
#
# ## 3. Materials: mixtures of elements
#
# A material is a density and mass fractions $w_i$. Its attenuation coefficients are its elements' added by mass
# fraction, put on the 0.5 keV grid the transport reads:
#
# $$\left(\frac{\mu}{\rho}\right)_\text{material}(E) = \sum_i w_i \left(\frac{\mu}{\rho}\right)_i(E)$$

# %%
print(f"{'material':13s} {'g/cm3':>8s}   composition by mass")
for name, m in physics.materials().items():
    print(f"{name:13s} {m['density_g_cm3']:8.4g}   " + ", ".join(f"{s} {f:.3g}" for s, f in m["mass_fractions"].items()))

# %%
water = physics.material("water")
by_hand = 0.111894 * physics.element("H").compton + 0.888106 * physics.element("O").compton     # H2O by mass
print("water's Compton coefficient at 140.5 keV:", f"{float(water.mu_mass(140.5, 'compton')):.5f} cm2/g;",
      "from its elements:", f"{float(np.interp(140.5, physics.element('H').energy_keV, by_hand)):.5f}")

energies = np.geomspace(20, 2700, 400)
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"wspace": 0.27})
for name, colour in zip(["water", "bone", "aluminium", "nai", "lead"], ["0.1", "0.55", GREEN, ORANGE, BLUE]):
    m = physics.material(name)
    axes[0].loglog(energies, m.mu_mass(energies), color=colour, lw=1.5, label=name)
    axes[1].loglog(energies, 10 / (m.density_g_cm3 * m.mu_mass(energies)), color=colour, lw=1.5, label=name)
axes[0].set(xlabel="energy (keV)", ylabel="μ/ρ (cm²/g)", title="mass attenuation coefficient")
axes[1].set(xlabel="energy (keV)", ylabel="mm", title="mean free path at the material's density")
axes[0].legend(fontsize=8.5);

# %% [markdown]
# Which of the four processes happens at a collision is drawn from their shares of the total. In water almost
# every collision at SPECT energies is a Compton scatter; in the crystal and the lead, absorption wins up to a few
# hundred keV, which is what makes one a detector and the other a collimator.

# %%
fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), gridspec_kw={"wspace": 0.2})
for ax, name in zip(axes, ["water", "nai", "lead"]):
    m = physics.material(name)
    shares = np.array([m.mu_mass(energies, k) for k in ("photo", "compton", "coherent", "pair")]) / m.mu_mass(energies)
    ax.stackplot(energies, shares, colors=list(PROCESS.values()), labels=list(PROCESS), alpha=0.9)
    ax.set(xscale="log", xlim=(20, 2700), ylim=(0, 1), xlabel="energy (keV)", title=name)
axes[0].set_ylabel("share of the collisions")
axes[0].legend(fontsize=8.5, loc="lower left", frameon=True);

# %% [markdown]
# ## 4. Where a scattered photon goes
#
# The direction after a scatter is drawn from an angular distribution, and two more tables shape it. Both are
# functions of the momentum transfer $x = \sin(\theta/2) / \lambda$, in 1/Å, for a scatter through the angle $\theta$ of a photon of
# wavelength $\lambda$.
#
# - **Compton**: the Klein–Nishina formula for a free electron, times the **incoherent scattering function** $S(x)$,
#   which goes to zero at small $x$: an electron bound in an atom cannot take a very small push.
# - **Coherent**: $(1 + \cos^2\theta) / 2$ times the squared **form factor** $F(x)^2$, which falls quickly with $x$: the atom
#   scatters as a whole only through small angles.
#
# $$\frac{d\sigma_\text{Compton}}{d\Omega} \propto \frac{1}{2}\left(\frac{E'}{E}\right)^{2}\left(\frac{E'}{E} + \frac{E}{E'} - \sin^2\theta\right) S(x) \qquad \frac{d\sigma_\text{coherent}}{d\Omega} \propto \frac{1 + \cos^2\theta}{2}\, F(x)^2$$
#
# where $E'$ is the photon's energy after a Compton scatter, fixed by the angle (the electron is taken to be at rest):
#
# $$E' = \frac{E}{1 + \dfrac{E}{m_e c^2}\,(1 - \cos\theta)}, \qquad m_e c^2 = 511\ \mathrm{keV}$$

# %%
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.4), gridspec_kw={"wspace": 0.27})
for symbol, colour in zip(["O", "I", "Pb"], [BLUE, ORANGE, "0.1"]):
    el = physics.element(symbol)
    axes[0].semilogx(el.x[1:], el.scattering_function[1:] / el.Z, color=colour, lw=1.5, label=symbol)
    axes[1].loglog(el.x[1:], (el.form_factor[1:] / el.Z) ** 2, color=colour, lw=1.5, label=symbol)
axes[0].set(xlim=(1e-2, 30), xlabel="x (1/Å)", ylabel="S(x) / Z", title="incoherent scattering function")
axes[1].set(xlim=(1e-2, 30), ylim=(1e-8, 2), xlabel="x (1/Å)", ylabel="(F(x) / Z)²", title="form factor, squared")
axes[0].legend(fontsize=8.5);

# %% [markdown]
# `physics.compton_angular_pdf` and `physics.coherent_angular_pdf` give the distributions the transport draws from,
# per steradian, for a material and a photon energy.

# %%
angle = np.linspace(0.05, 180, 720)
cosine = np.cos(np.deg2rad(angle))
fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), gridspec_kw={"wspace": 0.3})
for e, colour in zip([140.5, 364.5], [BLUE, ORANGE]):
    axes[0].plot(angle, physics.compton_angular_pdf("water", e, cosine), color=colour, lw=1.5, label=f"water, {e:.0f} keV")
    axes[0].plot(angle, physics.compton_angular_pdf("lead", e, cosine), color=colour, lw=1.2, ls="--", label=f"lead, {e:.0f} keV")
    axes[1].semilogy(angle, physics.coherent_angular_pdf("water", e, cosine), color=colour, lw=1.5, label=f"water, {e:.0f} keV")
    axes[1].semilogy(angle, physics.coherent_angular_pdf("lead", e, cosine), color=colour, lw=1.2, ls="--", label=f"lead, {e:.0f} keV")
    axes[2].plot(angle, physics.compton_energy(e, cosine), color=colour, lw=1.5, label=f"{e:.0f} keV")
axes[0].set(xlabel="scattering angle (degrees)", ylabel="probability per steradian", title="Compton")
axes[1].set(xlim=(0, 60), ylim=(1e-3, 3e2), xlabel="scattering angle (degrees)", title="coherent")
axes[2].set(xlabel="scattering angle (degrees)", ylabel="energy after the scatter (keV)", title="Compton: the energy left")
for ax in axes:
    ax.legend(fontsize=8)

# %% [markdown]
# In lead, the scattering function takes away the forward Compton scatters a free electron would allow. Coherent
# scatter is rare in water but strongly forward: a photon turned by two degrees still passes the collimator, with
# its full energy, which is why it matters more than its share suggests. A Compton-scattered photon's energy follows
# from its angle alone (the electron is taken to be at rest: there is no Doppler broadening).
#
# ## 5. X-rays after an absorption
#
# When an atom absorbs a photon above its K edge, it may answer with a K x-ray: lead's, at 73 to 85 keV, come out
# of every collimator, and iodine's can escape the crystal and take 28 keV of a deposit with them.

# %%
for name in ("lead", "nai", "tungsten"):
    for x in physics.material(name).xrays:
        print(f"{name:9s} {x.symbol:2s} K edge {x.k_edge_keV:6.2f} keV, fluorescence yield {x.omega_K:.3f}, "
              f"K-alpha {x.e_ka_keV:.1f} keV ({x.p_ka:.0%}), K-beta {x.e_kb_keV:.1f} keV")
energies_x = np.linspace(20, 400, 400)
fig, ax = plt.subplots(figsize=(7, 3.0))
for name, colour in zip(["lead", "nai"], [BLUE, ORANGE]):
    symbol = physics.material(name).xrays[0].symbol
    ax.plot(energies_x, [physics.xray_probabilities(name, e)[symbol] for e in energies_x], color=colour, lw=1.5, label=f"{name}: a {symbol} K x-ray")
ax.set(ylim=(0, 1), xlabel="energy of the absorbed photon (keV)", ylabel="probability", title="K x-ray after a photoabsorption")
ax.legend(fontsize=8.5);

# %% [markdown]
# K x-rays are simulated for elements whose K edge is above 10 keV; lighter elements' are absorbed where they
# are made.
#
# ## 6. The detector
#
# Two last numbers belong to the camera, not to a table: the energy resolution (any function, see
# [energy spectra](03_energy_spectra.ipynb)) and the intrinsic spatial resolution, a FWHM at 140 keV that scales as
# 1/√E. Each deposit's energy and position are blurred with them.
#
# ## 7. Your own data
#
# ### A material from elements
#
# Any composition of the library's elements is a material: `Material.from_elements(name, density, mass_fractions)`.
# `register` makes its name usable anywhere a material is named: a camera's crystal or collimator, a phantom's
# shapes, a patient's tissues.

# %%
polyethylene = physics.Material.from_elements("polyethylene", 0.94, {"H": 0.143716, "C": 0.856284})          # (C2H4)n
apatite = physics.Material.from_elements("hydroxyapatite", 3.16, {"Ca": 0.39895, "P": 0.18499, "O": 0.41406, "H": 0.00201})
for m in (polyethylene, apatite):
    physics.register(m)
    print(f"{m.name:15s} μ at 140.5 keV = {m.density_g_cm3 * float(m.mu_mass(140.5)):.4f} 1/cm")
print("polyethylene" in spectmc.materials())

# %% [markdown]
# ### A material from your own tables
#
# If you have attenuation coefficients from somewhere else (another compilation, a measurement, a vendor's
# material), `Material.from_tables` takes them at any energies. They are read in log-log between your points. The
# two angular tables can be given too; without them the scattering angles are those of a library material you name
# (`angles_like`, water by default).
#
# So that the result can be checked, the table here is a coarse one of water: eleven energies, three significant
# figures, as you might type it in from a compilation. Put yours in its place.

# %%
table_keV = np.array([10, 20, 30, 50, 80, 100, 150, 200, 300, 500, 1000.0])
three_figures = lambda v: np.array([float(f"{x:.3g}") for x in v])
table = {kind: three_figures(water.mu_mass(table_keV, kind)) for kind in ("photo", "compton", "coherent")}    # cm2/g
print("photoelectric:", table["photo"])
my_water = physics.Material.from_tables("my water", 1.0, table_keV, photoelectric=table["photo"],
                                        compton=table["compton"], coherent=table["coherent"])
check = np.array([113.0, 140.5, 208.4, 364.5])
print("energy (keV)       ", check)
print("the library's water", water.mu_mass(check).round(5))
print("my water           ", my_water.mu_mass(check).round(5))

# %% [markdown]
# ### A source from your own lines
#
# A source is a list of energies and photons per decay; `Source.from_lines` makes one, and a simulator takes it in
# place of a name.

# %%
only_140 = spectmc.Source.from_lines("Tc-99m, 140.5 keV only", energy_keV=[140.511], photons_per_decay=[0.885])
print(only_140.describe())

# %% [markdown]
# ### Check that the simulation uses them
#
# A narrow beam through a slab of thickness $L$ is attenuated by $e^{-(\mu/\rho)\,\rho\,L}$, so a simulated point source behind a
# cylinder of each material, counted without its scattered photons, must give back the material's own attenuation
# coefficient $\mu = (\mu/\rho)\,\rho$:
#
# $$\mu_\text{simulated} = -\frac{1}{L} \ln \frac{C_\text{behind the slab}}{C_\text{in air}}$$
#
# Tc-99m, 60 mm of material between the point and a low energy collimator (energy resolution
# $\mathrm{FWHM}(E) = 0.099 \times 140.5 \sqrt{E / 140.5}$ keV).

# %%
camera = spectmc.Camera(spectmc.Collimator(hole_diameter_mm=1.11, septal_thickness_mm=0.16, hole_length_mm=24.05),
                        crystal_mm=9.525, energy_resolution=lambda E: 0.099 * 140.5 * np.sqrt(E / 140.5), intrinsic_fwhm_mm=3.8)
physics.register(my_water)
length_mm = 60.0

def unscattered(material, density):
    slab = [phantoms.Cylinder(radius_mm=150, length_mm=length_mm, center_mm=(0, length_mm / 2 + 5, 0), axis="y",
                              density=density, material=material)] if material else []
    simulator = spectmc.Simulator(camera, [only_140], [(129.96, 151.04)], angles_deg=[0.0], radii_mm=[120.0],
                                  phantom=phantoms.point_sources([(0, 0, 0)], medium=slab), pixel_mm=4.0, bins=64)
    total, scattered = simulator.project(histories_per_view=2e8, arf=False, return_scatter=True)
    simulator.close()
    return float((total - scattered).sum())

air = unscattered(None, 0.0)
print(f"{'material':18s} {'μ from its table':>17s} {'μ from the simulation':>22s}   (1/cm at 140.5 keV)")
for name in ("water", "my water", "polyethylene", "bone", "hydroxyapatite"):
    m = physics.material(name)
    simulated = -np.log(unscattered(name, m.density_g_cm3) / air) / (length_mm / 10)
    print(f"{name:18s} {m.density_g_cm3 * float(m.mu_mass(140.511)):17.4f} {simulated:22.4f}")

# %% [markdown]
# A registered material lasts for the session. Registering one under a library name (`"water"`, `"nai"`, `"lead"`)
# replaces that material everywhere it is used, until `physics.unregister(name)`; the camera's ARF is then built
# again for the new data, because it is stored by what it was made from.

# %%
for name in ("polyethylene", "hydroxyapatite", "my water"):
    physics.unregister(name)
