# Physics data in spectmc

Everything the transport needs is inside the package (`src/spectmc/data`). Nothing is read from another program's
files at run time.

## `elements.npz`: photon interaction data, per element

21 elements (`spectmc.physics.elements()`): H, B, C, N, O, Na, Mg, Al, Si, P, S, Cl, Ar, K, Ca, Fe, Cu, I, Cs, W, Pb.
Per element (`spectmc.physics.element`), on one energy grid from 10 to 2700 keV (log-spaced, with a pair of nodes
around every absorption edge and one at the pair-production threshold): mass attenuation coefficients of
photoelectric absorption, incoherent (Compton) scattering, coherent (Rayleigh) scattering and pair production; the
atomic form factor F(x) and the incoherent scattering function S(x) on 0 to 30 Å⁻¹; and, for elements with a K edge
above 10 keV, the K edge, jump ratio, fluorescence yield and the K-alpha and K-beta energies.

| Quantity | Source |
|---|---|
| Photoelectric, incoherent and coherent attenuation, 10 to 350 keV | Elam, Ravel & Sieber, *Radiat. Phys. Chem.* 63 (2002) 121 |
| The same and pair production, 350 to 2700 keV | NIST XCOM 3.1 (Berger, Hubbell, Seltzer, Chang, Coursey, Sukumar, Zucker, Olsen; NIST Standard Reference Database 8) |
| K edges, fluorescence yields, jump ratios, K lines | Elam et al. (2002) |
| Atomic form factors | Hubbell et al., *J. Phys. Chem. Ref. Data* 4 (1975) 471 (the tabulation EPDL97 carries), with EPDL97 anomalous scattering factors |
| Incoherent scattering functions | fitted per element so that Klein–Nishina × S reproduces the Elam incoherent cross section over 10 to 300 keV |

`tools/build_elements.py` wrote the file on 13 December 2026 by running the data generator of spectarf 0.1.0 (MIT
licence, `tools/gen_xs_stack.py`, which documents each step) for these elements, with xraydb 4.5.8, xraylib 4.2.1
and NIST XCOM's per-element files. Those files are in `tools/xcom` (`MDATX3.<Z>` and `ATWTS.DAT`, unmodified, from
https://physics.nist.gov/PhysRefData/Xcom/XCOM.tar.gz, 172 805 bytes, sha256
`b2bdd0608bbece4809a337b7264c85b7997f608a1f8e2181ce5201421efcc0de`). The first fourteen elements' tables are the
ones spectmc 0.2's materials were made from, value for value.

## `materials.json`: the materials

A material is a density and the mass fractions of its elements (`spectmc.physics.materials()`). Its tables are built
from its elements' when it is first used (`spectmc.physics.material`): attenuation coefficients add by mass fraction
and are put on a uniform 0.5 keV grid from 0 to 2700 keV (log-log interpolation; below 10 keV the 10 keV values,
which nothing reaches); the scattering function and the squared form factor add by atom fraction. Built this way,
the eight materials of spectmc 0.2 (which shipped as finished tables) are reproduced to 1 part in 10¹⁰.

| Material | g/cm³ | Composition | From |
|---|---|---|---|
| `water` | 1.000 | H₂O | |
| `air` | 0.0012 | C, N, O, Ar | NIST, "Air, Dry (near sea level)" |
| `aluminium`, `copper`, `lead`, `tungsten` | 2.6989, 8.96, 11.34, 19.25 | the element | |
| `nai`, `csi` | 3.667, 4.5 | stoichiometric (activators ignored) | |
| `pmt` | 1.4718 | B 4.0 %, O 54.0 %, Na 2.8 %, Al 1.2 %, Si 37.7 %, K 0.3 % | a borosilicate glass: the light guide and photomultipliers behind a crystal as one slab |
| `pmma` | 1.19 | C₅H₈O₂ | |
| `soft tissue`, `muscle`, `adipose`, `lung`, `bone` | 1.06, 1.05, 0.95, 1.05, 1.92 | H, C, N, O and Na, Mg, P, S, Cl, K, Ca as each has them | ICRU Report 44 (1989): Tissue, Soft; Muscle, Skeletal; Adipose Tissue; Lung Tissue; Bone, Cortical |

A patient given as a density is water of each voxel's density. `Patient.from_hu` gives every voxel a tissue and a
density from its Hounsfield unit by two tables, `spectmc.patient.HU_TISSUES` and `HU_DENSITY`: plain defaults
(air below −950 HU, lung to −120, adipose to −20, soft tissue to 120, bone above; density on straight lines through
0.0012 g/cm³ at −1000 HU, 1.0 at 0 and 1.92 at 1500), not a calibration of any scanner. Give your own.

Other compositions and other tables: `Material.from_elements`, `Material.from_tables`, then `physics.register`.

## `nuclides.json`: decay data

Per nuclide: its half-life, its decay branches (mode, daughter, fraction of decays) and its own photon emissions
(gamma rays and x-rays) at or above 10 keV, in photons per decay of that nuclide. 19 nuclides: Ac-225, At-217,
Bi-212, Bi-213, Fr-221, I-131, In-111, Lu-177, Pb-203, Pb-209, Pb-212, Po-212, Po-213, Rn-217, Tc-99, Tc-99m,
Tb-161, Tl-208, Tl-209. Daughters without a table (stable ones such as Bi-209, Pb-208 and Hf-177, or Ra-221, which DDEP has
not evaluated) end a chain.

The values are the recommended data of the Decay Data Evaluation Project (DDEP), published by Laboratoire National
Henri Becquerel (LNHB, CEA) through Nucléide-Lara (`http://www.lnhb.fr/nuclides/<Nuclide>.lara.txt`, retrieved
5 October 2026), unmodified. Each nuclide's record keeps its evaluation and the URL, retrieval time and SHA-256 of
its table. Cite the DDEP evaluation of a nuclide when its data are used.

Tb-161 is the exception: DDEP has no evaluation of it. Its photons are ENSDF's (C. W. Reich, Nuclear Data Sheets 112,
2497 (2011)) as NNDC's NuDat 3 gives them (retrieved 14 November 2026): the gamma rays, and the Dy K x-rays (45 to 53
keV). Its half-life is 6.953 d (Duran et al., Appl Radiat Isot 159, 109085 (2020)); ENSDF has 6.89 d.

`tools/export_nuclides.py` wrote the file once from the transcription of those tables that spectarf 0.1.0 (MIT
licence) carries, `data/ddep/ddep_lines.json`; it keeps each table's own rows only (Pb-212's table also lists Bi-212's
and Tl-208's emissions, which their own tables give).

A source's lines (`spectmc.source`) are its members' emissions at their activities, in photons per decay of its first
nuclide: transient equilibrium, the Bateman steady state of the first nuclide, branching included. For the seven
sources of spectmc 0.1 these are the lines it shipped, unchanged:

| Source | Members with photon lines | Photons per decay of the first nuclide |
|---|---|---|
| Lu-177 | Lu-177 | 0.2269 |
| Tc-99m | Tc-99m | 0.9625 |
| In-111 | In-111 | 2.6751 |
| I-131 | I-131 | 1.0559 |
| Pb-203 | Pb-203 | 2.0624 |
| Tb-161 (since 0.3.1) | Tb-161 | 0.7460 |
| Pb-212 + daughters | Pb-212, Bi-212, Tl-208 | 2.1296 |
| Ac-225 + daughters | Ac-225, Fr-221, At-217, Bi-213, Po-213, Tl-209 | 0.8687 |
| Ac-225 + daughters before Bi-213 | Ac-225, Fr-221, At-217 | 0.4755 |
| Bi-213 + daughters | Bi-213, Po-213, Tl-209 | 0.3950 |

Lines below a run's cut-off energy (two FWHM of the energy resolution under the lowest window) cannot reach a window
and are not simulated.
