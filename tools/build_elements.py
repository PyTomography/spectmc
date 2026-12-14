"""Write ``src/spectmc/data/elements.npz``: the per-element photon interaction tables every material is built from.

A data tool, not part of the library: run once, when an element is added.

    .venv-data/Scripts/python tools/build_elements.py <path to a spectarf 0.1 checkout>

It runs the data generator of spectarf 0.1 (MIT licence, ``tools/gen_xs_stack.py``, which documents every step) for
the elements below, and keeps what the transport uses. That generator needs xraydb 4.5.8 and xraylib 4.2.1 (which the
library never imports) and NIST XCOM's per-element files, which are in ``tools/xcom`` (``MDATX3.<Z>`` and
``ATWTS.DAT``, unmodified, from https://physics.nist.gov/PhysRefData/Xcom/XCOM.tar.gz, 172 805 bytes, sha256
b2bdd0608bbece4809a337b7264c85b7997f608a1f8e2181ce5201421efcc0de).

Sources (``DATA.md``): Elam, Ravel & Sieber (2002) through xraydb to 350 keV; NIST XCOM 3.1 above, with pair
production; form factors of Hubbell et al. (1975) and EPDL97 anomalous scattering factors through xraylib;
incoherent scattering functions fitted per element so that Klein-Nishina x S reproduces Elam's incoherent
attenuation over 10 to 300 keV.

The first fourteen elements are those of spectmc 0.2's materials; none of the others has an absorption edge between
10 and 350 keV, so the energy grid, and with it the first fourteen elements' tables, are unchanged.
"""
import importlib.util
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "src" / "spectmc" / "data" / "elements.npz"
ELEMENTS = ["H", "B", "C", "N", "O", "Na", "Al", "Si", "K", "Ar", "I", "Cs", "W", "Pb",     # spectmc 0.2
            "Mg", "P", "S", "Cl", "Ca", "Fe", "Cu"]                                       # tissues, bone, copper
KEEP = ("energy_keV", "mu_photo", "mu_coherent", "mu_incoherent", "mu_pair", "atomic_number", "atomic_mass",
        "k_edge_keV", "k_fluorescence_yield", "k_jump_ratio", "k_line_keV", "k_line_intensity", "form_factor_q",
        "form_factor", "scatter_function")


def main(spectarf_root: Path) -> None:
    spec = importlib.util.spec_from_file_location("gen_xs_stack", spectarf_root / "tools" / "gen_xs_stack.py")
    gen = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = gen
    spec.loader.exec_module(gen)
    gen.ELEMENTS = list(ELEMENTS)
    gen.xcom._DATA_DIR = HERE / "xcom"
    with tempfile.TemporaryDirectory() as tmp:
        stack = Path(tmp) / "stack.npz"
        gen.main(asf=True, out=stack, asf_anchor="integral")
        with np.load(stack, allow_pickle=False) as z:
            data = {k: z[k] for k in KEEP}
            symbols, provenance = [str(s) for s in z["elements"]], str(z["provenance"])
    assert symbols == ELEMENTS
    np.savez_compressed(OUT, symbols=np.array(symbols), provenance=np.array(provenance + "; kept for spectmc by "
                                                                            "tools/build_elements.py"), **data)
    print(f"{OUT}: {len(symbols)} elements, {data['energy_keV'].size} energies, {OUT.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
