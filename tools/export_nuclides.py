"""Writes ``src/spectmc/data/nuclides.json`` from a transcription of DDEP's Nucleide-Lara tables.

    python tools/export_nuclides.py <ddep_lines.json>

The input is ``data/ddep/ddep_lines.json`` of spectarf 0.1.0 (MIT licence): LNHB's values, unmodified, with each
table's URL, retrieval time and SHA-256. Kept per nuclide: its half-life, its decay branches and its own photon
emissions (gamma rays and x-rays) at or above 10 keV, the lowest energy the transport follows, in photons per decay.
A table can also list its daughters' emissions (Pb-212's lists Bi-212's and Tl-208's): those rows are skipped, since
each daughter's own table gives them. Nuclides without a table (stable ones, or ones DDEP has not evaluated) are listed
as ends of chains. Run once; the output is committed with the library. Tb-161, which DDEP has not evaluated,
was added to it by hand (``DATA.md``): running this again drops it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "src" / "spectmc" / "data" / "nuclides.json"
MIN_KEV = 10.0


def main(path: str) -> None:
    ddep = json.loads(Path(path).read_text(encoding="utf-8"))
    columns = ddep["emission_columns"]
    energy, intensity, kind, emitter = (columns.index(c) for c in ("energy_keV", "intensity_pct", "type", "emitter"))
    nuclides, ends = {}, {}
    for name, entry in sorted(ddep["nuclides"].items()):
        record = entry.get("record")
        if entry.get("status") != "ok" or not record:
            ends[name] = "no DDEP table (stable, or not evaluated)"
            continue
        photons = [[float(e[energy]), float(e[intensity]) / 100.0] for e in record["emissions"]
                   if e[intensity] is not None and e[emitter] == name and float(e[energy]) >= MIN_KEV
                   and (e[kind] == "g" or str(e[kind]).startswith("X"))]
        nuclides[name] = {
            "half_life_s": float(record["half_life_s"]),
            "branches": [[mode, daughter, float(fraction)] for mode, daughter, fraction in record["branches"]],
            "photons": sorted(photons),
            "evaluation": record["reference"],
            "table": {k: entry[k] for k in ("url", "retrieved_utc", "last_modified", "sha256")},
        }
    out = {
        "format": 2,
        "source": ddep["source"],
        "terms": ddep["terms"],
        "content": "Per nuclide: half-life (s), decay branches [mode, daughter, fraction of decays], photon emissions "
                   "[keV, photons per decay of that nuclide] (gamma rays and x-rays).",
        "nuclides": nuclides,
        "chain_ends": ends,
    }
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"{len(nuclides)} nuclides, {len(ends)} chain ends -> {OUT}")


if __name__ == "__main__":
    main(sys.argv[1])
