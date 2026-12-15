"""What a source emits: a nuclide, alone or with its daughters, named in words.

A source is what one image shows. Its name says which nuclides it holds:

    "Lu-177"                             the nuclide alone
    "Ac-225 + daughters"                 the nuclide and every daughter in equilibrium with it
    "Ac-225 + daughters before Bi-213"   the same, stopping just before Bi-213: Ac-225, Fr-221, At-217, Rn-217
    "Bi-213 + daughters"                 Bi-213 and every daughter in equilibrium with it: Bi-213, Po-213, Tl-209

The image of a source is the activity of its first nuclide. Every other member decays where the first one does, with
the activity of transient equilibrium: the steady state a sample of the first nuclide alone reaches (the Bateman
solution, branching included). A daughter that lives as long as the first nuclide or longer never reaches that state
(Tc-99 below Tc-99m, Pb-209 below Bi-213): it ends the chain there, with whatever follows it.

``before X`` leaves out X and every nuclide that descends from X, so ``"A + daughters before X"`` and
``"X + daughters"`` share A's chain between them. A nuclide reached both through X and by another path belongs to the
second part only (Po-213, reached from At-217 through Rn-217 in 0.007 % of decays).

The data are DDEP's recommended values (Decay Data Evaluation Project, published by LNHB): half-lives, decay branches
and photon emissions per nuclide (``DATA.md``). DDEP has not evaluated Tb-161: its data are ENSDF's, through NuDat 3.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from ._engine.physics import Lines

__all__ = ["Source", "nuclides", "source", "sources"]

_DATA = Path(__file__).resolve().parent / "data" / "nuclides.json"
_NUCLIDE = r"[A-Z][a-z]?-\d+m?"
_FORM = re.compile(rf"^\s*(?P<first>{_NUCLIDE})\s*(?P<chain>\+\s*(?:all\s+)?daughters"
                   rf"(?:\s+before\s+(?P<before>{_NUCLIDE}))?)?\s*$")
_FORMS = ('"Lu-177" (the nuclide alone), "Ac-225 + daughters" (with its daughters), '
          '"Ac-225 + daughters before Bi-213" (its daughters up to, not including, Bi-213)')


@lru_cache(maxsize=1)
def _table() -> dict:
    return json.loads(_DATA.read_text(encoding="utf-8"))


def nuclides() -> list[str]:
    """The nuclides with decay data, e.g. ``'Lu-177'``."""
    return sorted(_table()["nuclides"])


def nuclide_record(name: str) -> dict:
    """One nuclide's decay data as stored: half-life (s), decay branches [[mode, daughter, fraction], ...], photons
    [[keV, photons per decay], ...] at or above 10 keV, the evaluation and where its table came from."""
    data = _table()["nuclides"]
    if name not in data:
        raise KeyError(f"no decay data for {name!r}; there are {', '.join(sorted(data))}")
    return dict(data[name])


@dataclass(frozen=True)
class Source:
    """What one image shows: a nuclide, alone or with its daughters (``spectmc.source``).

    Attributes:
        name: as written, e.g. ``"Ac-225 + daughters before Bi-213"``.
        first: the nuclide whose activity the image is.
        activity: {member: its activity per unit activity of ``first``}, ``first`` first, then down the chain.
        left_out: {nuclide: why it is not a member}, for the daughters met on the way.
        lines: the photons of every member at their activities, by energy, per decay of ``first``.
    """

    name: str
    first: str
    activity: dict = field(repr=False)
    left_out: dict = field(repr=False)
    lines: Lines = field(repr=False)

    @classmethod
    def from_lines(cls, name: str, energy_keV, photons_per_decay) -> "Source":
        """A source from your own emission lines: ``Source.from_lines("Tc-99m, 140 keV only", [140.511], [0.885])``.
        Give it to a simulator in place of a name."""
        e, y = np.atleast_1d(np.asarray(energy_keV, float)), np.atleast_1d(np.asarray(photons_per_decay, float))
        if e.shape != y.shape or e.size == 0 or np.any(e <= 0) or np.any(y < 0) or not y.sum() > 0:
            raise ValueError("one energy (keV) and one yield (photons per decay) per line")
        order = np.argsort(e, kind="stable")
        return cls(name=str(name), first=str(name), activity={str(name): 1.0}, left_out={},
                   lines=Lines(e[order], y[order]))

    @property
    def members(self) -> tuple[str, ...]:
        return tuple(self.activity)

    @property
    def photons_per_decay(self) -> float:
        return float(self.lines.total)

    def describe(self) -> str:
        """One line per member (its activity and photons per decay of ``first``), then what was left out and why."""
        data = _table()["nuclides"]
        if self.first not in data:  # made from lines
            return f"{self.name}: {self.photons_per_decay:.4g} photons per decay in {self.lines.energy_keV.size} lines"
        rows = []
        for m, a in self.activity.items():
            p = sum(y for _, y in data[m]["photons"]) * a
            rows.append(f"  {m:8s} activity {a:.6g} x {self.first}, {p:.4g} photons per {self.first} decay")
        rows += [f"  {n:8s} left out: {why}" for n, why in self.left_out.items()]
        return "\n".join([f"{self.name}: {self.photons_per_decay:.4g} photons per decay of {self.first}", *rows])


def _descendants(start: str, data: dict) -> set[str]:
    out, todo = set(), [start]
    while todo:
        for _, daughter, fraction in data.get(todo.pop(), {}).get("branches", []):
            if fraction > 0 and daughter not in out:
                out.add(daughter)
                todo.append(daughter)
    return out


def _chain(first: str, before: str | None, data: dict, ends: dict) -> tuple[dict, dict]:
    """Members with their transient-equilibrium activities, and the daughters left out."""
    cut = {before} | _descendants(before, data) if before else set()
    lam = {n: math.log(2.0) / v["half_life_s"] for n, v in data.items()}
    # every nuclide reachable from the first, by in-chain edges
    edges, todo, seen = [], [first], {first}
    while todo:
        parent = todo.pop()
        for _, daughter, fraction in data.get(parent, {}).get("branches", []):
            if fraction <= 0:
                continue
            edges.append((parent, daughter, float(fraction)))
            if daughter not in seen:
                seen.add(daughter)
                todo.append(daughter)
    parents = {n: [(p, b) for p, d, b in edges if d == n] for n in seen}
    # topological order, the first nuclide first
    order, placed, rest = [first], {first}, [n for n in seen if n != first]
    while rest:
        ready = sorted(n for n in rest if all(p in placed for p, _ in parents[n]))
        if not ready:
            raise ValueError(f"the decay data of {first} have a cycle")
        order += ready
        placed |= set(ready)
        rest = [n for n in rest if n not in placed]
    activity, left_out = {first: 1.0}, {}
    for n in order[1:]:
        if n in cut:
            if n == before:
                left_out[n] = f"the source stops before {before}"
            continue
        if n not in data:
            left_out[n] = ends.get(n, "no decay data")
            continue
        blocked = [p for p, _ in parents[n] if p not in activity and p not in cut]
        if blocked:
            left_out[n] = f"descends from {', '.join(blocked)}, which is not in equilibrium"
            continue
        if lam[n] <= lam[first]:
            half = data[n]["half_life_s"]
            left_out[n] = (f"half-life {_duration(half)} is not shorter than {first}'s "
                           f"{_duration(data[first]['half_life_s'])}: no equilibrium")
            continue
        fed = sum(b * activity[p] for p, b in parents[n] if p in activity)
        if fed > 0:
            activity[n] = lam[n] / (lam[n] - lam[first]) * fed
    return activity, left_out


def _duration(seconds: float) -> str:
    for unit, s in (("y", 365.25 * 86400), ("d", 86400), ("h", 3600), ("min", 60), ("s", 1), ("ms", 1e-3),
                    ("us", 1e-6)):
        if seconds >= s:
            return f"{seconds / s:.4g} {unit}"
    return f"{seconds:.3g} s"


@lru_cache(maxsize=None)
def _source(first: str, chain: bool, before: str | None) -> Source:
    table = _table()
    data, ends = table["nuclides"], table.get("chain_ends", {})
    if first not in data:
        raise KeyError(f"no decay data for {first}; the library has {sorted(data)}")
    if before is not None and before not in _descendants(first, data):
        raise ValueError(f"{before} is not a daughter of {first}, so a source cannot stop before it")
    if chain:
        activity, left_out = _chain(first, before, data, ends)
        name = f"{first} + daughters" + (f" before {before}" if before else "")
    else:
        activity, left_out, name = {first: 1.0}, {}, first
    e, y = [], []
    for member, a in activity.items():
        for energy, per_decay in data[member]["photons"]:
            e.append(energy)
            y.append(per_decay * a)
    e, y = np.asarray(e, np.float64), np.asarray(y, np.float64)
    keep = y > 0
    order = np.argsort(e[keep], kind="stable")
    return Source(name, first, activity, left_out, Lines(e[keep][order], y[keep][order]))


def source(name: str | Source) -> Source:
    """The source a name stands for, e.g. ``source("Ac-225 + daughters before Bi-213")`` (module docstring)."""
    if isinstance(name, Source):
        return name
    m = _FORM.match(str(name))
    if m is None:
        raise ValueError(f"cannot read the source {name!r}; write it as {_FORMS}")
    return _source(m["first"], bool(m["chain"]), m["before"])


def sources(names) -> list[Source]:
    """Several sources, one per image: a list of names (a single name is refused, so that the shapes are never in
    doubt)."""
    if isinstance(names, (str, Source)):
        raise TypeError(f"sources is a list, one name per image: [{str(names)!r}]")
    out = [source(n) for n in names]
    if not out:
        raise ValueError("no source given")
    if len({s.name for s in out}) != len(out):
        raise ValueError("a source is listed twice")
    return out
