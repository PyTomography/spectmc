"""Run the tutorials and write them as notebooks with their outputs.

    python docs/run_tutorials.py                 # every docs/tutorials/src/*.py
    python docs/run_tutorials.py 03 05           # those whose file names start so
    python docs/run_tutorials.py --text          # only bring the notebooks' text up to date (no GPU): refused for a
                                                 # tutorial whose code has changed since it was run

A tutorial is a Python script in the "percent" form (``# %%`` starts a code cell, ``# %% [markdown]`` a text cell
whose lines are comments), so it runs as a script as it is: ``python docs/tutorials/src/03_energy_spectra.py``.
Each is run in a fresh kernel, one at a time (they use the GPU), and written to docs/tutorials/<name>.ipynb.
"""
import re
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
SRC, OUT = HERE / "tutorials" / "src", HERE / "tutorials"


def cells(text: str) -> list:
    out, kind, tags, lines = [], None, [], []

    def flush():
        body = "\n".join(lines).strip("\n")
        if kind is None or not body:
            return
        if kind == "markdown":
            body = "\n".join(re.sub(r"^# ?", "", ln) for ln in body.splitlines())
            out.append(nbformat.v4.new_markdown_cell(body))
        else:
            cell = nbformat.v4.new_code_cell(body)
            if tags:
                cell.metadata["tags"] = list(tags)
            out.append(cell)

    for line in text.splitlines():
        m = re.match(r"^# %%(.*)$", line)
        if m:
            flush()
            rest = m.group(1)
            kind = "markdown" if "[markdown]" in rest else "code"
            tags = re.findall(r'"([^"]+)"', rest.split("tags=")[1]) if "tags=" in rest else []
            lines = []
        elif kind is not None:
            lines.append(line)
    flush()
    return out


def run(path: Path) -> float:
    nb = nbformat.v4.new_notebook(cells=cells(path.read_text(encoding="utf-8")))
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    t0 = time.perf_counter()
    NotebookClient(nb, timeout=7200, kernel_name="python3", resources={"metadata": {"path": str(SRC)}}).execute()
    seconds = time.perf_counter() - t0
    for i, cell in enumerate(nb.cells):              # ids that do not change from run to run
        cell["id"] = f"cell-{i}"
    nbformat.write(nbformat.from_dict(nb), OUT / f"{path.stem}.ipynb", version=4)
    return seconds


def text_only(path: Path) -> str:
    """Replace the text cells of a run notebook by the script's, keeping the code cells and their outputs."""
    target = OUT / f"{path.stem}.ipynb"
    if not target.is_file():
        return "not run yet"
    old, new = nbformat.read(target, as_version=4), cells(path.read_text(encoding="utf-8"))
    code = lambda cs: [c.source for c in cs if c.cell_type == "code"]
    if code(old.cells) != code(new):
        return "its code changed: run it"
    ran = iter(c for c in old.cells if c.cell_type == "code")
    old.cells = [next(ran) if c.cell_type == "code" else c for c in new]
    for i, cell in enumerate(old.cells):
        cell["id"] = f"cell-{i}"
    nbformat.write(old, target, version=4)
    return "text up to date"


if __name__ == "__main__":
    wanted = [a for a in sys.argv[1:] if not a.startswith("--")]
    for script in sorted(SRC.glob("[0-9]*.py")):
        if wanted and not any(script.name.startswith(w) for w in wanted):
            continue
        if "--text" in sys.argv:
            print(f"{script.name}: {text_only(script)}")
            continue
        print(f"{script.name} ...", flush=True)
        print(f"   {run(script):.0f} s", flush=True)
