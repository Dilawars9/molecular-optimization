"""Copy selected notebook definitions verbatim, without running notebook cells."""
import argparse
import ast
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "insideopt"
# Each entry lists explicit imports, then a chapter number and top-level names.
# Importing the library never runs the demonstrations or installs packages.
MODULES = {
    "engines": ("from pyscf import gto, scf", {16: "electronic"}),
    "derivatives": ("", {20: "derivatives difference_product"}),
    "coordinates": ("from pyscf.data.nist import BOHR",
                    {14: "peroxide chain unit primitive internal difference inverse backtransform"}),
    "hessians": ("from scipy import constants as const\nfrom insideopt.coordinates import chain",
                 {14: "springs", 20: "complement modes spectrum ritz"}),
    "optimizers": ("""from insideopt.engines import electronic
from insideopt.coordinates import chain internal inverse difference backtransform
from insideopt.hessians import springs""".replace("chain internal inverse difference", "chain, internal, inverse, difference,").replace("import chain,", "import chain,"),
                   {14: "minimize_geometry", 20: "truncated_cg", 22: "bfgs", 31: "descend"}),
    "transition_states": ("""from insideopt.engines import electronic
from insideopt.derivatives import derivatives
from insideopt.hessians import modes, spectrum""", {16: "rational prfo slope unstable"}),
    "pathways": ("", {18: "spacing tangent forces", 19: "redistribute normal_error"}),
    "intersections": ("""from functools import lru_cache
from itertools import combinations
from pyscf import gto, ao2mo, fci, scf""",
                      {26: "lowdin triangle h3 link basis local jacobian", 27: "seam_search",
                       28: "loop_sign transported", 29: "methylene spin_energies levels gap crossing",
                       30: "fields constrained"}),
    "visualization": ("from pyscf.data.nist import BOHR\nfrom insideopt.intersections import triangle\nink, sea, rust = \"#172f49\", \"#007f7b\", \"#c34431\"",
                      {16: "draw", 26: "draw_triangle"}),
    "surrogates": ("from itertools import product",
                   {21: "block posterior gp_search", 22: "features fit_pes"}),
    "water": ("""from pyscf import gto, scf
from pyscf.data.nist import BOHR
from insideopt.surrogates import gp_search
from insideopt.optimizers import bfgs""",
              {23: "P geometry physical solve water fg training_set learned_metric starts methods benchmark costs profile"}),
    "excited": ("""from pyscf import gto, tdscf
from pyscf.data.nist import BOHR
from insideopt.engines import electronic""",
                {24: "formal excited transition overlaps total_gradient", 25: "surface pyramid"}),
    "conformers": ("""from scipy import constants as const
from pyscf import ao2mo
from pyscf.data.nist import BOHR
from insideopt.engines import electronic""",
                   {31: "dfe torsion field_dfe wrap circular_minima", 32: "R moments thermal",
                    33: "correlation populations fraction"}),
}


def definitions(chapter, names):
    path = next((ROOT / "notebooks").glob(f"{chapter:02d}-*.ipynb"))
    cells = nbformat.read(path, as_version=4).cells
    requested = names.split()
    for cell in cells:
        if cell.cell_type != "code":
            continue
        for node in ast.parse(cell.source).body:
            if isinstance(node, ast.FunctionDef):
                key = node.name
            elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                key = node.targets[0].id
            else:
                continue
            if key in requested:
                start = min([node.lineno]+[d.lineno for d in getattr(node, "decorator_list", [])])
                lines = cell.source.splitlines()[start-1:node.end_lineno]
                yield "\n".join(lines)
                requested.remove(key)
    if requested:
        raise ValueError((path.name, requested))


def sync(check):
    for name,(imports,sources) in MODULES.items():
        path = SRC / name / "__init__.py"
        parts = ['"""Notebook implementations. Regenerate with tools/sync_library.py."""',
                 ("import numpy as np\n"+imports).strip()]
        for number,names in sources.items():
            parts.append(f"# Chapter {number:02d}")
            parts.extend(definitions(number,names))
        content = "\n\n".join(parts)+"\n"
        compile(content, str(path), "exec")
        if check:
            if path.read_text() != content:
                raise ValueError(f"Notebook definitions changed for {name}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        print(name, sum(len(x.split()) for x in sources.values()), "definitions")


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--check", action="store_true")
    sync(args.parse_args().check)
