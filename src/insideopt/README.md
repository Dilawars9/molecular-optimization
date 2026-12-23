# insideopt

[Learning guide](../../LEARNING.md) · [Equation index](../../THEORY.md) · [Short examples](../../examples/) · [Tests](../../tests/)

Install locally from the repository root. The complete notebooks can also run independently on Colab.

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
python examples/water.py
python examples/h3.py
python -m unittest discover -s tests
```

| Import from `insideopt` | Selected functions | Chapters |
| --- | --- | --- |
| [engines](engines/__init__.py) | `electronic` for restricted Hartree–Fock, Cartesian bohr | 15–20 |
| [derivatives](derivatives/__init__.py) | `derivatives`, `difference_product` | 16, 20 |
| [coordinates](coordinates/__init__.py) | `primitive`, `internal`, `backtransform` | 09–14 |
| [hessians](hessians/__init__.py) | `springs`, `modes`, `spectrum`, `ritz` | 12, 20 |
| [optimizers](optimizers/__init__.py) | `minimize_geometry`, `truncated_cg`, `bfgs`, `descend` | 14, 20, 22, 31 |
| [transition_states](transition_states/__init__.py) | `rational`, `prfo`, `unstable` | 16 |
| [pathways](pathways/__init__.py) | `tangent`, `forces`, `redistribute` | 18–19 |
| [surrogates](surrogates/__init__.py) | `posterior`, `gp_search`, `features`, `fit_pes` | 21–22 |
| [water](water/__init__.py) | `fg`, `benchmark`, `costs`, `profile` | 23 |
| [excited](excited/__init__.py) | `excited`, `overlaps`, `total_gradient` | 24–25 |
| [intersections](intersections/__init__.py) | `h3`, `local`, `seam_search`, `crossing`, `constrained` | 26–30 |
| [conformers](conformers/__init__.py) | `dfe`, `moments`, `thermal`, `correlation`, `populations` | 31–33 |
| [visualization](visualization/__init__.py) | `draw` for HCN and `draw_triangle` for H₃ on a Matplotlib axis | 16, 26 |

These are selected teaching functions. Many assume a molecule, atom order, metric or electronic model. Check the linked chapter before changing an input. Electronic arrays generally use hartree and bohr. The water geometry builder accepts Å and degrees. The thermal and population routines use kcal/mol and kelvin.

To change an algorithm, edit the notebook definition indicated by its chapter comment. Re-execute the chapter and run `python tools/sync_library.py`. The script selects explicitly listed definitions without executing notebook cells. The `--check` option compares those functions with the importable package.
