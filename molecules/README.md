# Molecular structures

XYZ coordinates use **angstrom**. All files are neutral. Keep atom order when comparing structures or supplying a band. The package's Cartesian electronic engine expects bohr. Divide these coordinates by `pyscf.data.nist.BOHR` first.

| Structures | Electronic model | Source |
| --- | --- | --- |
| [Peroxide](minima/peroxide.xyz) | RHF/6-31G(d) minimum | [14](../chapters/molecular-optimization/14-geometry-optimizer.md) |
| [HCN](reactions/hcn.xyz) · [Saddle](reactions/hcn-saddle.xyz) · [HNC](reactions/hnc.xyz) | RHF/6-31G(d), H C N order, individual frames | [16](../chapters/transition-states/16-rational-function.md) and [17](../chapters/transition-states/17-intrinsic-reaction-coordinate.md) |
| [Formaldehyde](excited_states/formaldehyde-start.xyz) | First excited singlet CIS/6-31G(d) starting guess | [25](../chapters/excited-states/25-excited-minimum.md) |
| [H₃](excited_states/h3-seam.xyz) | FCI/STO-3G doublet intersection | [27](../chapters/excited-states/27-conical-intersection.md) |
| [Methylene](excited_states/methylene-crossing.xyz) | FCI/STO-3G singlet and triplet crossing | [30](../chapters/excited-states/30-minimum-energy-crossing.md) |
| [Gauche](minima/difluoroethane-gauche.xyz) · [Anti](minima/difluoroethane-anti.xyz) | RHF/STO-3G minima with positive harmonic modes | [32](../chapters/conformers/32-thermochemistry.md) |

[Learning guide](../LEARNING.md) · [Theory](../THEORY.md)
