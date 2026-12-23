"""Optimize the H3 seam and compare the stored reference in angstrom."""
from pathlib import Path
import numpy as np
from pyscf.data.nist import BOHR
from insideopt.intersections import h3, seam_search, triangle

ref = h3(np.full(3, 2.45))
log = seam_search(np.array([2.31, 2.11, 2.20]), ref)
q, energy, gap, slope, curvature = log[-1]
reference = Path(__file__).resolve().parents[1]/"molecules/excited_states/h3-seam.xyz"
np.testing.assert_allclose(triangle(q)*BOHR, np.loadtxt(reference, skiprows=2, usecols=(1,2,3)), atol=1e-5)
print("Side lengths in bohr", q)
print("Gap, tangent slope, curvature", gap, slope, curvature)
