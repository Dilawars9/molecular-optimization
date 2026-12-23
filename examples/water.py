"""Compare accepted and rejected steps using a water GP."""
from insideopt.surrogates import gp_search
from insideopt.water import fg, geometry, physical
import numpy as np

(q, e, g), data, trace = gp_search(fg, geometry(1.02, 113.))
print("Electronic calls", len(data), "rejected", sum(step[3] <= .1 for step in trace))
print("OH in angstrom and angle in degrees", physical(q))
assert np.linalg.norm(g) < 1e-5
