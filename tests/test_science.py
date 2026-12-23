"""Small numerical checks, including independent electronic calculations."""
import csv
import unittest
from pathlib import Path
import numpy as np
from pyscf.data.nist import BOHR
from insideopt import coordinates as co, hessians as he, pathways as pa, intersections as ci
from insideopt import derivatives, engines, surrogates, transition_states, conformers, excited
from insideopt import optimizers, water

ROOT = Path(__file__).resolve().parents[1]


def xyz(name):
    path = ROOT / "molecules" / (name+".xyz")
    return np.loadtxt(path, skiprows=2, usecols=(1, 2, 3))/BOHR


class Science(unittest.TestCase):
    def test_coordinates(self):
        x = co.peroxide()
        y,B = co.internal(x)
        h = 1e-5
        v = np.sin(np.arange(x.size)).reshape(x.shape)
        fd = co.difference(co.internal(x+h*v)[0],co.internal(x-h*v)[0])/(2*h)
        np.testing.assert_allclose(B@v.ravel(),fd,atol=1e-8)
        y[-1] += .2
        z,_,ok = co.backtransform(x,y)
        self.assertTrue(ok)
        np.testing.assert_allclose(co.internal(z)[0],y,atol=1e-9)

    def test_saddle(self):
        x = xyz("reactions/hcn-saddle")
        mf = engines.electronic(x)
        g,H = derivatives.derivatives(mf)
        self.assertLess(np.linalg.norm(g),1e-6)
        d,_ = he.modes(x,H,np.ones(3))
        self.assertEqual((d<0).sum(),1)
        f = np.array([.1,.04])
        s = transition_states.rational(d[1:],f,False)
        np.testing.assert_allclose((d[1:]-f@s)*s+f,0,atol=1e-10)

    def test_product(self):
        H = np.array([[3.,1.],[1.,2.]])
        v = np.array([2.,-1.])
        hv = derivatives.difference_product(lambda x:H@x,np.ones(2),v,1e-4)
        np.testing.assert_allclose(hv,H@v)
        self.assertAlmostEqual(he.ritz(lambda x:H@x,v,2)[-1][0],np.linalg.eigvalsh(H)[0])
        p,_,_ = optimizers.truncated_cg(lambda x:H@x,v,5.)
        np.testing.assert_allclose(H@p,-v)

    def test_climbing_reflection(self):
        X = np.array([[0.,0.],[1.,0.],[2.,0.]])
        e = np.array([0.,2.,1.])
        g = np.array([[0.,0.],[2.,3.],[0.,0.]])
        np.testing.assert_allclose(pa.forces(X,e,g,1)[1],[2.,-3.])
        np.testing.assert_allclose(pa.redistribute(X),X)

    def test_surrogates(self):
        q = water.geometry(1.,100.)
        x = (water.P@q).reshape(3,3)
        phi,J = surrogates.features(x)
        np.testing.assert_allclose(surrogates.features(x[[0,2,1]])[0],phi)
        np.testing.assert_allclose(J.reshape(len(phi),3,3).sum(axis=1),0,atol=1e-12)
        f = surrogates.posterior([(q,-10.,np.ones(2))])
        np.testing.assert_allclose(f(q)[1],np.ones(2),atol=1e-8)

    def test_h3(self):
        q = np.full(3,2.45)
        ref = ci.h3(q)
        J = ci.jacobian(lambda z:ci.local(z,ref),q)
        self.assertEqual(np.linalg.matrix_rank(J[1:]),2)
        self.assertLess(np.linalg.norm(J[1:]@ci.basis[0]),1e-5)
        run = ci.seam_search(np.array([2.31,2.11,2.2]),ref)
        np.testing.assert_allclose(run[-1][0],2.69872,atol=1e-4)

    def test_methylene(self):
        q = np.array([2.25903586,2.25903586,1.51871123])
        self.assertLess(abs(ci.gap(q)),1e-6)

    def test_excited(self):
        x = xyz("excited_states/formaldehyde-start")
        t = excited.excited(x,2)
        np.testing.assert_allclose(excited.overlaps(t,t),np.eye(2),atol=1e-9)

    def test_conformers(self):
        g = xyz("minima/difluoroethane-gauche")
        self.assertAlmostEqual(conformers.torsion(g),70.75,places=1)
        p = conformers.populations([0.,0.],[2,1],298.)
        self.assertAlmostEqual(p[0],2/3)
        with self.assertRaises(ValueError):
            conformers.thermal(np.array([-1.]),np.ones(3),298.)

    def test_benchmark(self):
        with (ROOT/"benchmarks/water.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows),18)
        self.assertTrue(all(int(r["success"])==1 for r in rows))
        self.assertEqual([sum(int(r["calls"]) for r in rows if r["method"]==m)
                          for m in water.methods],[58,41,39])
        p = water.profile(np.array([[4.,8.],[np.inf,np.inf]]),[1.,2.])
        np.testing.assert_allclose(p,[[.5,0.],[.5,.5]])


if __name__ == "__main__":
    unittest.main()
