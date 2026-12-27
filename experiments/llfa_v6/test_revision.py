"""Algebraic stress tests independent of the manuscript's benchmark results."""
import unittest
import numpy as np
from verify import K,top,graph,factors,solve
from certificates import bracket,excess
from validation import grad,objective,budgets,post
from scipy.linalg import subspace_angles


class RevisionTests(unittest.TestCase):
    def test_strict_local_energy(self):
        rng=np.random.default_rng(546)
        for r in range(1,6):
            for _ in range(30):
                X,A=rng.normal(size=(10,4)),rng.normal(size=(6,4))
                Y=np.vstack([X,A])
                L,U=top(K(Y,Y,1.7),r+1)
                a,V=top(K(A,A,1.7),r)
                D=U[:,:r]*np.sqrt(L[:r])
                J=K(Y,A,1.7)@(V/np.sqrt(a))
                g=np.sum(D[:len(X)]**2)-np.sum(J[:len(X)]**2)
                gap=np.sum(a)-np.sum(D[len(X):]**2)
                mis=1-np.sum((U[:,0]@J)**2)/L[0]
                self.assertGreater(g,0.)
                self.assertGreater(gap,-1.e-10)
                self.assertGreaterEqual(g+1.e-10,gap+(L[0]-L[r])*mis)

    def test_bracket_singular_and_full(self):
        rng=np.random.default_rng(558)
        for n in (8,19,33):
            for m in (2,n):
                for _ in range(20):
                    A=rng.normal(size=(n,m))
                    F=rng.normal(size=(n,3))
                    W=A@A.T
                    target=excess(F@F.T-W)
                    old=0.,np.inf
                    for lo,hi in bracket(F,W):
                        self.assertTrue(old[0]<=lo<=target+1.e-8)
                        self.assertTrue(target-1.e-8<=hi<=old[1])
                        old=lo,hi

    def test_fed_gradient(self):
        rng=np.random.default_rng(592)
        for _ in range(16):
            X,Z,C=rng.normal(size=(8,5)),rng.normal(size=(4,5)),rng.normal(size=(4,8))
            T=rng.normal(size=Z.shape)
            h=1.e-5
            got=(objective(Z+h*T,X,C,2)-objective(Z-h*T,X,C,2))/(2*h)
            self.assertAlmostEqual(got,np.sum(T*grad(Z,X,C,2)),places=7)

    def test_phase_threshold(self):
        A=np.array([[.75,0.,0.],[-.75,0.,0.]])
        for sigma in (.6,1.,1.5,2.):
            q=np.exp(-.5/sigma**2)
            h=q**2.25
            t=q*q+(q-1)/2
            self.assertLess(t,h)
            for u in np.linspace(-1,.975,80):
                xs=[A+[0,1,0],A+[0,u,np.sqrt(1-u*u)]]
                X=np.vstack(xs)
                W=K(X,X,sigma)
                F,_,Z,*_=factors(xs,A,sigma,2)
                c=np.exp(-(1-u)/sigma**2)
                gain=4*((1+q)/2-q*q)
                diff=np.linalg.norm(F@F.T-W,'nuc')-np.linalg.norm(Z@Z.T-W,'nuc')
                self.assertAlmostEqual(diff,4*max(q-c,0)-gain,places=10)
                self.assertEqual(diff>0,c<t)
                if abs(c-h)>1.e-9:
                    v=top(graph(W),2)[1]
                    theta=subspace_angles(v,solve(F,2)[0])[0]
                    self.assertAlmostEqual(np.sin(theta),float(c<h),places=8)

    def test_budget_and_truncation(self):
        for n,d,k in [(172,13,3),(565,30,2),(1777,64,10),(144,4,3)]:
            c=budgets(n,d,k,5,2*k)
            self.assertLessEqual(max(c['post_slots'],c['dml_slots']),c['cap'])
            self.assertLessEqual(c['c'],n//5)
        rng=np.random.default_rng(992)
        xs=[rng.normal(size=(23,6)) for _ in range(5)]
        A=rng.normal(size=(8,6))
        Z=factors(xs,A,2.,4)[2]
        T=post(xs,A,2.,4)
        L,V=top(Z@Z.T,4)
        np.testing.assert_allclose(T@T.T,(V*L)@V.T,atol=1.e-10)


if __name__ == '__main__':
    unittest.main()
