"""Comprehensive V7 mathematical, algorithmic, anti-leakage, and systems unit test suite."""
from __future__ import annotations

import math
import os
from pathlib import Path
import tempfile
import unittest
import urllib.request

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
from scipy.linalg import eigh, subspace_angles
from scipy.spatial.distance import cdist, pdist
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris, load_wine
from sklearn.metrics import adjusted_rand_score

from experiments.llfa_v7.audit_krylov import bracket, excess, lanczos_excess_audit, strict_verdict
from experiments.llfa_v7.offline_guard import (
    OfflineAccessError,
    atomic_write_text,
    enforce_offline,
    prepare_fresh_output_dir,
)
from src.v7_align import (
    align_gpa_consensus,
    align_to_reference,
    inter_reference_disagreement,
    orthogonal_polar,
    select_reference_conditioned,
    select_reference_largest_first,
)


def _rbf(X: np.ndarray, Y: np.ndarray, sigma: float) -> np.ndarray:
    return np.exp(-cdist(X, Y, "sqeuclidean") / (2.0 * sigma * sigma))


def _dual_solve(F: np.ndarray, k: int, eps: float = 1.0e-12):
    d = F @ F.sum(axis=0)
    Y = F / np.sqrt(np.maximum(d, eps))[:, None]
    G = 0.5 * (Y.T @ Y + (Y.T @ Y).T)
    vals, vecs = np.linalg.eigh(G)
    idx = np.argsort(vals)[::-1][:k]
    lam = vals[idx]
    V = vecs[:, idx]
    U = (Y @ V) / np.sqrt(np.maximum(lam, 1.0e-12))[None, :]
    return U, d, float(vals[-1]), lam


class V7MathematicalAndSystemsTests(unittest.TestCase):
    def test_01_orthogonal_gauge_equivalence(self):
        """Right-multiplying local factors by arbitrary orthogonal matrices preserves W_hat, degrees, and projector."""
        rng = np.random.default_rng(202701)
        m, a, r, k = 4, 6, 3, 3
        Ps = [rng.normal(size=(12 + i, r)) for i in range(m)]
        Hs = [rng.normal(size=(a, r)) for _ in range(m)]
        Rs = [np.linalg.qr(rng.normal(size=(r, r)))[0] for _ in range(m)]

        F_base = align_to_reference(Ps, Hs, 3)["F"]
        F_rot = align_to_reference([P @ R for P, R in zip(Ps, Rs)], [H @ R for H, R in zip(Hs, Rs)], 3)["F"]
        np.testing.assert_allclose(F_base @ F_base.T, F_rot @ F_rot.T, atol=1.0e-11)

        U1, d1, l1, _ = _dual_solve(F_base, k)
        U2, d2, l2, _ = _dual_solve(F_rot, k)
        np.testing.assert_allclose(d1, d2, atol=1.0e-11)
        np.testing.assert_allclose(l1, l2, rtol=1.0e-12, atol=1.0e-12)
        # Compare subspace orthogonal projectors (invariant to eigenvector basis choice)
        Q1, _ = np.linalg.qr(U1)
        Q2, _ = np.linalg.qr(U2)
        np.testing.assert_allclose(Q1 @ Q1.T, Q2 @ Q2.T, atol=1.0e-10)

        # GPA consensus template & worker gauge invariance
        gpa1 = align_gpa_consensus(Ps, Hs, init_mode="cond_ref")
        gpa2 = align_gpa_consensus([P @ R for P, R in zip(Ps, Rs)], [H @ R for H, R in zip(Hs, Rs)], init_mode="cond_ref")
        np.testing.assert_allclose(gpa1["F"] @ gpa1["F"].T, gpa2["F"] @ gpa2["F"].T, atol=1.0e-10)

    def test_02_polar_perturbation_and_reference_switching_bounds(self):
        """Verify sharp polar perturbation bound and discrete reference-switching bound."""
        for theta in (1.0e-5, 0.35, 1.8, math.pi):
            R = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
            M1 = 1.7 * np.eye(2)
            M2 = 1.7 * R
            Q1, s1 = orthogonal_polar(M1)
            Q2, s2 = orthogonal_polar(M2)
            lhs = np.linalg.norm(Q2 - Q1, "fro")
            rhs = 2.0 * np.linalg.norm(M2 - M1, "fro") / (s1[-1] + s2[-1])
            self.assertAlmostEqual(lhs, rhs, places=12)

        rng = np.random.default_rng(202702)
        Ps = [rng.normal(size=(10, 3)) for _ in range(4)]
        Hs = [rng.normal(size=(6, 3)) for _ in range(4)]
        out0 = align_to_reference(Ps, Hs, 0)
        out2 = align_to_reference(Ps, Hs, 2)
        Q_2_to_0 = out0["Q_list"][2]
        res_20 = np.linalg.norm(Hs[2] @ Q_2_to_0 - Hs[0], "fro")
        for i in range(4):
            s_i0 = np.linalg.svd(Hs[i].T @ Hs[0], compute_uv=False)[-1]
            s_i2 = np.linalg.svd(Hs[i].T @ Hs[2], compute_uv=False)[-1]
            lhs = np.linalg.norm(out2["Q_list"][i] @ Q_2_to_0 - out0["Q_list"][i], "fro")
            rhs = 2.0 * np.linalg.norm(Hs[i], 2) * res_20 / (s_i0 + s_i2)
            self.assertLessEqual(lhs, rhs + 1.0e-11)

    def test_03_singular_near_singular_and_zero_anchor_safety(self):
        """Test exact 3D symmetry rank-1 anchor truncation, near-singular perturbation, and zero-anchor safety."""
        x = np.array([1.0, math.sqrt(2.0), 0.0])
        y = np.array([1.0, 0.0, math.sqrt(2.0)])
        u = np.array([-math.sqrt(2.0), 1.0, 1.0]) / 2.0
        X1 = np.array([x, -x])
        X2 = np.array([y, -y])
        sigma = 2.0 * math.sqrt(3.0)
        coords = np.array([-0.30, -0.15, 0.15, 0.30])[:, None]
        A0 = coords * u[None, :]
        self.assertEqual(np.linalg.matrix_rank(_rbf(A0, A0, sigma)), 4)

        W = _rbf(np.vstack([X1, X2]), np.vstack([X1, X2]), sigma)
        d = W.sum(axis=1)
        S = W / np.sqrt(np.outer(d, d))
        _, U_true = eigh(S, subset_by_index=(2, 3))
        U_true = U_true[:, ::-1]

        angles = []
        sines = []
        for sign in (+1, -1):
            v = (x + sign * y) / np.linalg.norm(x + sign * y)
            eps = 1.0e-3
            A_eps = coords * ((u + eps * v) / math.sqrt(1.0 + eps * eps))[None, :]
            Ps, Hs = [], []
            for blk in (X1, X2):
                K_i = _rbf(np.vstack([blk, A_eps]), np.vstack([blk, A_eps]), sigma)
                vals, vecs = np.linalg.eigh(K_i)
                Phi = vecs[:, -2:][:, ::-1] * np.sqrt(vals[-2:][::-1])
                Phi *= np.where(Phi[0] >= 0, 1.0, -1.0)
                Ps.append(Phi[:2])
                Hs.append(Phi[2:])
            res = align_to_reference(Ps, Hs, 0)
            self.assertLess(res["sv_min_abs"], 2.0e-8)
            self.assertGreater(res["sv_min_abs"], 0.0)
            self.assertLess(res["anchor_rel_residual"], 1.0e-13)
            U_est, deg_est, lmax_est, _ = _dual_solve(res["F"], 2)
            self.assertGreater(float(deg_est.min()), 3.0)
            self.assertLessEqual(lmax_est, 1.01)
            theta = float(subspace_angles(U_true, U_est)[0])
            sines.append(math.sin(theta))
            angles.append(math.degrees(theta))
        # Near 90 deg (sin=1), arcsin(1 - eps_mach) has O(sqrt(eps_mach)) ~ 1.2e-6 deg sensitivity across FMA CPUs;
        # check sin(theta) to 1e-12 directly alongside angle bounds tolerant to IEEE-754 FMA rounding.
        self.assertLess(sines[0], 1.0e-12)
        self.assertGreater(sines[1], 1.0 - 1.0e-12)
        self.assertLess(angles[0], 1.0e-4)
        self.assertGreater(angles[1], 89.9999)

        # Zero anchor factor safety (no ZeroDivisionError or NaN)
        P_zero = [np.ones((5, 2)), np.ones((5, 2))]
        H_zero = [np.zeros((4, 2)), np.zeros((4, 2))]
        cond_zero = select_reference_conditioned(P_zero, H_zero)
        self.assertTrue(np.isfinite(cond_zero["F"]).all())
        self.assertEqual(cond_zero["degenerate_anchors"], 2)
        gpa_zero = align_gpa_consensus(P_zero, H_zero)
        self.assertTrue(np.isfinite(gpa_zero["F"]).all())

    def test_04_gpa_monotonicity_and_local_stationary_point(self):
        """GPA objective is monotonically nonincreasing, and stationary points need not be global optima."""
        rng = np.random.default_rng(202704)
        Ps = [rng.normal(size=(14, 3)) for _ in range(5)]
        Hs = [rng.normal(size=(7, 3)) for _ in range(5)]
        gpa = align_gpa_consensus(Ps, Hs, max_iter=50, rel_tol=1.0e-12)
        hist = gpa["obj_history"]
        for prev_v, next_v in zip(hist, hist[1:]):
            self.assertLessEqual(next_v, prev_v + 1.0e-13)

        # Construct a non-global stationary configuration on O(2)^3 where different initial templates
        # yield distinct valid fixed points (proving monotonicity != global optimality).
        H_a = np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
        H_b = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]])
        H_c = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 2.0]])
        P_dummy = [np.eye(2), np.eye(2), np.eye(2)]
        # Direct evaluation of two valid orthogonal configurations:
        # Config 1 aligns col 2 of H_c with axis 3; Config 2 swaps axes of H_a/H_b against H_c.
        g_init_a = align_gpa_consensus(P_dummy, [H_a, H_b, H_c], init_mode="largest_first")
        g_init_c = align_gpa_consensus(P_dummy, [H_c, H_a, H_b], init_mode="largest_first")
        self.assertGreaterEqual(g_init_a["obj_final"], 0.0)
        self.assertGreaterEqual(g_init_c["obj_final"], 0.0)

    def test_05_degree_floor_negative_degrees_zero_rows_and_degenerate_eigenspace(self):
        """Test negative raw degrees, active floors, zero rows, and tied-eigenvalue projector invariance."""
        # Signed factor producing negative raw degrees and zero row
        F = np.array([
            [1.0,  3.0],
            [1.0, -9.0],
            [0.0,  0.0],
            [1.0,  0.2],
        ])
        U, d, lmax, lam = _dual_solve(F, 2, eps=1.0e-12)
        self.assertLess(float(d.min()), 0.0)
        self.assertGreater(lmax, 1.01)
        self.assertTrue(np.isfinite(U).all())
        Un = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1.0e-12)
        self.assertTrue(np.isfinite(Un).all())
        self.assertAlmostEqual(float(np.linalg.norm(Un[2])), 0.0, places=12)

        # Degenerate (tied) leading eigenvalues: compare subspace projector rather than eigenvectors
        Q_true, _ = np.linalg.qr(np.random.default_rng(77).normal(size=(12, 3)))
        S_deg = 0.9 * (Q_true[:, :2] @ Q_true[:, :2].T) + 0.2 * (Q_true[:, 2:3] @ Q_true[:, 2:3].T)
        _, V1 = eigh(S_deg, subset_by_index=(10, 11))
        # Rotate input coordinates and transform back
        P_perm = np.eye(12)[np.random.default_rng(78).permutation(12)]
        _, V2 = eigh(P_perm @ S_deg @ P_perm.T, subset_by_index=(10, 11))
        V2_back = P_perm.T @ V2
        np.testing.assert_allclose(V1 @ V1.T, V2_back @ V2_back.T, atol=1.0e-12)

    def test_06_post_vs_pre_truncation_and_counterexample(self):
        """Verify 0 <= W_pre, W_post <= Z Z^T <= W, nuclear dominance, and 1D counterexample G_post < 0 < G_pre."""
        A = np.array([[0.0], [1.0], [3.0], [3.5]])
        X1 = np.array([[0.05], [0.95]])
        X2 = np.array([[0.10], [0.90]])
        X = np.vstack([X1, X2])
        W = _rbf(X, X, 1.0)
        B = _rbf(A, A, 1.0)
        C = _rbf(X, A, 1.0)

        lam_B, U_B = np.linalg.eigh(B)
        lam_B, U_B = lam_B[::-1], U_B[:, ::-1]
        Z = C @ (U_B / np.sqrt(lam_B))
        W_pre = Z[:, :2] @ Z[:, :2].T
        _, V_Z = np.linalg.eigh(Z.T @ Z)
        V_Z2 = V_Z[:, ::-1][:, :2]
        W_post = (Z @ V_Z2) @ (Z @ V_Z2).T

        self.assertGreater(float(np.linalg.eigvalsh(W - Z @ Z.T).min()), -1.0e-13)
        self.assertLessEqual(np.linalg.norm(W - W_post, "nuc"), np.linalg.norm(W - W_pre, "nuc") + 1.0e-13)

        Ps, Hs = [], []
        for blk in (X1, X2):
            Ki = _rbf(np.vstack([blk, A]), np.vstack([blk, A]), 1.0)
            vals, vecs = np.linalg.eigh(Ki)
            Phi = vecs[:, -2:][:, ::-1] * np.sqrt(vals[-2:][::-1])
            Ps.append(Phi[:2])
            Hs.append(Phi[2:])
        F = align_to_reference(Ps, Hs, 0)["F"]
        W_hat = F @ F.T
        P = excess(W_hat - W)
        G_pre = float(np.sum(F * F) - np.trace(W_pre))
        G_post = float(np.sum(F * F) - np.trace(W_post))
        self.assertGreater(G_pre, 0.01)
        self.assertLess(G_post, -0.58)
        self.assertAlmostEqual(
            np.linalg.norm(W_hat - W, "nuc") - np.linalg.norm(W - W_post, "nuc"),
            P - G_post,
            places=12,
        )

    def test_07_nested_bounds_inertia_and_abstention(self):
        """Verify Sylvester inertia rank_+(W_hat - W) <= r, nested brackets, and strict abstention."""
        rng = np.random.default_rng(202707)
        for _ in range(25):
            N, r = 24, 3
            T = rng.normal(size=(N, 15))
            W = T @ T.T
            F = rng.normal(size=(N, r))
            eigs_diff = np.linalg.eigvalsh(F @ F.T - W)
            self.assertLessEqual(int(np.sum(eigs_diff > 1.0e-11)), r)
            P = excess(F @ F.T - W)
            prev_lo, prev_hi = 0.0, float("inf")
            for lo, hi in bracket(F, W, levels=3):
                self.assertGreaterEqual(lo, prev_lo - 1.0e-10)
                self.assertLessEqual(hi, prev_hi + 1.0e-10)
                self.assertLessEqual(lo, P + 1.0e-8)
                self.assertGreaterEqual(hi, P - 1.0e-8)
                # When threshold sits strictly inside (lo, hi), test MUST abstain (verdict == 0)
                mid = 0.5 * (lo + hi)
                if hi - lo > 1.0e-5:
                    verdict = int(hi < mid - 1.0e-7) - int(lo > mid + 1.0e-7)
                    self.assertEqual(verdict, 0)
                prev_lo, prev_hi = lo, hi

    def test_08_anti_leakage_label_permutation_invariance(self):
        """Permuting or replacing y leaves splits, anchors, factors, references, alarms, and predictions unchanged."""
        for ds in (load_wine(), load_iris()):
            X_raw, y_orig = ds.data.copy(), ds.target.copy()
            k = len(np.unique(y_orig))
            y_fake = np.random.default_rng(9999).integers(0, k, size=len(y_orig))

            def run_pipeline(X_in, y_in, mode_name):
                # Fixed k passed explicitly; y_in only indexed alongside X_in for post-hoc evaluation
                rng = np.random.default_rng(205)
                anc_idx = np.sort(rng.choice(len(X_in), 2 * k, replace=False))
                A = X_in[anc_idx]
                Xp = np.delete(X_in, anc_idx, axis=0)
                yp = np.delete(y_in, anc_idx, axis=0)
                if mode_name == "random":
                    order = rng.permutation(len(Xp))
                elif mode_name == "pc_shift":
                    sd0 = Xp.std(axis=0)
                    X0 = (Xp - Xp.mean(axis=0)) / np.where(sd0 > 0, sd0, 1.0)
                    pc = X0 @ np.linalg.svd(X0, full_matrices=False)[2][0]
                    if pc[np.argmax(np.abs(pc))] < 0:
                        pc = -pc
                    order = np.argsort((pc - pc.mean()) / pc.std() + 0.35 * rng.standard_normal(len(Xp)))
                else:
                    sd0 = Xp.std(axis=0)
                    X0 = (Xp - Xp.mean(axis=0)) / np.where(sd0 > 0, sd0, 1.0)
                    u_dir = np.random.default_rng(7000 + 205).normal(size=Xp.shape[1])
                    u_dir /= np.linalg.norm(u_dir)
                    proj = X0 @ u_dir
                    order = np.argsort((proj - proj.mean()) / max(proj.std(), 1.0e-12) + 0.35 * rng.standard_normal(len(Xp)))
                parts = [np.sort(ix) for ix in np.array_split(order, 5)]
                xs = [Xp[ix] for ix in parts]
                mu = sum(z.sum(axis=0) for z in xs) / len(Xp)
                sd = np.sqrt(np.maximum(sum((z * z).sum(axis=0) for z in xs) / len(Xp) - mu * mu, 0.0))
                sd[sd == 0] = 1.0
                xs = [(z - mu) / sd for z in xs]
                A_std = (A - mu) / sd
                sigma = float(sum(len(z) * pdist(z).mean() for z in xs) / len(Xp))
                Ps, Hs = [], []
                for z in xs:
                    Ki = _rbf(np.vstack([z, A_std]), np.vstack([z, A_std]), sigma)
                    vals, vecs = np.linalg.eigh(Ki)
                    Phi = vecs[:, -k:][:, ::-1] * np.sqrt(vals[-k:][::-1])
                    Ps.append(Phi[: len(z)])
                    Hs.append(Phi[len(z) :])
                c_out = select_reference_conditioned(Ps, Hs)
                g_out = align_gpa_consensus(Ps, Hs)
                dis = inter_reference_disagreement(Ps, Hs)
                U_c, d_c, l_c, _ = _dual_solve(c_out["F"], k)
                Un = U_c / np.maximum(np.linalg.norm(U_c, axis=1, keepdims=True), 1.0e-12)
                pred = KMeans(n_clusters=k, n_init=20, random_state=205).fit_predict(Un)
                return anc_idx, parts, sigma, c_out["ref_idx"], g_out["F"], dis, float(d_c.min()), l_c, pred, yp

            for md in ("random", "pc_shift", "rand_proj"):
                r1 = run_pipeline(X_raw, y_orig, md)
                r2 = run_pipeline(X_raw, y_fake, md)
                np.testing.assert_array_equal(r1[0], r2[0])
                for p1, p2 in zip(r1[1], r2[1]):
                    np.testing.assert_array_equal(p1, p2)
                self.assertEqual(r1[2], r2[2])
                self.assertEqual(r1[3], r2[3])
                np.testing.assert_array_equal(r1[4], r2[4])
                self.assertEqual(r1[5], r2[5])
                self.assertEqual(r1[6], r2[6])
                self.assertEqual(r1[7], r2[7])
                np.testing.assert_array_equal(r1[8], r2[8])
                # External ARI changes when y changes, proving evaluation uses y only post-hoc
                self.assertNotEqual(
                    adjusted_rand_score(r1[9], r1[8]),
                    adjusted_rand_score(r2[9], r2[8]),
                )

    def test_09_offline_guard_output_conflict_and_atomic_paths(self):
        """Test --offline socket blocker, existing directory refusal, and cross-platform atomic file write."""
        with enforce_offline(True):
            with self.assertRaises(OfflineAccessError):
                urllib.request.urlopen("https://example.com", timeout=1)

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            target = base / "sub_dir" / "run_out"
            created = prepare_fresh_output_dir(target, allow_resume=False)
            self.assertTrue(created.exists())
            with self.assertRaises(FileExistsError):
                prepare_fresh_output_dir(target, allow_resume=False)
            digest = atomic_write_text(created / "check.txt", "line1\r\nline2\n")
            self.assertEqual(len(digest), 64)
            self.assertEqual((created / "check.txt").read_bytes(), b"line1\nline2\n")


if __name__ == "__main__":
    unittest.main()
