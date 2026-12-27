"""Offline two-sided block-Krylov audit (Theorem 3) vs. iterative top-r Lanczos comparison.

Strictly offline auditor diagnostics: both procedures require matrix-vector products with the true
global kernel W and are NEVER available to or invoked by the distributed clustering estimator.
"""
from __future__ import annotations

from time import perf_counter
from tracemalloc import get_traced_memory, is_tracing, start, stop

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh


def excess(M: np.ndarray) -> float:
    """Compute p_+(M) = 2 * sum_j max(lambda_j(M), 0) for symmetric matrix M."""
    sym = 0.5 * (M + M.T)
    return float(2.0 * np.maximum(np.linalg.eigvalsh(sym), 0.0).sum())


def bracket_with_stats(F: np.ndarray, W: np.ndarray, levels: int = 2) -> list[dict]:
    """Nested block-Krylov brackets [L_Q, U_Q] with cached W-product accounting.

    Caches previously computed columns of V = W Q so step j+1 only multiplies W by newly added
    orthonormal trial directions Z. Records trial dimension, cumulative W-products, time, and peak memory.
    """
    already_tracing = is_tracing()
    if not already_tracing:
        start()
    t0 = perf_counter()
    try:
        U, s, _ = np.linalg.svd(F, full_matrices=False)
        if s.size == 0 or s[0] <= 0.0:
            return [
                {
                    "step": j + 1,
                    "lo": 0.0,
                    "hi": 0.0,
                    "trial_dim": 0,
                    "w_products": 0,
                    "ms": 1.0e3 * (perf_counter() - t0),
                    "peak_MiB": (get_traced_memory()[1] / (2**20)) if not already_tracing else 0.0,
                }
                for j in range(levels)
            ]
        Q = U[:, s > s[0] * 1.0e-12]
        V = W @ Q
        w_products = int(Q.shape[1])
        Z = Q
        lower, upper = 0.0, float(2.0 * np.sum(F * F))
        records: list[dict] = []

        for step in range(1, levels + 1):
            H = Q.T @ V
            B = Q.T @ F
            lower = max(lower, excess(B @ B.T - H))
            lam, E = np.linalg.eigh(0.5 * (H + H.T))
            ok = lam > 1.0e-11 * max(float(lam[-1]), 0.0)
            if np.any(ok):
                T = V @ (E[:, ok] / np.sqrt(lam[ok]))
                R = np.linalg.qr(np.column_stack([F, T]), mode="r")
                r_cols = F.shape[1]
                L, J = R[:, :r_cols], R[:, r_cols:]
                upper = min(upper, excess(L @ L.T - J @ J.T))
            elapsed_ms = max(1.0e-4, 1.0e3 * (perf_counter() - t0))
            peak_mib = (get_traced_memory()[1] / (2**20)) if not already_tracing else 0.0
            records.append(
                {
                    "step": step,
                    "lo": float(lower),
                    "hi": float(upper),
                    "trial_dim": int(Q.shape[1]),
                    "w_products": int(w_products),
                    "ms": float(elapsed_ms),
                    "peak_MiB": float(peak_mib),
                }
            )
            if step < levels and Z.shape[1] > 0:
                A_new = V[:, -Z.shape[1] :]
                for _ in range(2):
                    A_new = A_new - Q @ (Q.T @ A_new)
                U_new, s_new, _ = np.linalg.svd(A_new, full_matrices=False)
                Z = U_new[:, s_new > 1.0e-12 * max(float(lam[-1]), 0.0)]
                if Z.shape[1] > 0:
                    VZ = W @ Z
                    w_products += int(Z.shape[1])
                    Q = np.column_stack([Q, Z])
                    V = np.column_stack([V, VZ])
        return records
    finally:
        if not already_tracing:
            stop()


def bracket(F: np.ndarray, W: np.ndarray, levels: int = 3):
    """Generator yielding (lo, hi) pairs compatible with V6 bracket signature."""
    for rec in bracket_with_stats(F, W, levels=levels):
        yield rec["lo"], rec["hi"]


def lanczos_excess_audit(F: np.ndarray, W: np.ndarray, tol: float = 1.0e-10) -> dict:
    """Estimate P = 2 tr((F F^T - W)_+) via iterative Lanczos top-r algebraic eigenvalues.

    By Sylvester's law of inertia, since F F^T has rank at most r and W is PSD, F F^T - W has at most
    r positive eigenvalues. Counts exact W matrix-vector products used by ARPACK eigsh.
    """
    N, r = F.shape
    mv_count = 0
    already_tracing = is_tracing()
    if not already_tracing:
        start()
    t0 = perf_counter()
    try:
        if r >= N - 1:
            eigs = np.linalg.eigvalsh(F @ F.T - W)
            mv_count = N
            est = float(2.0 * np.maximum(eigs, 0.0).sum())
        else:
            def _mv(v: np.ndarray) -> np.ndarray:
                nonlocal mv_count
                v1 = np.asarray(v, dtype=np.float64).reshape(-1)
                mv_count += 1
                return F @ (F.T @ v1) - (W @ v1)

            op = LinearOperator(shape=(N, N), matvec=_mv, rmatvec=_mv, dtype=np.float64)
            vals = eigsh(
                op,
                k=r,
                which="LA",
                v0=np.ones(N, dtype=np.float64),
                tol=tol,
                return_eigenvectors=False,
            )
            est = float(2.0 * np.maximum(vals, 0.0).sum())
        ms = max(1.0e-4, 1.0e3 * (perf_counter() - t0))
        peak_mib = (get_traced_memory()[1] / (2**20)) if not already_tracing else 0.0
        return {
            "P_lanczos": est,
            "w_products": int(mv_count),
            "ms": float(ms),
            "peak_MiB": float(peak_mib),
        }
    finally:
        if not already_tracing:
            stop()


def strict_verdict(lo: float, hi: float, threshold: float, margin: float = 1.0e-7) -> int:
    """Return +1 if hi < threshold - margin (certified improvement), -1 if lo > threshold + margin, else 0."""
    return int(hi < threshold - margin) - int(lo > threshold + margin)
