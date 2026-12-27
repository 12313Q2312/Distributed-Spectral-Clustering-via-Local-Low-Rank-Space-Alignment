"""Label-free reference selection, Generalized Procrustes consensus, readouts, and server diagnostics for LLFA V7.

All procedures operate strictly on the uploaded local factors (P_i, H_i) and optional public anchor kernel B,
requiring zero external labels, zero cross-worker raw data, and zero extra communication rounds.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import svd

EPS_NUM = 1.0e-12


def orthogonal_polar(M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return orthogonal polar factor Q = L R^T of square matrix M and its singular values."""
    L, sv, Rt = svd(M, full_matrices=False)
    return L @ Rt, sv


def align_to_reference(
    P_list: list[np.ndarray],
    H_list: list[np.ndarray],
    ref_idx: int,
) -> dict:
    """Align all workers to a single worker ref_idx via orthogonal Procrustes on anchor rows."""
    m = len(P_list)
    r = H_list[ref_idx].shape[1]
    H_ref = H_list[ref_idx]
    norm_ref = float(svd(H_ref, compute_uv=False)[0]) if H_ref.size else 0.0

    Q_list: list[np.ndarray] = []
    sv_mins: list[float] = []
    norm_conds: list[float] = []
    sv_ratios: list[float] = []
    residuals: list[float] = []

    for i in range(m):
        if i == ref_idx:
            Q_list.append(np.eye(r, dtype=np.float64))
            residuals.append(0.0)
        else:
            M_ib = H_list[i].T @ H_ref
            Q_i, sv = orthogonal_polar(M_ib)
            Q_list.append(Q_i)
            norm_i = float(svd(H_list[i], compute_uv=False)[0]) if H_list[i].size else 0.0
            denom_norm = max(norm_i * norm_ref, EPS_NUM)
            denom_sv = max(float(sv[0]), EPS_NUM)
            sv_min = float(sv[-1])
            sv_mins.append(sv_min)
            norm_conds.append(sv_min / denom_norm)
            sv_ratios.append(sv_min / denom_sv)
            residuals.append(float(np.linalg.norm(H_list[i] @ Q_i - H_ref, "fro")))

    F = np.vstack([P @ Q for P, Q in zip(P_list, Q_list)])
    total_N = max(sum(len(P) for P in P_list), 1)
    weights = [len(P) / total_N for P in P_list]
    weighted_res_sq = sum(w * (res ** 2) for w, res in zip(weights, residuals))
    ref_fro = max(float(np.linalg.norm(H_ref, "fro")), EPS_NUM)

    return {
        "F": F,
        "Q_list": Q_list,
        "ref_idx": int(ref_idx),
        "sv_min_abs": float(min(sv_mins)) if sv_mins else float(svd(H_ref, compute_uv=False)[-1]) ** 2,
        "gamma_norm_min": float(min(norm_conds)) if norm_conds else 1.0,
        "sv_ratio_min": float(min(sv_ratios)) if sv_ratios else 1.0,
        "anchor_rel_residual": float(np.sqrt(weighted_res_sq) / ref_fro),
    }


def select_reference_largest_first(P_list: list[np.ndarray]) -> int:
    """Frozen V6 default: first worker of maximum sample size."""
    sizes = [len(P) for P in P_list]
    return int(np.argmax(sizes))


def select_reference_conditioned(
    P_list: list[np.ndarray],
    H_list: list[np.ndarray],
    restrict_to_largest: bool = False,
) -> dict:
    """Label-free conditioning-based reference selection (Candidate B).

    Evaluates each candidate b using global-scale normalized cross-product minimum singular values
    across all workers i=0..m-1 (including i=b so degenerate H_b self-penalizes), breaking ties by
    mean normalized singular value, largest worker size, and smallest worker index.
    """
    m = len(H_list)
    sizes = [len(P) for P in P_list]
    max_size = max(sizes)
    candidates = [i for i in range(m) if (not restrict_to_largest or sizes[i] == max_size)]

    op_norms = [float(svd(H, compute_uv=False)[0]) if H.size else 0.0 for H in H_list]
    fro_norms = [float(np.linalg.norm(H, "fro")) for H in H_list]
    max_op_sq = max(max(op_norms) ** 2, EPS_NUM)
    max_fro = max(max(fro_norms), EPS_NUM)

    # Pairwise cross singular values
    sv_min_mat = np.zeros((m, m), dtype=np.float64)
    norm_pair_mat = np.zeros((m, m), dtype=np.float64)
    for i in range(m):
        for b in candidates:
            sv = svd(H_list[i].T @ H_list[b], compute_uv=False)
            s_min = float(sv[-1])
            sv_min_mat[i, b] = s_min
            norm_pair_mat[i, b] = s_min / max(op_norms[i] * op_norms[b], EPS_NUM)

    valid_candidates = [b for b in candidates if fro_norms[b] > 1.0e-8 * max_fro]
    pool = valid_candidates if valid_candidates else candidates

    def key_fn(b: int):
        # Global-scale normalized minimum across all i (prevents near-zero H_b from winning)
        min_global = float(np.min(sv_min_mat[:, b]) / max_op_sq)
        mean_global = float(np.mean(sv_min_mat[:, b]) / max_op_sq)
        other_idx = [i for i in range(m) if i != b]
        min_rel = float(np.min(norm_pair_mat[other_idx, b])) if other_idx else 1.0
        # Round slightly to avoid arbitrary 1e-16 ULP tie flips across BLAS backends
        return (
            round(min_global, 12),
            round(mean_global, 12),
            round(min_rel, 12),
            sizes[b],
            -b,
        )

    best_b = max(pool, key=key_fn)
    out = align_to_reference(P_list, H_list, best_b)
    out["degenerate_anchors"] = int(sum(f <= 1.0e-8 * max_fro for f in fro_norms))
    out["candidate_scores"] = {int(b): float(np.min(sv_min_mat[:, b]) / max_op_sq) for b in candidates}
    return out


def align_gpa_consensus(
    P_list: list[np.ndarray],
    H_list: list[np.ndarray],
    weights: np.ndarray | None = None,
    init_mode: str = "cond_ref",
    B_anchor_factor: np.ndarray | None = None,
    max_iter: int = 50,
    rel_tol: float = 1.0e-10,
) -> dict:
    """Server-side Generalized Procrustes Analysis (GPA, Gower 1975 / Ten Berge 1977; Candidate C).

    Minimizes J(Q_1..Q_m, T) = sum_i w_i ||H_i Q_i - T||_F^2 over Q_i in O(r) and T in R^{a x r},
    with fixed weights w_i >= 0, sum_i w_i = 1. Alternating polar updates guarantee monotonic
    nonincreasing objective values while preserving right-orthogonal gauge invariance of F F^T.
    """
    m = len(P_list)
    r = H_list[0].shape[1]
    if weights is None:
        sizes = np.array([len(P) for P in P_list], dtype=np.float64)
        w = sizes / np.sum(sizes)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if np.any(w < 0) or abs(float(np.sum(w)) - 1.0) > 1.0e-9:
            raise ValueError("GPA weights must be nonnegative and sum to 1.")

    fallback_info = select_reference_conditioned(P_list, H_list)
    if init_mode == "cond_ref":
        T = H_list[fallback_info["ref_idx"]].copy()
    elif init_mode == "largest_first":
        T = H_list[select_reference_largest_first(P_list)].copy()
    elif init_mode == "public_anchor" and B_anchor_factor is not None:
        T = B_anchor_factor.copy()
    else:
        raise ValueError(f"Unsupported GPA init_mode: {init_mode}")

    max_h_fro = max(float(np.linalg.norm(H, "fro")) for H in H_list)
    if max_h_fro <= EPS_NUM or float(np.linalg.norm(T, "fro")) <= EPS_NUM:
        fb = align_to_reference(P_list, H_list, select_reference_largest_first(P_list))
        fb.update(
            converged=0,
            n_iter=0,
            obj_init=0.0,
            obj_final=0.0,
            obj_history=[0.0],
            rank_deficient=1,
            used_fallback=1,
        )
        return fb

    Q_list = [np.eye(r, dtype=np.float64) for _ in range(m)]
    obj_history: list[float] = []
    rank_deficient = 0
    converged = 0

    # Initial alignment step t=0
    for i in range(m):
        Q_i, sv = orthogonal_polar(H_list[i].T @ T)
        if float(sv[-1]) <= 1.0e-10 * max(float(sv[0]), EPS_NUM):
            rank_deficient = 1
        Q_list[i] = Q_i
    T = sum(w[i] * (H_list[i] @ Q_list[i]) for i in range(m))
    obj_curr = float(sum(w[i] * np.sum((H_list[i] @ Q_list[i] - T) ** 2) for i in range(m)))
    obj_init = obj_curr
    obj_history.append(obj_curr)

    n_iter = 1
    for it in range(1, max_iter):
        T_prev = T
        Q_next: list[np.ndarray] = []
        sv_mins_step: list[float] = []
        for i in range(m):
            Q_i, sv = orthogonal_polar(H_list[i].T @ T_prev)
            if float(sv[-1]) <= 1.0e-10 * max(float(sv[0]), EPS_NUM):
                rank_deficient = 1
            Q_next.append(Q_i)
            sv_mins_step.append(float(sv[-1]))
        # Guarantee monotonic step against numerical roundoff
        obj_q = float(sum(w[i] * np.sum((H_list[i] @ Q_next[i] - T_prev) ** 2) for i in range(m)))
        if obj_q > obj_curr + 1.0e-13 * max(1.0, obj_curr):
            # Numerical floor reached; keep previous valid iterate
            converged = 1
            break
        T_next = sum(w[i] * (H_list[i] @ Q_next[i]) for i in range(m))
        if float(np.linalg.norm(T_next, "fro")) <= EPS_NUM:
            break
        obj_next = float(sum(w[i] * np.sum((H_list[i] @ Q_next[i] - T_next) ** 2) for i in range(m)))
        if obj_next > obj_curr:
            obj_next = obj_curr
        Q_list = Q_next
        T = T_next
        n_iter = it + 1
        obj_history.append(obj_next)

        rel_dec = (obj_curr - obj_next) / max(obj_init, 1.0e-15)
        t_change = float(np.linalg.norm(T - T_prev, "fro")) / max(float(np.linalg.norm(T_prev, "fro")), 1.0e-15)
        obj_curr = obj_next
        if rel_dec <= rel_tol and t_change <= 1.0e-9:
            converged = 1
            break
    else:
        if len(obj_history) >= 2 and (obj_history[-2] - obj_history[-1]) / max(obj_init, 1.0e-15) <= 1.0e-8:
            converged = 1

    if not converged or float(np.linalg.norm(T, "fro")) <= 1.0e-8 * max_h_fro:
        fb = fallback_info.copy()
        fb.update(
            converged=0,
            n_iter=n_iter,
            obj_init=obj_init,
            obj_final=obj_curr,
            obj_history=obj_history,
            rank_deficient=rank_deficient,
            used_fallback=1,
        )
        return fb

    F = np.vstack([P @ Q for P, Q in zip(P_list, Q_list)])
    t_op = float(svd(T, compute_uv=False)[0])
    t_fro = max(float(np.linalg.norm(T, "fro")), EPS_NUM)
    norm_conds = []
    sv_mins = []
    for i in range(m):
        sv = svd(H_list[i].T @ T, compute_uv=False)
        h_op = float(svd(H_list[i], compute_uv=False)[0])
        sv_mins.append(float(sv[-1]))
        norm_conds.append(float(sv[-1]) / max(h_op * t_op, EPS_NUM))

    return {
        "F": F,
        "Q_list": Q_list,
        "T": T,
        "ref_idx": -1,
        "sv_min_abs": float(min(sv_mins)),
        "gamma_norm_min": float(min(norm_conds)),
        "anchor_rel_residual": float(np.sqrt(max(obj_curr, 0.0)) / t_fro),
        "converged": int(converged),
        "n_iter": int(n_iter),
        "obj_init": float(obj_init),
        "obj_final": float(obj_curr),
        "obj_history": obj_history,
        "rank_deficient": int(rank_deficient),
        "used_fallback": 0,
    }


def inter_reference_disagreement(P_list: list[np.ndarray], H_list: list[np.ndarray]) -> float:
    """Label-free server diagnostic measuring subspace disagreement across tied-largest references.

    Computes max_{b in tied} ||sin Theta(orth(F^(b)), orth(F^(b0)))||_2 in O(m N r^2) time without N x N matrices.
    """
    sizes = [len(P) for P in P_list]
    max_sz = max(sizes)
    tied = [i for i, sz in enumerate(sizes) if sz == max_sz]
    if len(tied) <= 1:
        # Compare default largest reference against second-best conditioned reference
        cond_b = select_reference_conditioned(P_list, H_list)["ref_idx"]
        b0 = select_reference_largest_first(P_list)
        if cond_b == b0:
            tied = [b0, (b0 + 1) % len(P_list)]
        else:
            tied = [b0, cond_b]
    b0 = tied[0]
    F0 = align_to_reference(P_list, H_list, b0)["F"]
    U0, s0, _ = svd(F0, full_matrices=False)
    U0 = U0[:, s0 > EPS_NUM]
    if U0.shape[1] == 0:
        return 1.0
    max_sin = 0.0
    for b in tied[1:]:
        Fb = align_to_reference(P_list, H_list, b)["F"]
        Ub, sb, _ = svd(Fb, full_matrices=False)
        Ub = Ub[:, sb > EPS_NUM]
        if Ub.shape[1] != U0.shape[1]:
            max_sin = 1.0
            continue
        cs = np.clip(svd(U0.T @ Ub, compute_uv=False), 0.0, 1.0)
        sin_val = float(np.sqrt(max(0.0, 1.0 - float(cs[-1]) ** 2)))
        if sin_val > max_sin:
            max_sin = sin_val
    return max_sin
