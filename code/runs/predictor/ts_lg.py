"""Task e4-th-slope: the linear-Gaussian fluctuation closure on the actual couplings with per-unit slopes and noises (no mode decoupling,
no layer averaging).

Fluctuations about the well's means obey  dh = B_h W^T dv + xi_h,  dv' = B_v W dh + xi_v  with B = diag(bb) (bb_j = beta_j <f'(x_j)>, the
unit's mean slope in units of its pre-gain field) and noise covariances diag(n) (n_j = 1 - <mu_j^2>). Stationary covariances:
  C_h = B_h W^T C_v W B_h + N_h,   C_v = B_v W C_h W^T B_v + N_v.
Heat (exact identity Q = Phi_v - Phi_h with Stein's lemma Cov(F, mu) = bb Var F):
  Q = sum_i bb_v,i (W C_h W^T)_ii - sum_j bb_h,j (W^T C_v W)_jj.
With bb and n uniform this reduces to the mode formula of theory_lg (Q = (b_v n_h - b_h n_v) sum_k lam_k^2 / (1 + g_k))."""
import numpy as np


def smith(A, N, tol=1e-13, kmax=60):
    """X = sum_k A^k N A^T^k by doubling."""
    X = N.copy(); Ak = A.copy()
    for _ in range(kmax):
        dX = Ak @ X @ Ak.T
        X = X + dX
        if np.abs(dX).max() < tol * max(np.abs(X).max(), 1e-300):
            break
        Ak = Ak @ Ak
    return X


def lg_hetero(W, bb_h, bb_v, n_h, n_v):
    W = np.asarray(W, float); bb_h = np.asarray(bb_h, float); bb_v = np.asarray(bb_v, float)
    BWh = bb_v[:, None] * W                          # B_v W   (N_v, N_h)
    WBh = W * bb_h[None, :]                          # W B_h   (N_v, N_h)
    A = BWh @ WBh.T                                  # B_v W B_h W^T  (N_v, N_v): v -> v map
    Nv_eff = (BWh * n_h[None, :]) @ BWh.T + np.diag(n_v)
    Cv = smith(A, Nv_eff)
    Ch = WBh.T @ Cv @ WBh + np.diag(n_h)
    VFh = np.einsum("ij,ik,kj->j", W, Cv, W)          # Var(F_j) = (W^T C_v W)_jj
    VFv = np.einsum("ij,jk,ik->i", W, Ch, W)          # Var(F_i) = (W C_h W^T)_ii
    Phi_h = float(bb_h @ VFh); Phi_v = float(bb_v @ VFv)
    rho = float(np.max(np.abs(np.linalg.eigvals(A)))) if A.shape[0] <= 1200 else float("nan")
    # per-unit heats: <dE_h,j> = Cov_B(F_j, h_j) - Cov_A(F_j, mu_j), <dE_v,i> = Cov_A(F_i, v_i) - Cov_B(F_i, mu_i)
    # (A: (v, h') with h' = B_h W^T v + xi;  B: (v', h) with v' = B_v W h + xi)
    WtBvW = W.T @ BWh                                  # W^T B_v W  (N_h, N_h)
    dEh = np.einsum("jk,kj->j", WtBvW, Ch) - bb_h * VFh
    WBhWt = WBh @ W.T                                  # W B_h W^T  (N_v, N_v)
    dEv = np.einsum("ik,ki->i", WBhWt, Cv) - bb_v * VFv
    return dict(Q=Phi_v - Phi_h, Phi_h=Phi_h, Phi_v=Phi_v, VFh=VFh, VFv=VFv, rho=rho, Cv=Cv, Ch=Ch, dEh=dEh, dEv=dEv)


def lg_modes(W, bb_h, bb_v, n_h, n_v):
    """the mode-decoupled homogeneous formula with the layer means of bb and n (theory_lg's Q at given slopes and noises)."""
    lam2 = np.linalg.svd(W, compute_uv=False) ** 2
    bh, bv, nh, nv = float(np.mean(bb_h)), float(np.mean(bb_v)), float(np.mean(n_h)), float(np.mean(n_v))
    g = bh * bv * lam2
    return dict(Q=(bv * nh - bh * nv) * float((lam2 / (1 + g)).sum()), G=float(g.max()))
