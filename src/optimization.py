"""
optimization.py — Résolution du problème de lissage quadratique
"""

import numpy as np
from scipy.optimize import minimize
from scipy.linalg import solve as linalg_solve


def solve_smoothing_spline(Phi: np.ndarray,
                            Omega: np.ndarray,
                            r_obs: np.ndarray,
                            lam: float,
                            W: np.ndarray = None) -> np.ndarray:
    """
    Résout le problème libre :
        min  (Φc - r_obs)ᵀ W (Φc - r_obs) + λ cᵀ Ω c

    Retourne
    --------
    c_star : np.ndarray (n,) — coefficients optimaux
    """
    m, n = Phi.shape
    if W is None:
        W = np.eye(m)

    A = Phi.T @ W @ Phi + lam * Omega
    b = Phi.T @ W @ r_obs
    return linalg_solve(A, b)


def loo_cv_error(Phi: np.ndarray,
                 Omega: np.ndarray,
                 r_obs: np.ndarray,
                 lam: float) -> float:
    """
    Calcule l'erreur LOO-CV pour un λ donné.
    """
    m = len(r_obs)
    errors = []

    for i in range(m):
        train = [j for j in range(m) if j != i]
        c_loo = solve_smoothing_spline(
            Phi[train, :], Omega, r_obs[train], lam)
        r_pred = Phi[i, :] @ c_loo
        errors.append((r_obs[i] - r_pred) ** 2)

    return float(np.mean(errors))


def select_lambda_loo(Phi: np.ndarray,
                      Omega: np.ndarray,
                      r_obs: np.ndarray,
                      lambda_grid: np.ndarray = None) -> tuple:
    """
    Sélectionne λ* par LOO-CV sur une grille log-espacée.

    Retourne
    --------
    lam_optimal : float         — λ* optimal
    loo_errors  : np.ndarray    — erreurs LOO pour chaque λ
    lambda_grid : np.ndarray    — grille testée
    """
    if lambda_grid is None:
        lambda_grid = np.logspace(-4, 2, 50)

    loo_errors = np.array([
        loo_cv_error(Phi, Omega, r_obs, lam)
        for lam in lambda_grid
    ])

    lam_optimal = lambda_grid[np.argmin(loo_errors)]
    return lam_optimal, loo_errors, lambda_grid


def select_lambda_gcv(Phi: np.ndarray,
                      Omega: np.ndarray,
                      r_obs: np.ndarray,
                      lambda_grid: np.ndarray = None) -> tuple:
    """
    Sélectionne λ* par GCV (Generalized Cross-Validation).

    Retourne
    --------
    lam_optimal : float
    gcv_scores  : np.ndarray
    lambda_grid : np.ndarray
    """
    if lambda_grid is None:
        lambda_grid = np.logspace(-4, 2, 50)

    m = len(r_obs)
    gcv_scores = []

    for lam in lambda_grid:
        A = Phi.T @ Phi + lam * Omega
        H = Phi @ np.linalg.solve(A, Phi.T)
        r_hat = H @ r_obs
        resid = r_obs - r_hat
        trH = np.trace(H)
        gcv = np.mean(resid ** 2) / (1 - trH / m) ** 2
        gcv_scores.append(gcv)

    gcv_scores = np.array(gcv_scores)
    lam_optimal = lambda_grid[np.argmin(gcv_scores)]
    return lam_optimal, gcv_scores, lambda_grid


def solve_with_constraints(Phi: np.ndarray,
                            Omega: np.ndarray,
                            r_obs: np.ndarray,
                            lam: float,
                            knots: np.ndarray = None,
                            k: int = 3,
                            contrainte_positivite: bool = True,
                            contrainte_monotonie: bool = False,
                            points_ancrage: dict = None,
                            W: np.ndarray = None) -> tuple:
    """
    Résout le problème AVEC contraintes économiques via SLSQP.

    Paramètres
    ----------
    points_ancrage : dict {T: r} — ex. {10.0: 4.32}

    Retourne
    --------
    c_star : np.ndarray — coefficients optimaux
    result : objet scipy OptimizeResult
    """
    from scipy.interpolate import BSpline
    from .bsplines import build_constraint_matrices

    m, n = Phi.shape
    if W is None:
        W = np.eye(m)

    def objectif(c):
        residu = Phi @ c - r_obs
        return residu @ W @ residu + lam * c @ Omega @ c

    def gradient(c):
        return 2 * Phi.T @ W @ (Phi @ c - r_obs) + 2 * lam * Omega @ c

    # Initialisation : solution libre
    c0 = solve_smoothing_spline(Phi, Omega, r_obs, lam, W)

    constraints = []

    if (contrainte_positivite or contrainte_monotonie) and knots is not None:
        Phi_fine, DPhi_fine, _ = build_constraint_matrices(knots, k)

        if contrainte_positivite:
            constraints.append({
                'type': 'ineq',
                'fun': lambda c: Phi_fine @ c,
                'jac': lambda c: Phi_fine,
            })

        if contrainte_monotonie:
            constraints.append({
                'type': 'ineq',
                'fun': lambda c: DPhi_fine @ c,
                'jac': lambda c: DPhi_fine,
            })

    if points_ancrage is not None:
        for T_anchor, r_anchor in points_ancrage.items():
            phi_a = np.zeros(n)
            for j in range(n):
                coeffs = np.zeros(n)
                coeffs[j] = 1.0
                phi_a[j] = BSpline(knots, coeffs, k)(T_anchor)
            constraints.append({
                'type': 'eq',
                'fun': lambda c, p=phi_a.copy(), r=r_anchor: p @ c - r,
                'jac': lambda c, p=phi_a.copy(): p,
            })

    result = minimize(
        fun=objectif, x0=c0, jac=gradient,
        method='SLSQP', constraints=constraints,
        options={'ftol': 1e-12, 'maxiter': 1000, 'disp': False},
    )

    return result.x, result
