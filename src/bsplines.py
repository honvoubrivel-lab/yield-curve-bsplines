"""
bsplines.py — Construction des B-splines cubiques et matrices associées
"""

import numpy as np
from scipy.interpolate import BSpline


def build_knots(T_min: float, T_max: float,
                k: int = 3, n_interior: int = 6) -> np.ndarray:
    """
    Construit le vecteur de nœuds avec répétition k+1 aux bords.

    Paramètres
    ----------
    T_min, T_max : bornes de l'intervalle
    k            : degré des splines (3 = cubique)
    n_interior   : nombre de nœuds intérieurs

    Retourne
    --------
    knots : np.ndarray de taille 2*(k+1) + n_interior
    """
    interior = np.linspace(T_min, T_max, n_interior + 2)[1:-1]
    knots = np.concatenate([
        np.repeat(T_min, k + 1),
        interior,
        np.repeat(T_max, k + 1),
    ])
    return knots


def eval_bspline_basis(T_points: np.ndarray,
                       knots: np.ndarray,
                       k: int = 3) -> np.ndarray:
    """
    Évalue toutes les fonctions de base B-spline aux points T_points.

    Retourne
    --------
    Phi : matrice (m × n)  où  Phi[i,j] = B_j(T_points[i])
    """
    n = len(knots) - k - 1
    m = len(T_points)
    Phi = np.zeros((m, n))

    for j in range(n):
        coeffs = np.zeros(n)
        coeffs[j] = 1.0
        Phi[:, j] = BSpline(knots, coeffs, k)(T_points)

    return Phi


def build_penalty_matrix(knots: np.ndarray,
                         k: int = 3,
                         n_grid: int = 1000) -> np.ndarray:
    """
    Construit la matrice de pénalisation Ω par intégration numérique.

    Ω[j,l] = ∫ B_j''(τ) B_l''(τ) dτ

    Retourne
    --------
    Omega : matrice symétrique (n × n)
    """
    n = len(knots) - k - 1
    T_grid = np.linspace(knots[k], knots[-k - 1], n_grid)

    D2 = np.zeros((n_grid, n))
    for j in range(n):
        coeffs = np.zeros(n)
        coeffs[j] = 1.0
        D2[:, j] = BSpline(knots, coeffs, k).derivative(2)(T_grid)

    dT = T_grid[1] - T_grid[0]
    weights = np.ones(n_grid) * dT
    weights[0] *= 0.5
    weights[-1] *= 0.5

    return D2.T @ (D2 * weights[:, None])


def build_constraint_matrices(knots: np.ndarray,
                               k: int = 3,
                               n_grid: int = 200) -> tuple:
    """
    Construit les matrices pour les contraintes de positivité et monotonie.

    Retourne
    --------
    Phi_fine  : (n_grid × n)  — évaluation de la courbe
    DPhi_fine : (n_grid × n)  — évaluation de la dérivée première
    T_fine    : (n_grid,)     — grille de maturités
    """
    n = len(knots) - k - 1
    T_fine = np.linspace(knots[k], knots[-k - 1], n_grid)

    Phi_fine = np.zeros((n_grid, n))
    DPhi_fine = np.zeros((n_grid, n))

    for j in range(n):
        coeffs = np.zeros(n)
        coeffs[j] = 1.0
        spl = BSpline(knots, coeffs, k)
        Phi_fine[:, j] = spl(T_fine)
        DPhi_fine[:, j] = spl.derivative(1)(T_fine)

    return Phi_fine, DPhi_fine, T_fine
