"""
tests.py — Tests unitaires pour chaque module
Run : python tests.py
"""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.bsplines import (build_knots, eval_bspline_basis,
                           build_penalty_matrix, build_constraint_matrices)
from src.optimization import (solve_smoothing_spline, loo_cv_error,
                               select_lambda_loo, select_lambda_gcv)
from src.gsw import svensson_rate, compute_comparison_metrics

# ─── Données de test ──────────────────────────────────────────────────────────
T_obs = np.array([1/12, 0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30])
r_obs = np.array([3.71, 3.69, 3.74, 3.75, 3.90, 3.92,
                  4.02, 4.19, 4.38, 4.93, 4.95])
k, n_interior = 3, 6
T_min, T_max = float(T_obs[0]), float(T_obs[-1])

PASS = "✓"
FAIL = "✗"


def test_build_knots():
    knots = build_knots(T_min, T_max, k, n_interior)
    n = len(knots) - k - 1
    assert len(knots) == 2 * (k + 1) + n_interior, "Mauvaise taille de knots"
    assert n == 10, f"n={n} ≠ 10"
    assert knots[0] == T_min and knots[-1] == T_max, "Bornes incorrectes"
    print(f"{PASS} build_knots : n={n}, knots={np.round(knots,3)}")


def test_eval_bspline_basis():
    knots = build_knots(T_min, T_max, k, n_interior)
    Phi = eval_bspline_basis(T_obs, knots, k)
    assert Phi.shape == (11, 10), f"Shape Phi={Phi.shape}"
    assert np.allclose(Phi.sum(axis=1), 1.0), "Partition de l'unité violée"
    assert np.all(Phi >= 0), "Phi contient des valeurs négatives"
    print(f"{PASS} eval_bspline_basis : shape={Phi.shape}, partition unité OK")


def test_build_penalty_matrix():
    knots = build_knots(T_min, T_max, k, n_interior)
    n = len(knots) - k - 1
    Omega = build_penalty_matrix(knots, k)
    assert Omega.shape == (n, n), f"Shape Omega={Omega.shape}"
    assert np.allclose(Omega, Omega.T), "Omega non symétrique"
    eigvals = np.linalg.eigvalsh(Omega)
    assert np.all(eigvals >= -1e-10), "Omega non semi-définie positive"
    print(f"{PASS} build_penalty_matrix : shape={Omega.shape}, SDP OK")


def test_solve_smoothing_spline():
    knots = build_knots(T_min, T_max, k, n_interior)
    Phi = eval_bspline_basis(T_obs, knots, k)
    Omega = build_penalty_matrix(knots, k)
    c = solve_smoothing_spline(Phi, Omega, r_obs, lam=1.0)
    assert c.shape == (10,), f"Shape c={c.shape}"
    r_fit = Phi @ c
    rmse = np.sqrt(np.mean((r_obs - r_fit) ** 2))
    assert rmse < 1.0, f"RMSE trop élevé : {rmse}"
    print(f"{PASS} solve_smoothing_spline : RMSE={rmse:.4f}%")


def test_loo_cv():
    knots = build_knots(T_min, T_max, k, n_interior)
    Phi = eval_bspline_basis(T_obs, knots, k)
    Omega = build_penalty_matrix(knots, k)
    err = loo_cv_error(Phi, Omega, r_obs, lam=1.0)
    assert err >= 0, f"Erreur LOO négative : {err}"
    assert err < 1.0, f"Erreur LOO trop élevée : {err}"
    print(f"{PASS} loo_cv_error : erreur={err:.6f}")


def test_select_lambda_loo():
    knots = build_knots(T_min, T_max, k, n_interior)
    Phi = eval_bspline_basis(T_obs, knots, k)
    Omega = build_penalty_matrix(knots, k)
    lam_opt, errors, grid = select_lambda_loo(Phi, Omega, r_obs)
    assert lam_opt > 0, "λ* négatif"
    assert len(errors) == len(grid), "Tailles incohérentes"
    assert errors[np.argmin(errors)] == min(errors)
    print(f"{PASS} select_lambda_loo : λ*={lam_opt:.4f}")


def test_select_lambda_gcv():
    knots = build_knots(T_min, T_max, k, n_interior)
    Phi = eval_bspline_basis(T_obs, knots, k)
    Omega = build_penalty_matrix(knots, k)
    lam_opt, _, _ = select_lambda_gcv(Phi, Omega, r_obs)
    assert lam_opt > 0
    print(f"{PASS} select_lambda_gcv : λ*={lam_opt:.4f}")


def test_svensson_rate():
    T = np.array([1.0, 5.0, 10.0, 30.0])
    rates = svensson_rate(T, 5.0, -1.5, 1.0, 0.5, 2.0, 5.0)
    assert rates.shape == (4,)
    assert np.all(np.isfinite(rates))
    print(f"{PASS} svensson_rate : {np.round(rates, 4)}")


def test_compute_comparison_metrics():
    T_keys = np.array([1.0, 5.0, 10.0])
    r_bs   = np.array([3.80, 4.05, 4.40])
    T_fine = np.linspace(0.083, 30, 500)
    r_gsw  = np.linspace(3.75, 5.15, 500)
    m = compute_comparison_metrics(T_keys, r_bs, T_fine, r_gsw)
    assert 'rmse' in m and 'mae' in m and 'max_ecart' in m
    assert m['rmse'] >= 0 and m['mae'] >= 0
    print(f"{PASS} compute_comparison_metrics : RMSE={m['rmse']:.4f}%")


def test_constraint_matrices():
    knots = build_knots(T_min, T_max, k, n_interior)
    Phi_f, DPhi_f, T_f = build_constraint_matrices(knots, k, n_grid=200)
    n = len(knots) - k - 1
    assert Phi_f.shape  == (200, n)
    assert DPhi_f.shape == (200, n)
    assert len(T_f)     == 200
    print(f"{PASS} build_constraint_matrices : shapes OK")


if __name__ == "__main__":
    print("=" * 50)
    print("TESTS UNITAIRES — Projet YC")
    print("=" * 50)
    tests = [
        test_build_knots,
        test_eval_bspline_basis,
        test_build_penalty_matrix,
        test_solve_smoothing_spline,
        test_loo_cv,
        test_select_lambda_loo,
        test_select_lambda_gcv,
        test_svensson_rate,
        test_compute_comparison_metrics,
        test_constraint_matrices,
    ]
    passed = 0
    for t in tests:
        try:
            t()
            passed += 1
        except Exception as e:
            print(f"{FAIL} {t.__name__} : {e}")

    print("=" * 50)
    print(f"Résultat : {passed}/{len(tests)} tests réussis")
    print("=" * 50)
