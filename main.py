"""
main.py — Pipeline complet : données → B-splines → LOO-CV → contraintes → comparaison Fed

Usage :
    python main.py --api_key VOTRE_CLE_FRED
    python main.py --api_key VOTRE_CLE_FRED --date 2026-05-08
"""
import matplotlib
matplotlib.use('Agg')  # ← pas de fenêtre, sauvegarde directement en fichier
import matplotlib.pyplot as plt
import argparse
import os
import numpy as np
from scipy.interpolate import BSpline

from src.data import fetch_treasury_yields, load_gsw_parameters
from src.bsplines import build_knots, eval_bspline_basis, build_penalty_matrix
from src.optimization import (solve_smoothing_spline, select_lambda_loo,
                               select_lambda_gcv, solve_with_constraints)
from src.gsw import get_gsw_curve_on_date, compute_comparison_metrics
from src.plots import (plot_bspline_basis, plot_second_derivatives,
                       plot_lambda_effect, plot_loo_cv, plot_smoothed_curve,
                       plot_residuals, plot_comparison_gsw, plot_constraints)

os.makedirs("figures", exist_ok=True)


def main(api_key: str, date: str = "2026-05-08"):

    # ─── 1. Données ───────────────────────────────────────────────────────────
    print("=" * 60)
    print("1. COLLECTE DES DONNÉES FRED")
    print("=" * 60)
    T_obs, r_obs, date_effective = fetch_treasury_yields(api_key)
    print(f"Date effective : {date_effective}")
    print(f"T_obs : {T_obs}")
    print(f"r_obs : {r_obs}")

    # ─── 2. B-splines ─────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("2. CONSTRUCTION DES B-SPLINES")
    print("=" * 60)
    k, n_interior = 3, 6
    T_min, T_max = float(T_obs[0]), float(T_obs[-1])

    knots = build_knots(T_min, T_max, k, n_interior)
    n = len(knots) - k - 1
    print(f"Nœuds : {np.round(knots, 3)}")
    print(f"n = {n} fonctions de base")

    Phi = eval_bspline_basis(T_obs, knots, k)
    print(f"Matrice Phi : {Phi.shape}")
    print(f"Partition de l'unité : {np.allclose(Phi.sum(axis=1), 1.0)}")

    Omega = build_penalty_matrix(knots, k)
    print(f"Omega symétrique : {np.allclose(Omega, Omega.T)}")

    plot_bspline_basis(knots, k, n, T_obs)
    plot_second_derivatives(knots, k, n)

    # ─── 3. Sélection de λ par LOO-CV ─────────────────────────────────────────
    print("\n" + "=" * 60)
    print("3. SÉLECTION DE λ PAR LOO-CV")
    print("=" * 60)
    lam_loo, loo_errors, lambda_grid = select_lambda_loo(Phi, Omega, r_obs)
    lam_gcv, _, _ = select_lambda_gcv(Phi, Omega, r_obs, lambda_grid)
    print(f"λ* LOO-CV : {lam_loo:.4f}")
    print(f"λ* GCV    : {lam_gcv:.4f}")

    plot_loo_cv(lambda_grid, loo_errors, lam_loo)
    plot_lambda_effect(Phi, Omega, r_obs, T_obs, knots, k)

    # ─── 4. Courbe optimale ───────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("4. COURBE B-SPLINE OPTIMALE")
    print("=" * 60)
    c_star = solve_smoothing_spline(Phi, Omega, r_obs, lam_loo)
    T_fine = np.linspace(T_min, T_max, 500)
    r_fine = BSpline(knots, c_star, k)(T_fine)

    r_fit  = Phi @ c_star
    residus = r_obs - r_fit
    rmse = np.sqrt(np.mean(residus ** 2))

    labels = ['1M','3M','6M','1Y','2Y','3Y','5Y','7Y','10Y','20Y','30Y']
    print(f"\n{'Maturité':<8} {'r_obs (%)':>10} {'r*(τi) (%)':>12} {'Résidu (%)':>12}")
    print("-" * 46)
    for i, lab in enumerate(labels):
        print(f"{lab:<8} {r_obs[i]:>10.4f} {r_fit[i]:>12.4f} {residus[i]:>+12.4f}")
    print(f"\nRMSE = {rmse:.4f}%")

    plot_smoothed_curve(T_fine, r_fine, T_obs, r_obs, lam_loo)
    plot_residuals(r_obs, r_fit, lam_loo)

    # ─── 5. Contraintes économiques ───────────────────────────────────────────
    print("\n" + "=" * 60)
    print("5. CONTRAINTES ÉCONOMIQUES")
    print("=" * 60)
    c_libre, _    = solve_with_constraints(Phi, Omega, r_obs, lam=0.1)
    c_positif, _  = solve_with_constraints(Phi, Omega, r_obs, lam=0.1,
                                            contrainte_positivite=True,
                                            knots=knots, k=k)
    c_monotone, _ = solve_with_constraints(Phi, Omega, r_obs, lam=0.1,
                                            contrainte_positivite=True,
                                            contrainte_monotonie=True,
                                            knots=knots, k=k)
    c_ancre, _    = solve_with_constraints(Phi, Omega, r_obs, lam=0.1,
                                            contrainte_positivite=True,
                                            points_ancrage={10.0: r_obs[8]},
                                            knots=knots, k=k)
    plot_constraints(knots, k, T_obs, r_obs, {
        'Sans contrainte':        c_libre,
        'Positivité':             c_positif,
        'Positivité + monotonie': c_monotone,
        f'Ancrage T=10Y':         c_ancre,
    })

    # ─── 6. Comparaison Fed GSW ───────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("6. COMPARAISON FED GSW")
    print("=" * 60)
    gsw_raw = load_gsw_parameters()
    r_gsw, _ = get_gsw_curve_on_date(gsw_raw, date, T_fine)

    maturites_cles = np.array([1/12, 0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30])
    r_bspline_cles = BSpline(knots, c_star, k)(maturites_cles)
    metrics = compute_comparison_metrics(
        maturites_cles, r_bspline_cles, T_fine, r_gsw)

    print(f"\n{'Maturité':>10} {'B-spline':>12} {'Fed GSW':>12} {'Écart':>12}")
    print("=" * 50)
    for i, lab in enumerate(labels):
        signe = '+' if metrics['ecart_pct'][i] >= 0 else ''
        print(f"{lab:>10} {metrics['r_bspline'][i]:>11.4f}%"
              f" {metrics['r_gsw'][i]:>11.4f}%"
              f" {signe}{metrics['ecart_pct'][i]:>10.4f}%")
    print(f"\nRMSE global : {metrics['rmse']:.4f}%")
    print(f"MAE global  : {metrics['mae']:.4f}%")
    print(f"Écart max   : {metrics['max_ecart']:.4f}%")

    r_bspline_fine = BSpline(knots, c_star, k)(T_fine)
    plot_comparison_gsw(T_fine, r_bspline_fine, r_gsw,
                        T_obs, r_obs, r_fit, lam_loo)

    print("\n✓ Pipeline complet. Figures sauvegardées dans ./figures/")


if __name__ == "__main__":
    import os
    from dotenv import load_dotenv
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Lissage de courbe de taux par B-splines")
    parser.add_argument("--api_key", default=os.getenv("FRED_API_KEY"),
                        help="Clé API FRED (ou variable FRED_API_KEY dans .env)")
    parser.add_argument("--date", default="2026-05-08",
                        help="Date de comparaison GSW (YYYY-MM-DD)")
    args = parser.parse_args()

    if not args.api_key:
        raise ValueError("Clé API manquante : ajoute FRED_API_KEY=... dans un fichier .env")

    main(args.api_key, args.date)
