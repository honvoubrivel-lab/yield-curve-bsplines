"""
plots.py — Toutes les figures du projet
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import BSpline


LABELS_MAT = ['1M','3M','6M','1Y','2Y','3Y','5Y','7Y','10Y','20Y','30Y']


def plot_bspline_basis(knots: np.ndarray, k: int, n: int,
                       T_obs: np.ndarray,
                       save_path: str = "figures/bsplines_base.png"):
    tau = np.linspace(knots[k], knots[-k-1], 500)
    colors = plt.cm.tab10(np.linspace(0, 1, n))

    fig, ax = plt.subplots(figsize=(12, 5))
    for j in range(n):
        coeffs = np.zeros(n); coeffs[j] = 1.0
        vals = BSpline(knots, coeffs, k)(tau)
        ax.plot(tau, vals, color=colors[j], lw=2, label=f"$B_{{{j+1}}}$")

    for xi in knots[k+1:-k-1]:
        ax.axvline(xi, color='gray', lw=0.7, ls='--', alpha=0.4)
    for t in T_obs:
        ax.axvline(t, color='black', lw=0.5, alpha=0.15)

    ax.set_xlabel("Maturité τ (années)", fontsize=12)
    ax.set_ylabel("$B_j(\\tau)$", fontsize=12)
    ax.set_title("10 fonctions de base B-splines cubiques ($k=3$, $n=10$)", fontsize=13)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xticks([0.0833, 0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30])
    ax.set_xticklabels(LABELS_MAT)
    ax.legend(ncol=5, fontsize=9, loc='upper center', bbox_to_anchor=(0.5, -0.18))
    ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_second_derivatives(knots: np.ndarray, k: int, n: int,
                             save_path: str = "figures/derivees_secondes.png"):
    T_plot = np.linspace(knots[k], knots[-k-1], 1000)
    colors = plt.cm.tab10(np.linspace(0, 1, n))

    fig, ax = plt.subplots(figsize=(12, 5))
    for j in range(n):
        coeffs = np.zeros(n); coeffs[j] = 1.0
        d2 = BSpline(knots, coeffs, k).derivative(2)(T_plot)
        ax.plot(T_plot, d2, color=colors[j], lw=1.8, label=f"$B_{{{j+1}}}''$")

    ax.axhline(0, color='black', lw=0.7, ls='--', alpha=0.4)
    for xi in knots[k+1:-k-1]:
        ax.axvline(xi, color='gray', lw=0.7, ls='--', alpha=0.4)

    ax.set_xlabel("Maturité $\\tau$ (années)", fontsize=12)
    ax.set_ylabel("$B_j''(\\tau)$", fontsize=12)
    ax.set_title("Dérivées secondes $B_j''(\\tau)$ des 10 B-splines cubiques", fontsize=13)
    ax.set_xticks([0.0833, 0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30])
    ax.set_xticklabels(LABELS_MAT)
    ax.legend(ncol=5, fontsize=9, loc='upper center', bbox_to_anchor=(0.5, -0.18))
    ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_lambda_effect(Phi, Omega, r_obs, T_obs, knots, k,
                       lambdas=None,
                       save_path: str = "figures/effet_lambda.png"):
    from .optimization import solve_smoothing_spline

    if lambdas is None:
        lambdas = [0.001, 0.01, 0.1, 1.0, 10.0]

    T_fine = np.linspace(knots[k], knots[-k-1], 500)
    colors = ['#d62728','#ff7f0e','#2ca02c','#1f77b4','#9467bd']

    fig, ax = plt.subplots(figsize=(10, 5))
    for lam, col in zip(lambdas, colors):
        c = solve_smoothing_spline(Phi, Omega, r_obs, lam)
        r = BSpline(knots, c, k)(T_fine)
        ax.plot(T_fine, r, color=col, lw=1.8, label=f"λ = {lam}", alpha=0.85)

    ax.scatter(T_obs, r_obs, color='black', s=60, zorder=5,
               label='Observés', edgecolors='white', lw=0.8)
    ax.set_xlabel("Maturité (années)"); ax.set_ylabel("Taux (%)")
    ax.set_title("Impact du paramètre λ sur la courbe lissée")
    ax.legend(fontsize=9); ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_loo_cv(lambda_grid: np.ndarray, loo_errors: np.ndarray,
               lam_optimal: float,
               save_path: str = "figures/erreur_loo.png"):
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.semilogx(lambda_grid, np.sqrt(loo_errors) * 100,
                color='steelblue', lw=2)
    ax.axvline(lam_optimal, color='crimson', ls='--', lw=1.5,
               label=f"λ* = {lam_optimal:.4f}")
    ax.set_xlabel("λ (échelle log)"); ax.set_ylabel("Erreur LOO-CV (%)")
    ax.set_title("Sélection de λ par LOO-CV")
    ax.legend(); ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_smoothed_curve(T_fine, r_fine, T_obs, r_obs, lam_optimal,
                        save_path: str = "figures/courbe_finale.png"):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(T_fine, r_fine, color='steelblue', lw=2.5,
            label=f"Courbe optimale (λ={lam_optimal:.4f})")
    ax.scatter(T_obs, r_obs, color='crimson', s=100, zorder=5,
               label='Taux observés', edgecolors='white', lw=1)
    labels = LABELS_MAT
    for T, r, lab in zip(T_obs, r_obs, labels):
        ax.annotate(lab, xy=(T, r), xytext=(0, 8),
                    textcoords='offset points', fontsize=7,
                    ha='center', color='steelblue')
    ax.set_xlabel("Maturité (années)"); ax.set_ylabel("Taux zéro-coupon (%)")
    ax.set_title("Courbe des taux zéro-coupon lissée — résultat final")
    ax.legend(); ax.grid(alpha=0.3); ax.set_xlim(0, 31)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_residuals(r_obs, r_fit, lam_optimal,
                   save_path: str = "figures/residus.png"):
    residus = r_obs - r_fit
    colors_bar = ['#2980b9' if v > 0 else '#c0392b' for v in residus]
    rmse = np.sqrt(np.mean(residus ** 2))

    fig, ax = plt.subplots(figsize=(10, 4))
    bars = ax.bar(LABELS_MAT, residus, color=colors_bar, width=0.6, alpha=0.85)

    for bar, val in zip(bars, residus):
        offset = -0.004 if val < 0 else 0.002
        ax.text(bar.get_x() + bar.get_width() / 2, val + offset,
                f'{val:+.4f}%', ha='center',
                va='top' if val < 0 else 'bottom', fontsize=8.5)

    ax.axhline(0, color='black', lw=0.8, ls='--', alpha=0.5)
    ax.set_title(f"Résidus de la B-spline ($\\lambda^* = {lam_optimal:.4f}$)", fontsize=12)
    ax.set_xlabel("Maturité"); ax.set_ylabel("Résidu (observé − B-spline) en %")
    ax.text(0.98, 0.05, f'RMSE = {rmse:.4f}%', transform=ax.transAxes,
            ha='right', fontsize=10,
            bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='gray', alpha=0.7))
    ax.grid(axis='y', alpha=0.25)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    return rmse


def plot_comparison_gsw(T_fine, r_bspline_fine, r_gsw_fine,
                        T_obs, r_obs, r_fit,
                        lam_optimal,
                        save_path: str = "figures/comparaison_bspline_gsw.png"):
    residus = r_obs - r_fit
    ecart = r_bspline_fine - r_gsw_fine

    fig, axes = plt.subplots(3, 1, figsize=(11, 12))

    # --- Courbes superposées ---
    ax = axes[0]
    ax.plot(T_fine, r_gsw_fine, 'r--', lw=1.8, label="Courbe Fed (GSW)")
    ax.plot(T_fine, r_bspline_fine, 'b-', lw=2,
            label=f"B-spline optimisée (λ={lam_optimal:.4f})")
    ax.scatter(T_obs, r_obs, color='steelblue', s=70, zorder=5,
               label="Taux observés (FRED)")
    ax.set_ylabel("Taux zéro-coupon (%)"); ax.legend(fontsize=9)
    ax.set_title("B-spline optimisée vs courbe Fed (GSW)"); ax.grid(alpha=0.2)

    # --- Spread ---
    ax2 = axes[1]
    ax2.fill_between(T_fine, ecart, 0,
                     where=(ecart >= 0), alpha=0.4, color='steelblue',
                     label="B-spline > Fed")
    ax2.fill_between(T_fine, ecart, 0,
                     where=(ecart < 0), alpha=0.4, color='salmon',
                     label="B-spline < Fed")
    ax2.plot(T_fine, ecart, 'k-', lw=0.8)
    ax2.axhline(0, color='black', lw=0.6)
    ax2.set_ylabel("Écart (B-spline − Fed) en %")
    ax2.set_title("Spread entre B-spline et courbe Fed")
    ax2.legend(fontsize=9); ax2.grid(alpha=0.2)

    # --- Résidus ---
    ax3 = axes[2]
    colors_bar = ['#2980b9' if v > 0 else '#c0392b' for v in residus]
    bars = ax3.bar(LABELS_MAT, residus, color=colors_bar, width=0.6, alpha=0.85)
    for bar, val in zip(bars, residus):
        offset = -0.003 if val < 0 else 0.001
        ax3.text(bar.get_x() + bar.get_width()/2, val + offset,
                 f'{val:+.4f}%', ha='center',
                 va='top' if val < 0 else 'bottom', fontsize=8)
    ax3.axhline(0, color='black', lw=0.8, ls='--', alpha=0.5)
    ax3.set_title(f"Résidus de la B-spline aux points observés (λ = {lam_optimal:.4f})")
    ax3.set_xlabel("Maturité"); ax3.set_ylabel("Résidu (observé − B-spline) en %")
    ax3.grid(axis='y', alpha=0.25)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_constraints(knots, k, T_obs, r_obs, coefficients_dict,
                     save_path: str = "figures/courbe_contrainte.png"):
    T_fine = np.linspace(knots[k], knots[-k-1], 500)
    couleurs = ['gray', 'steelblue', 'seagreen', 'darkorange']

    fig, ax = plt.subplots(figsize=(11, 5))
    for (label, c), col in zip(coefficients_dict.items(), couleurs):
        ax.plot(T_fine, BSpline(knots, c, k)(T_fine),
                lw=2, label=label, color=col)
    ax.scatter(T_obs, r_obs, color='crimson', s=90, zorder=5,
               label='Points observés', edgecolors='white', lw=1)
    ax.set_xlabel("Maturité (années)"); ax.set_ylabel("Taux zéro-coupon (%)")
    ax.set_title("Impact des contraintes sur la courbe lissée")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
