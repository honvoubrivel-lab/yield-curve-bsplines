"""
gsw.py — Modèle de Svensson (GSW) et comparaison avec la courbe Fed
"""

import numpy as np
import pandas as pd


def svensson_rate(T: np.ndarray,
                  beta0: float, beta1: float,
                  beta2: float, beta3: float,
                  tau1: float,  tau2: float) -> np.ndarray:
    """
    Modèle de Svensson (1994) — courbe zéro-coupon paramétrique.

    r(T) = β₀ + β₁·f(T,τ₁) + β₂·g(T,τ₁) + β₃·g(T,τ₂)
    """
    T = np.atleast_1d(T).astype(float)
    t1 = beta0
    t2 = beta1 * (1 - np.exp(-T / tau1)) / (T / tau1)
    t3 = beta2 * ((1 - np.exp(-T / tau1)) / (T / tau1) - np.exp(-T / tau1))
    t4 = beta3 * ((1 - np.exp(-T / tau2)) / (T / tau2) - np.exp(-T / tau2))
    return t1 + t2 + t3 + t4


def get_gsw_curve_on_date(gsw_raw: pd.DataFrame,
                           date_str: str,
                           T_grid: np.ndarray) -> tuple:
    """
    Reconstitue la courbe zéro-coupon GSW pour une date donnée.

    Retourne
    --------
    rates       : np.ndarray — taux GSW en % sur T_grid
    actual_date : pd.Timestamp — date effective utilisée
    """
    date = pd.Timestamp(date_str)
    idx = gsw_raw.index.get_indexer([date], method='nearest')[0]
    row = gsw_raw.iloc[idx]
    actual_date = gsw_raw.index[idx]

    print(f"Date demandée : {date_str} → Date trouvée : {actual_date.date()}")

    rates = svensson_rate(
        T_grid,
        row['BETA0'], row['BETA1'], row['BETA2'], row['BETA3'],
        row['TAU1'],  row['TAU2'],
    )
    return rates, actual_date


def compute_comparison_metrics(T_keys: np.ndarray,
                                r_bspline: np.ndarray,
                                T_fine: np.ndarray,
                                r_gsw_fine: np.ndarray) -> dict:
    """
    Calcule les métriques de comparaison B-spline vs Fed GSW
    aux maturités clés.

    Retourne
    --------
    dict avec r_bspline_keys, r_gsw_keys, ecart_bps, rmse, mae, max_ecart
    """
    r_gsw_keys = np.interp(T_keys, T_fine, r_gsw_fine)
    ecart = r_bspline - r_gsw_keys          # en %
    ecart_bps = ecart * 100                 # en points de base

    return {
        'r_bspline': r_bspline,
        'r_gsw':     r_gsw_keys,
        'ecart_pct': ecart,
        'ecart_bps': ecart_bps,
        'rmse':      float(np.sqrt(np.mean(ecart ** 2))),
        'mae':       float(np.mean(np.abs(ecart))),
        'max_ecart': float(np.max(np.abs(ecart))),
    }
