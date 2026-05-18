"""
data.py — Collecte des taux US Treasury via FRED
"""

import numpy as np
import pandas as pd


SERIES_IDS = {
    "1M":  "DGS1MO",
    "3M":  "DGS3MO",
    "6M":  "DGS6MO",
    "1Y":  "DGS1",
    "2Y":  "DGS2",
    "3Y":  "DGS3",
    "5Y":  "DGS5",
    "7Y":  "DGS7",
    "10Y": "DGS10",
    "20Y": "DGS20",
    "30Y": "DGS30",
}

MATURITES_ANNEES = {
    "1M": 1/12, "3M": 3/12, "6M": 6/12,
    "1Y": 1.0,  "2Y": 2.0,  "3Y": 3.0,
    "5Y": 5.0,  "7Y": 7.0,  "10Y": 10.0,
    "20Y": 20.0, "30Y": 30.0,
}


def fetch_treasury_yields(api_key: str,
                          start: str = "2026-05-01",
                          end: str   = "2026-05-08") -> tuple:
    """
    Télécharge les taux CMT US Treasury depuis FRED.

    Retourne
    --------
    T_obs : np.ndarray  — maturités en années (11,)
    r_obs : np.ndarray  — taux observés en %   (11,)
    date  : str         — date effective des données
    """
    try:
        from fredapi import Fred
    except ImportError:
        raise ImportError("Installez fredapi : pip install fredapi")

    fred = Fred(api_key=api_key)

    data = pd.DataFrame({
        label: fred.get_series(sid,
                               observation_start=start,
                               observation_end=end)
        for label, sid in SERIES_IDS.items()
    })

    row = data.dropna().iloc[-1]
    date = str(data.dropna().index[-1].date())

    T_obs = np.array([MATURITES_ANNEES[k] for k in SERIES_IDS])
    r_obs = row.values.astype(float)

    return T_obs, r_obs, date


def load_gsw_parameters(csv_path: str = "feds200628.csv") -> pd.DataFrame:
    """
    Charge le fichier des paramètres GSW de la Fed.
    Télécharge depuis federalreserve.gov si le fichier n'existe pas.
    """
    import os, requests

    if not os.path.exists(csv_path):
        url = "https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv"
        response = requests.get(url, timeout=30)
        with open(csv_path, "wb") as f:
            f.write(response.content)

    return pd.read_csv(csv_path, skiprows=9, index_col=0, parse_dates=True)
