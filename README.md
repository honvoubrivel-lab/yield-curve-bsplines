# Lissage de Courbe de Taux par Optimisation Quadratique

B-splines cubiques, pénalisation de courbure et contraintes économiques.

## Structure

```
projet_yc/
├── src/
│   ├── __init__.py
│   ├── data.py          # Collecte FRED
│   ├── bsplines.py      # Φ, Ω, matrices de contraintes
│   ├── optimization.py  # LOO-CV, GCV, SLSQP
│   ├── gsw.py           # Modèle Svensson / Fed
│   └── plots.py         # Toutes les figures
├── figures/             # Figures générées
├── main.py              # Pipeline complet
├── tests.py             # Tests unitaires
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Utilisation

```bash
python main.py --api_key VOTRE_CLE_FRED
python main.py --api_key VOTRE_CLE_FRED --date 2026-05-08
```

## Tests

```bash
python tests.py
```

## Résultats (8 mai 2026)

| Métrique | Valeur |
|---|---|
| λ\* LOO-CV | 1.0985 |
| RMSE fit | 0.0203% |
| RMSE vs Fed GSW | 0.0744% |

## Références

- de Boor (1978), Reinsch (1967), Wahba (1990)
- Gürkaynak, Sack & Wright (2007)
- Fisher, Nychka & Zervos (1995)
