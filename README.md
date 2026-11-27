# F1 Las Vegas GP Lineup Optimiser: MTA Data Series 2026

**1st place, MTA Data Series 2026 F1 Case Competition (University of Toronto).** Solo entry by Kayna Mufidah (team "okay").

The case: pick exactly three drivers for the 2026 Las Vegas Grand Prix to get the most points per dollar spent.

$$
\text{ratio} = \frac{\text{pts}_1 + \text{pts}_2 + \text{pts}_3}{\text{price}_1 + \text{price}_2 + \text{price}_3}
$$

Prices are in millions of dollars, so the ratio is points per \$1M.

## Result

|             | Lineup                                          | Cost | Ratio                                         |
| ----------- | ----------------------------------------------- | ---- | --------------------------------------------- |
| Forecast    | Antonelli + Lawson + Lindblad                   | \$4M | 4.85 expected (#1 of 1,330 lineups)           |
| Actual race | Antonelli P4 (12 pts), Lawson P14, Lindblad DNF | \$4M | **3.00, 5th of 1,330 lineups (top 1%)** |

## Approach

1. **Data staging.** Race results from 2010 onward, re-scored with the current points table so seasons are comparable. Joins use `driverId` (2026 car numbers don't match the price file), positions are normalised by field size, and street circuits are flagged.
2. **Features (pre-race only, no leakage).** Every feature uses only earlier races. They are recent driver form (EWMA points, finishing and grid position), car strength (constructor's weighted points), retirement rate, experience, history at this circuit and on street circuits, and driver form net of the car. Long-run form (30%) and car strength (24%) carry most of the model's weight.
3. **Model.** LightGBM regression on finishing position, checked with a walk-forward backtest over the 44 races of 2025–26 (retrained before every race, never shuffled).
4. **Uncertainty.** 20,000 Monte Carlo races built by bootstrapping the backtest's real errors (Efron, 1979), so crashes and DNFs are in the distribution instead of assumed away.
5. **Optimiser.** All C(21, 3) = 1,330 lineups are scored on each simulated race, which keeps team-mate correlation. Each lineup gets its expected ratio and Markowitz-style risk measures (10th percentile, P(zero), mean/sd).
6. **Benchmark.** Eight other methods from the literature, run on the same backtest: Elo, Plackett–Luce, Bell et al. (2016), van Kesteren & Bergkamp, a Kalman-filter state-space model and an ensemble. 8 of the 9 pick the same lineup, so the decision doesn't hinge on one model. Ours had the highest realised 2026 ratio (5.99).

## Repository layout

```
MTA DA Datasets/datasets/   Case data: results, races, circuits, qualifying, pit stops, prices, ...
analysis/                   Python scripts, output CSVs and figures/
presentation/               Final slide deck (HTML + PDF)
website/                    "Lineup Lab": interactive lineup calculator + demo video
```

| Script                                                     | What it does                                                           |
| ---------------------------------------------------------- | ---------------------------------------------------------------------- |
| `analysis/explore.py`                                    | First look at the data and the 2026 races                              |
| `analysis/eda.py`                                        | Data quality checks, exploratory analysis, figures 01–05              |
| `analysis/model.py`                                      | Feature engineering, LightGBM, backtest, Monte Carlo, lineup optimiser |
| `analysis/compare_models.py`                             | Benchmark models M0–M7, figure 06                                     |
| `analysis/statespace_model.py`                           | State-space / Kalman filter model (M8)                                 |
| `analysis/risk_aware.py`, `analysis/stress_test.py`    | Risk-adjusted lineups and stress tests                                 |
| `analysis/post_race.py`                                  | Compares the forecast with the actual race                             |
| `analysis/build_report_simple.py`                        | Builds the methodology PDF                                             |
| `analysis/export_web_data.py`, `website/build_site.py` | Export model output and build the Lineup Lab page                      |

## Reproduce

Python 3.13 with pandas, NumPy, SciPy, scikit-learn, LightGBM 4.6, matplotlib and reportlab:

```bash
pip install pandas numpy scipy scikit-learn lightgbm matplotlib reportlab
```

Run from the repository root:

```bash
python analysis/eda.py
python analysis/model.py
python analysis/compare_models.py
python analysis/statespace_model.py
python analysis/post_race.py
```

## Lineup Lab

Open [`website/Las_Vegas_Lineup_Lab.html`](website/Las_Vegas_Lineup_Lab.html) in a browser, pick any three drivers, and see the predicted point-to-cost ratio with a per-driver breakdown. A one-minute walkthrough is in [`website/Lineup_Lab_Demo.mp4`](website/Lineup_Lab_Demo.mp4).

![Lineup Lab screenshot](website/lineup_lab_screenshot.jpg)

## Further reading

- Final presentation: [`presentation/Team_okay_Final_Presentation.pdf`](presentation/Team_okay_Final_Presentation.pdf)
