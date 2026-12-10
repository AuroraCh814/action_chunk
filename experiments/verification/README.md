# Independent checks and finite-system regime map

Run these commands from the repository root after installing the [dependencies](../../requirements.txt). Results are written to `experiments/verification/generated/`.

## Checks using the included data

```bash
python experiments/verification/check_theory.py
python experiments/verification/check_oracle_regimes.py
python experiments/verification/plot_regime_map.py
python experiments/verification/replay_deployment.py
```

| Script | What it checks |
| --- | --- |
| `check_theory.py` | 35 symbolic and numerical checks of the cost identities, static optimality conditions, limiting gains, and finite-coupling examples. The boundary covariance formula is compared with a separate periodic realization for 200 scalar and multivariable systems. |
| `check_oracle_regimes.py` | Certifies the global static optimum for ten combinations of persistence and direct-input coefficient. Independently reconstructs the population predictor, chunk cost, feasible static cost, and analytic lower bound for all 183 sampled delayed-input systems. |
| `plot_regime_map.py` | Generates the [appendix regime map](../../figures/regime-map.png) from the [population costs](../population/population_results.json). Of the 183 systems, 151 admit a better static gain, 22 have chunk cost below the static lower bound, and 10 remain unresolved. |
| `replay_deployment.py` | Replays the first 60 steps of Figure 3 from the recorded random seeds and [400 fitted predictors](../inputs/selected_fits.npz). Checks each fit's 64-path mean and the first paired trajectory at every displayed step. |

## Recompute the empirical evidence

Generate the full numerical records, then run the independent checks. The training-budget and horizon plotting commands below use their saved summaries so that the plotted values can be checked against the new fits and simulated costs.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/learning_budget/run_learning_budget.py
python experiments/horizon/run_horizons.py
python experiments/rollout/run_rollouts.py
python experiments/instantaneous/analyze_steps.py
python experiments/learning_budget/plot_learning_budget.py
python experiments/horizon/plot_horizons.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/verification/check_experiments.py
python experiments/verification/check_plot_values.py
```

The empirical check reconstructs all 7,200 planner maps from their fitted predictor coefficients and evaluates the 21,600 original, chunk, and half-gain costs using a physical-step covariance realization. It independently repeats 36 least-squares fits on 12 seeded trajectories. It also recomputes Table 1, evaluates 4,000 plan prefixes, and checks deployment costs against the underlying paired rollouts.

The final script checks all 22 plotted horizon and oracle values for Figure 1 and all 72 training-budget points for Figure 2, including their uncertainty summaries and exact-regression references.
