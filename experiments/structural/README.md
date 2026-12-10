# Input coupling and feedback calibration

Set $B=(\beta,1)^\top$ and $C=(1,0)$. The population calculation varies $\beta$ over five values at both observed-state persistence endpoints. The learning experiment uses $\beta=\pm1$, 200 independent trajectories per plant, and nested budgets of 8,192 and 65,536 transitions.

## Check the static oracle and plot the archived results

From this directory, reproduce all ten exact static-cost certificates and verify them with an independent implementation.

```bash
python build_static_results.py --check
python audit_static.py
python plot_structural.py
python plot_endpoint_costs.py
python plot_orderings.py
```

The supplementary plots show population gaps, endpoint costs, and how often the fitted controllers satisfy the prespecified cost orderings. Figures 1 and 3 use the positive-coupling fits at 65,536 transitions. Figure 2 uses both signs and nine nested training sizes. [Paper figures](../../README.md#reproduce-the-table-and-figures)

## Refit and audit

Allow about 850 MB for the training trajectories and fit outputs. The protocol fixes every training seed.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python structural_study.py
python audit_structural.py
python select_paper_fits.py
```

The last command writes `selected_fits.npz` in this directory. It compares all arrays against the [400 paper fits](../inputs/selected_fits.npz), including the predictors, gains, and regression diagnostics.
