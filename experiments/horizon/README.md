# Execution length and static calibration

Figure 2 evaluates execution lengths 1 through 10 on the same full OLS fit at prediction horizon 10. Each of the two systems has 200 fits trained on 65,536 transitions. The objective is stationary mean cost per physical step, averaged over all execution phases.

Run from this directory.

```sh
python plot_horizons.py
```

The plot reads `summary.json` and writes Figure 2, the calibration table and plotted values in `generated/figures/`. Panel (c) shows the static oracle cost minus the two-action cost, paired within fit. The [per-fit CSV](data/controller_costs.csv) contains all 5,200 controller outcomes.

To recompute the stationary costs, finite-time covariance predictions and matched rollouts, run

```sh
python run_horizons.py
python plot_horizons.py --recomputed
```

The rollout check uses 64 evaluation paths per fit, each lasting 2,520 physical steps. All 13 controllers use the same disturbances within a path. The independent evaluator retains the planning observation in a three-dimensional physical-time state. To compare it with the cycle-based solver and check the reported means and paired intervals, run

```sh
python audit/independent_periodic.py
python audit/check_main_results.py
python audit/check_summary.py
```

The full experiment and its checks write to `generated/`. The [shared inputs](../inputs/) contain the original fitted matrices, population costs and static-gain certificates.
