# Execution length and static calibration

Figure 1 compares execution lengths 1 through 10 with the globally optimal static gain. Each execution length uses a prefix of the same fitted plan at prediction horizon 10. The two systems differ in observed-state persistence, with 200 independent fits per system and 65,536 training transitions per fit. The objective is stationary mean cost per physical step, averaged over execution phases.

Run from this directory.

```sh
python plot_horizons.py
python table.py
```

The plot reads `summary.json` and writes Figure 1, Table 1 and the plotted values in `generated/figures/`. The two panels use separate vertical scales. Bars give pointwise 95% Student’s *t* intervals across fits. The table command independently computes the four controller rows and their paired differences from the [per-fit CSV](data/controller_costs.csv).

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
