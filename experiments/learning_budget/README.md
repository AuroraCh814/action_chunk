# Training size and feedback calibration

Figure 2 measures how two paired cost differences change with the number of training transitions. The first is the original controller’s cost minus the two-action chunk’s cost. The second is the best stable static controller’s cost minus the chunk’s cost. A positive gap favors the chunk.

## Plot the published results

Run from the repository root with the dependencies in [requirements.txt](../../requirements.txt).

```bash
python experiments/learning_budget/plot_learning_budget.py
```

The script reads the [36 system-by-budget summaries](data/summary.json) and [population benchmarks](../inputs/population_results.json). It writes the figure in PNG, PDF, and SVG, plus all 72 plotted values, under `experiments/learning_budget/generated/figures/`.

Each system has 200 independent trajectories. The nine budgets from 256 to 65,536 transitions are nested prefixes of each trajectory. Lines show paired medians and shading gives the empirical interquartile range. The original-controller comparison requires both fitted controllers to be stable. The static comparison requires a stable chunk. Diamonds mark the population regression gaps. The lower-right panel uses a symmetric logarithmic scale with a linear region from −10 to 10.

## Table 2 · Unstable controllers

Each triplet gives the number of unstable controllers out of 200 fits in the order **original, chunk, half gain**. At every tested budget from 1,024 through 65,536, all three controllers were stable for every fit.

| Observed persistence $e$ | Input coefficient $\beta$ | 256 transitions | 512 transitions |
| ---: | ---: | ---: | ---: |
| 0 | −1 | 0, 0, 0 | 0, 0, 0 |
| 0 | +1 | 1, 0, 0 | 0, 0, 0 |
| 1/3 | −1 | 18, 13, 2 | 2, 2, 0 |
| 1/3 | +1 | 9, 4, 2 | 3, 0, 0 |

## Refit the predictors and check the results

```bash
python experiments/learning_budget/run_learning_budget.py
OPENBLAS_NUM_THREADS=1 python experiments/learning_budget/audit_learning_curve.py
python experiments/learning_budget/plot_learning_budget.py --recomputed
```

The four systems combine observed-state persistence $e\in\{0,1/3\}$ with input coefficient $\beta\in\{-1,1\}$. The prediction horizon is 10. The run regenerates 800 trajectories from the [protocol](protocol.json), checks their [recorded hashes](data/trajectory_sha256.csv), and evaluates all nine budgets. Generated fits, per-controller costs, stability flags, and summaries are saved under `generated/`. Allow about 150 MB of temporary disk space.

The independent audit reconstructs planner maps and stationary costs, checks every cell summary and all ten static-oracle certificates, and repeats direct least-squares fits on 12 trajectories. The full outputs also retain a learned-history controller as a supplementary comparison.

The run checks both overlapping budgets against the [archived controller costs](../inputs/archived_controller_results.json). If you have also run the [structural experiment](../structural/), pass `--structural-fits experiments/structural/fits.npz` to the training command to compare all 1,600 overlapping sets of regression and planning matrices.
