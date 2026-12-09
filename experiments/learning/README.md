# Learning with delayed input

At $CB=0$, fit a current-observation predictor and a history predictor on the same trajectories. Two hundred independent trajectories per persistence value supply nested budgets of 256, 1,024, 8,192, and 65,536 transitions.

From this directory, plot the archived success rates and conditional cost summaries.

```bash
python plot_learning.py
```

To regenerate the predictors and audit costs, stability, and seed records, allow about 430 MB of disk space.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python learned_study.py
python audit_learning.py
```

The ordering probabilities count every fit, including unstable controllers. The cost medians and interquartile ranges use stable fits. See [protocol.json](protocol.json) for the eight prespecified events and their simultaneous confidence intervals.
