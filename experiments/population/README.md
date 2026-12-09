# Population calibration

The population experiment compares the first planned action, a two-action chunk, a half-gain controller, and a history controller under delayed input ($CB=0$). It evaluates 61 persistence values at each coupling $c \in \{3,10,30\}$ and one separate reference case.

From this directory, regenerate the costs, check all controller realizations, and plot the gap across the grid.

```bash
python population_study.py
python audit.py
python plot_regimes.py
```

`population_results.json` contains one row per system. Its lower and upper static-gap bounds come from an analytic floor and a feasible gain. An interval containing zero leaves the ordering unresolved.
