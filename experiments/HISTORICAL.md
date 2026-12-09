# Earlier experiments and mathematical checks

The studies below track how observation history, identification error, and delayed actuation enter the action-chunking comparison. Run the commands from the repository root after installing the Python dependencies.

| Study | Question | Entry point |
| --- | --- | --- |
| Predictor studies (1–12I) | How do the execution length and the estimator's observation history change the stationary cost? | [Model-specific guides and scripts](predictor_studies/README.md) |
| Identification and calibration (13–14B) | How do learned predictors compare across controller structures and feedback gains? | [Identification experiments](identification/README.md) |
| Fixed attenuation (14C) | When can scaling the first action recover a chunk's improvement? | [Symbolic cost identities](population_calibration/validate_symbolic.py) |
| Observed-state persistence (14D) | Can a two-action chunk outperform every stabilizing static gain at a specified plant? | [Exact rational certificate](persistence/finite_exact.py) |
| Learned history (14E) | Can a predictor fitted to the previous observation and input improve on a two-action chunk at that plant? | [Training and evaluation](learned_separation/run_experiment.py) |
| Full-state LQR (15) | How does prescribed error in the rollout model change stationary cost and state energy? | [Deterministic sensitivity study](full_state_lqr/core_study.py) |
| Common hidden-state pole (16) | Which strict cost margins hold at the two persistence endpoints for the same hidden-state pole? | [Exact limiting margins](common_pole/common_pole_corollary_check.py) |

## Population certificates

The following deterministic checks require SymPy. The common-pole calculation uses Python's standard library. Each writes its results to an adjacent `outputs/` directory.

```sh
python experiments/population_calibration/validate_symbolic.py
python experiments/persistence/finite_exact.py
python experiments/learned_separation/population_exact.py
python experiments/common_pole/common_pole_corollary_check.py
```

The persistence certificate uses $a=e=1/2$, $c=10$, and $H=10$. The learned-history calculation reads the rational two-action cost from [the reference values](learned_separation/structural_finite_exact_results.json). The persistence script regenerates these values independently. The common-pole check uses $a=2/3$ and compares $e=0$ with $e=1/3$ in the large-coupling limit.

## Learned-history experiment

At $a=e=1/2$, the [training protocol](learned_separation/protocol.json) fixes 200 independent trajectories and four nested training budgets of 256, 1,024, 8,192, and 65,536 transitions. The estimator fits unrestricted ordinary least squares to observed input and output sequences. The plant model supplies stationary evaluation costs. The run writes approximately 200 MiB of trajectory arrays plus fit and summary files.

```sh
python experiments/learned_separation/run_experiment.py
python experiments/learned_separation/summarize.py
python experiments/learned_separation/independent_run_audit.py
```

The summary writes the complete per-fit outcomes, event counts, simultaneous confidence intervals, and learning curves to `learned_separation/outputs/results/`. The audit regenerates inputs from seeds, compares fits against independent least-squares solutions, and checks controller stability and cost.

## Full-state LQR experiment

The [grid](full_state_lqr/protocol.json) varies the nominal dynamics and input matrices on three fully observed plants. The scripts evaluate 600 plant, error, and execution-length combinations and generate phase-averaged costs and state-energy curves.

```sh
python experiments/full_state_lqr/scalar_check.py
python experiments/full_state_lqr/core_study.py
python experiments/full_state_lqr/plot_exact_model.py
```
