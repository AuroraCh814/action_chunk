# Identification and feedback calibration

These experiments compare retaining an estimator state, executing two actions before replanning, and recalibrating a static feedback gain. Run the commands below from this directory with NumPy, SciPy, and Matplotlib installed.

| Directory | Experiment | Main output |
| --- | --- | --- |
| [matched_memory](matched_memory) | Fit an order-two innovations model to observed inputs and outputs on 12 plants. Compare resetting and carrying the same estimator at execution lengths 1 and 2. | `analysis/all_cells_pairs.csv` |
| [static_certificate](static_certificate) | Use rational arithmetic to certify the cost of the unchanged two-action controller and isolate the optimal static gain on one delayed-input plant. | `analysis/exact_chunk_certificate.json` |
| [model_calibration](model_calibration) | Select a static gain on each fitted model, then evaluate it on the physical plant against the original controllers. | `results/summary.json` |

## Population and implementation checks

```sh
python matched_memory/experiment/run_step13.py --preflight
python matched_memory/experiment/run_step13.py --population
python matched_memory/validation/independent_validate.py
python static_certificate/analysis/exact_chunk_certificate.py
python static_certificate/analysis/static_audit.py
python static_certificate/validation/validate_step14a.py
```

For the delayed-input example, the exact chunk cost is approximately 16.065856 and the optimal static cost is approximately 15.297247. The last command compares both calculations with a Lyapunov solve and writes the gain–cost curve to `static_certificate/figures/`.

## Calibration from fitted models

```sh
python model_calibration/analysis/select_gains.py
python model_calibration/analysis/evaluate_calibration.py
python model_calibration/validation/population_check.py
python model_calibration/validation/independent_audit.py
```

`model_calibration/reference/` contains the 1,000 fitted models and comparator costs for the delayed-input plant, covering 200 paired repetitions at five training budgets. Gain selection reads only the fitted models. Evaluation reports the number of stable controllers, paired wins, and cost summaries among stable controllers at each budget.

## Full matched-memory study

```sh
python matched_memory/experiment/run_step13.py --population
python matched_memory/experiment/run_step13.py --workers 4
python matched_memory/analysis/analyze_step13.py
python matched_memory/validation/independent_summary_audit.py
```

The runner generates 2,400 seeded trajectories, evaluates eight controllers at each of five training budgets, and resumes completed replicates under `matched_memory/experiment/replicates/`. The study shares plant definitions and direct-predictor baselines with [predictor_studies](../predictor_studies/mpc_step11/experiment/step11_core.py). The protocol and source fingerprints are recorded in [experiment_manifest.json](matched_memory/experiment_manifest.json).
