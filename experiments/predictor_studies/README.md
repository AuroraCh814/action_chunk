# Predictor and observation-history experiments

These earlier experiments vary execution length, retained observation history, and training-set size in partially observed linear systems. They use several plant families and predictor designs. The [repository overview](../../README.md) identifies the experiments behind the feedback-calibration figures.

| Study | Question | Starting point |
| --- | --- | --- |
| 1–4 | How does executing a fixed plan change finite-time and stationary cost? What changes when a predictor uses more observations? | [Covariance checks](validate_lemma.py) · [Population history](population_history.py) |
| 5–7 | When can a longer execution interval compensate for estimation error? How does finite-data training affect the comparison? | [Cost decomposition](step5_mechanism.py) · [Estimator comparison](step6a_estimators.py) · [Trajectory experiment](mpc_step7/reproduce_step7.py) |
| 8–10B | How much predictor uncertainty preserves the sign of a cost difference? | [Scalar certificate](mpc_step8/step8_certificate.py) · [Paired gap](mpc_step9/step9_paired_gap.py) · [Second-order analysis](mpc_step9c/step9c_second_order.py) · [Selection rule](mpc_step10a/step10a_selector.py) |
| 11–12B | How do two-action execution and a short-history predictor compare with stepwise replanning and a longer history? | [Shared training data](mpc_step11/experiment/run_step11.py) · [Population bound](mpc_step12a/experiment/step12a_population.py) · [Learned-controller evaluation](mpc_step12b/experiment/step12b_evaluate.py) |
| 12C–12G | How do planner sensitivity, covariance response, and history length affect finite-sample cost bounds? | [Planner geometry](mpc_step12c/planner/row_geometry.py) · [Response geometry](mpc_step12d/planner/response_geometry.py) · [Paired costs](mpc_step12e/diagnostics/paired_cost_audit.py) · [Signed bound](mpc_step12f/control/signed_cost_bound.py) · [History sweep](mpc_step12g/population/history_population.py) |
| 12H–12I | Does a population calculation predict the observed preference between histories on held-out fits? | [History experiment](mpc_step12h/experiment/run_step12h.py) · [Population prediction](mpc_step12i/statistics/predict_history_gap.py) · [Held-out experiment](mpc_step12i/experiment/run_step12i.py) |

## Quick checks

Use NumPy and SciPy for the numerical checks. The plots use Matplotlib, and the symbolic and high-precision checks use SymPy and mpmath. From the repository root, run

```bash
cd experiments/predictor_studies
python validate_lemma.py
python validate_step4b.py
python mpc_step12h/theory/validate_signed_diagnostics.py
python mpc_step12i/experiment/run_step12i.py --preflight
```

The first two commands compare independent covariance and cost calculations. The third tests the signed decomposition on 240 perturbations of 16 population controllers. The last checks trajectory generation and nine explicit window-scatter calculations.

## Reproduce a study

For the comparison of histories 6 and 8, run the following from this directory. The first command fits predictors on 200 trajectories per plant at five nested budgets. Results are written under `mpc_step12i/experiment/`. The analysis summarizes paired costs, and the plot compares the population prediction with the mean difference across fitted controllers.

```bash
python mpc_step12i/experiment/run_step12i.py --workers 4
python mpc_step12i/analysis/analyze_step12i.py
python mpc_step12i/plot_results.py
```

The numerical inputs include the recorded population controllers and the predictions computed before held-out training. The population prediction retains its original SHA-256 digest. The protocol digest identifies the public copy, whose goal and scope descriptions were shortened. [Input checksums](mpc_step12i/experiment_release.json)

To regenerate population predictions separately, run [the population calculation](mpc_step12i/statistics/predict_history_gap.py) in a second checkout. Floating-point library differences can change a regenerated file's checksum.

For studies 11–12B, generate the common training records and population results before evaluating fitted-controller bounds.

```bash
python mpc_step11/experiment/run_step11.py
python mpc_step12a/experiment/step12a_population.py --run
python mpc_step12b/experiment/step12b_evaluate.py
```

Later validation and plotting scripts read the results written by their corresponding experiment and earlier numbered studies. Full training sweeps regenerate replicate arrays from their recorded seeds and can take substantially longer than the quick checks.
