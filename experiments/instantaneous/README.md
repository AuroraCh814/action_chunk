# Deployment cost by execution phase

Figure 3 compares replanning at every physical step with executing two actions from the same plan. For each of 200 fitted predictors per system, both controllers start from zero state and experience the same 64 noise paths. The upper panels show mean stage cost with pointwise 95% Student’s *t* intervals across fits. The lower panels show the first paired path.

Run from this directory.

```sh
python plot_steps.py
```

The plot reads the first 60 recorded steps in `data/steps_case{0,1}.npz` and writes `generated/figures/instantaneous_cost.png`, PDF and SVG versions, and the companion two-step interval plot.

To replay all 2,000 steps from the fitted controllers and evaluation seeds, run

```sh
python analyze_steps.py
python plot_steps.py --recomputed
```

The replay checks the complete first path and reference costs for three fits at five recorded checkpoints. When the [full paired rollout](../rollout/) has been generated, it checks every fit and checkpoint instead. The two experiments reuse the same evaluation scenarios. The full replay outputs retain stage means, paired win frequencies and exact finite-time covariance predictions.
