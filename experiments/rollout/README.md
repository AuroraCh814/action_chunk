# Paired physical-time rollouts

This experiment runs five controllers from zero initial state for 2,000 steps on the two $\beta=1$ systems. Each of the 400 fitted predictor pairs receives 64 evaluation trajectories. Controllers within a trajectory share the process and observation noise. The reported intervals average the 64 rollouts within each fit before comparing fits.

From this directory, check the saved fits, run the deployment simulations, and independently verify costs and a sampled trajectory.

```bash
python audit/population_check.py
python audit/check_archived_fits.py
python run_rollouts.py
python audit/check_rollouts.py
python plot_rollouts.py
```

`data/rollout_case0.npz` and `data/rollout_case1.npz` contain the cluster means, exact finite-time covariance costs, final trial costs, and one saved state/output/action path. The plots in `figures/` show running and cumulative costs and the paired differences against the chunk.
