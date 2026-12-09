# When Does Action Chunking Survive Feedback Calibration?

Chong Han · University of Pennsylvania

When a learned controller performs better by executing two planned actions before replanning, could a better feedback gain recover that improvement? This repository compares action chunks, calibrated static feedback, and a controller with one step of memory on partially observed linear systems.

## Main result

The two systems below differ only in the observed state's persistence, $e$. Each controller uses a predictor with horizon $H=10$, except the static oracle, which minimizes cost over all stable constant gains using the current observation. Lower stationary cost per physical step is better.

| Controller | $e=0$ | $e=1/3$ |
| --- | ---: | ---: |
| Replan every step | 161.919 | 509.742 |
| Execute two actions | 152.577 | 224.711 |
| Replan with half the original gain | 146.955 | 235.557 |
| Best stable static gain | 146.561 | 231.207 |
| Replan with learned observation and action history | 140.996 | 188.289 |

At $e=0$, halving the gain beats the chunk. At $e=1/3$, the chunk beats **every stable static gain** in this system. The signed difference, static oracle cost minus chunk cost, is −6.016 ± 0.007 and +6.497 ± 0.039, respectively. Intervals are pointwise 95% Student’s *t* intervals over 200 independent fits per system, each trained on 65,536 transitions. The learned history controller has the lowest mean cost in both cases.

## Reproduce the table and figures

From the repository root, create a Python 3.12 environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python experiments/horizon/table.py
python experiments/instantaneous/plot_steps.py
python experiments/horizon/plot_horizons.py
```

The table prints to the terminal. Each plotting command writes to the experiment’s `generated/figures/` directory using the included numerical results. To repeat the computation, see the [deployment simulations](experiments/instantaneous/), [horizon sweep](experiments/horizon/), or [predictor training from seeds](experiments/structural/#refit-and-audit).

### Figure 1 · Deployment cost

![Mean stage cost and one paired trajectory for stepwise replanning and two-action execution at both persistence values.](figures/figure-1.png)

The upper panels average 64 noise-matched rollouts per fit. The lower panels follow one paired trajectory. All panels show the first 60 physical steps.

### Figure 2 · Execution length and static calibration

![Stationary cost for execution lengths one through ten in each system and the signed static-oracle gap for two-action execution.](figures/figure-2.png)

Each fitted predictor supplies all ten execution lengths. Two actions minimize cost among those ten for every fit in this experiment. The bottom panel compares that choice with the static oracle. A positive gap favors the chunk.

## Repository guide

| Path | Contents |
| --- | --- |
| [experiments/instantaneous](experiments/instantaneous/) | Paired rollout analysis for Figure 1 |
| [experiments/horizon](experiments/horizon/) | Stationary costs, horizon sweep, and Figure 2 |
| [experiments/inputs](experiments/inputs/) | Fitted controllers and model specifications shared by the deployment experiments |
| [experiments/rollout](experiments/rollout/) | Simulation, covariance benchmarks, and rollout checks |
| [experiments/population](experiments/population/) | Population controller comparisons |
| [experiments/learning](experiments/learning/) and [experiments/structural](experiments/structural/) | Finite-data learning experiments and static-oracle calculations |
| [Earlier experiments](experiments/HISTORICAL.md) | Predictor, identification, calibration, and symbolic studies |

The theoretical comparison treats a delayed-input family ($CB=0$) at sufficiently large coupling. The figures and table use a direct input effect ($CB=1$), coupling 10, and hidden-state persistence $2/3$. The history controller uses the current observation, preceding observation, and preceding action.

Figure styling adapts Chen Liu’s *figures4papers* under CC BY-NC 4.0. [Attribution and license](third_party/figures4papers/)
