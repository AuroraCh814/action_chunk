# When Does Action Chunking Survive Feedback Calibration?

Chong Han · University of Pennsylvania

If executing two planned actions costs less than replanning after every action, can a better feedback gain recover the improvement? We hold the learned predictor and planning horizon fixed and compare its two-action chunk with every stable constant gain acting on the current observation.

## Main result

At zero observed-state persistence ($e=0$), halving the original feedback gain beats the chunk. Changing only the persistence to $e=1/3$ changes the outcome. The chunk costs **2.81% less than the best stable static gain**.

| Controller | Cost at $e=0$ | Cost minus chunk | Cost at $e=1/3$ | Cost minus chunk |
| --- | ---: | ---: | ---: | ---: |
| Replan every step | 161.919 ± 0.119 | 9.342 ± 0.113 | 509.742 ± 2.552 | 285.031 ± 2.545 |
| Execute two actions | 152.577 ± 0.007 | 0 | 224.711 ± 0.039 | 0 |
| Replan with half the original gain | 146.955 ± 0.009 | **−5.622 ± 0.015** | 235.557 ± 0.054 | 10.846 ± 0.060 |
| Best stable static gain (oracle) | 146.561 | −6.016 ± 0.007 | 231.207 | **6.497 ± 0.039** |

Table 1 reports stationary cost per physical step at horizon $H=10$ and direct input coefficient $CB=1$. Each system has 200 independent predictor fits, each trained on 65,536 transitions. The ± values are pointwise 95% *t* interval half-widths. Differences are paired within fit. The theoretical comparison treats a delayed-input family ($CB=0$) at sufficiently large coupling.

## Reproduce the table and figures

Run from the repository root with Python 3.12. The plotting commands use the included numerical results and write to the corresponding experiment’s `generated/` directory.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python experiments/horizon/table.py
python experiments/horizon/plot_horizons.py
python experiments/learning_budget/plot_learning_budget.py
python experiments/instantaneous/plot_steps.py
python experiments/verification/plot_regime_map.py
```

### Figure 1 · Execution length and static calibration

![Mean stationary cost for execution lengths one through ten against the static oracle, shown separately at each persistence value.](figures/figure-1.png)

Two actions minimize cost among the ten tested lengths for all 400 fits. At $e=1/3$, lengths two through ten improve on stepwise replanning, but only two actions beat the static oracle in mean cost. [Horizon sweep](experiments/horizon/)

### Figure 2 · How much training data does the chunk need?

![Four panels show the paired cost improvement over stepwise replanning and over the static oracle as training data grows, for both persistence values and both signs of the direct input effect.](figures/figure-2.png)

The top row compares the chunk with stepwise replanning. The bottom row compares it with the static oracle. Positive gaps favor the chunk. Lines are medians and shading is the interquartile range across stable pairs. At $e=1/3$, the median oracle gap first becomes positive at 1,024 transitions for $CB=+1$ and 2,048 for $CB=-1$ on the tested grid. At 65,536 transitions, all 200 fitted chunks beat the oracle in each case. [Training protocol, refitting, and stability counts](experiments/learning_budget/)

### Figure 3 · Deployment cost over time

![Mean stage costs and individual paired trajectories during the first 60 physical steps, for replanning every step and executing two actions.](figures/figure-3.png)

Both controllers start from zero and receive identical noise on each paired rollout. The upper panels average 64 paths per fit across 200 fits. The lower panels show a single pair whose costs cross even when the chunk has lower long-run cost. [Deployment simulation](experiments/instantaneous/)

<details>
<summary>Appendix Figure 4 · Calibration across 183 systems</summary>

![Classifications by observed persistence and coupling for 183 sampled systems.](figures/regime-map.png)

A feasible static gain beats the chunk in 151 systems. The chunk beats the static lower bound in 22. The bounds leave 10 unresolved. The chunk improves on stepwise replanning in all 183. [Regime map and independent checks](experiments/verification/)

</details>

## Repository guide

| Path | Contents |
| --- | --- |
| [experiments/horizon](experiments/horizon/) | Execution-length sweep and Table 1 |
| [experiments/learning_budget](experiments/learning_budget/) | Four systems, nine nested training sizes, and 7,200 fitted predictors |
| [experiments/instantaneous](experiments/instantaneous/) and [experiments/rollout](experiments/rollout/) | Paired deployment simulations and covariance checks |
| [experiments/verification](experiments/verification/) | Independent mathematical and empirical checks and the appendix regime map |
| [experiments/inputs](experiments/inputs/) and [experiments/structural](experiments/structural/) | Saved fits, refitting from seeds, and static-oracle certificates |
| [experiments/population](experiments/population/), [experiments/learning](experiments/learning/), and [earlier experiments](experiments/HISTORICAL.md) | Population calculations, delayed-input learning, and supporting studies |

Figure styling adapts Chen Liu’s *figures4papers* under CC BY-NC 4.0. [Attribution and license](third_party/figures4papers/)
