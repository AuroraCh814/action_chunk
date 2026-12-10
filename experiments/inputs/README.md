# Paper experiment inputs

| File | Contents |
| --- | --- |
| `selected_fits.npz` | The 400 fits used for Table 1 and Figures 1 and 3, 200 at each persistence value with $\beta=1$ and 65,536 training transitions. Each row retains both direct predictors, planner gains, and regression diagnostics. |
| `archived_controller_results.json` | Controller costs and stability diagnostics for the full four-plant training experiment, including both training budgets. |
| `population_results.json` | Population costs and stability diagnostics for two persistence values and five input coefficients. |
| `static_certificates.json` | Exact bounds on the optimum over stable static gains for the ten population cases. |

To refit the predictors, verify the static certificates, and reproduce the selected rows, follow the [structural experiment](../structural/).

The nine-budget training study for Figure 2 has a separate [protocol and reproduction guide](../learning_budget/).
