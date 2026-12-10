"""Check the values plotted in the horizon and training-budget figures."""

from pathlib import Path
import csv
import json
from fractions import Fraction
import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from scipy.stats import t

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
OUT = HERE / "generated"
OUT.mkdir(exist_ok=True)
L = json.loads((OUT / "learning_recomputation.json").read_text())
cells = {(r["e"], r["beta"], r["N"]): r for r in L["budget_cells"]}
max_quantile_error = 0.0
max_reference_error = 0.0
rawpop = []
comparisons = {
    "original_minus_chunk": "delta_quantiles",
    "static_lower_minus_chunk": "gamma_quantiles",
}
expected_budget_points = {(*cell, comparison) for cell in cells for comparison in comparisons}
with (EXPERIMENTS / "learning_budget" / "generated" / "figures" / "plotted_values.csv").open(
    newline=""
) as file:
    budget_points = list(csv.DictReader(file))
observed_budget_points = {
    (float(r["e"]), float(r["beta"]), int(r["N"]), r["comparison"]) for r in budget_points
}
assert len(budget_points) == len(expected_budget_points) == 72
assert observed_budget_points == expected_budget_points
certificates = json.loads((EXPERIMENTS / "inputs" / "static_certificates.json").read_text())["cases"]
static_floor = {
    (float(Fraction(x["e_exact"])), float(Fraction(x["beta_exact"]))): x["J_static_lower"]
    for x in certificates
}
for r in budget_points:
    e, b, N = float(r["e"]), float(r["beta"]), int(r["N"])
    c = cells[e, b, N]
    key = comparisons[r["comparison"]]
    error = max(abs(float(r[name]) - val) for name, val in zip(["q25", "median", "q75"], c[key]))
    max_quantile_error = max(max_quantile_error, error)
    assert (
        int(r["finite_stable_count"])
        == c["delta_valid" if key == "delta_quantiles" else "gamma_valid"]
    )
    assert int(r["total_trajectories"]) == 200
    A = np.array([[e, 10.0], [0, 2 / 3]])
    B = np.array([b, 1.0])
    C = np.array([1.0, 0.0])
    S = solve_discrete_lyapunov(A, np.eye(2) + np.outer(B, B))
    Gz = np.array([C @ np.linalg.matrix_power(A, h) @ S @ C / (C @ S @ C + 1) for h in range(1, 11)])
    Gu = np.zeros((10, 10))
    for i in range(10):
        for j in range(i + 1):
            Gu[i, j] = C @ np.linalg.matrix_power(A, i - j) @ B
    F = -np.linalg.solve(np.eye(10) + Gu.T @ Gu, Gu.T @ Gz)
    M = A + np.outer(B * F[0], C)
    P = solve_discrete_lyapunov(M, np.eye(2) + np.outer(B * F[0], B * F[0]))
    Jo = (P[0, 0] + 1) * (1 + F[0] ** 2)
    M0 = A + np.outer(B * F[0], C)
    M1 = A @ M0 + np.outer(B * F[1], C)
    d = A @ B * F[0] + B * F[1]
    Q = np.eye(2) + A @ A.T + np.outer(d, d)
    P = solve_discrete_lyapunov(M1, Q)
    P1 = M0 @ P @ M0.T + np.eye(2) + np.outer(B * F[0], B * F[0])
    Jc = ((1 + F[0] ** 2) * (P[0, 0] + 1) + P1[0, 0] + 1 + F[1] ** 2 * (P[0, 0] + 1)) / 2
    ref = Jo - Jc if key == "delta_quantiles" else static_floor[e, b] - Jc
    max_reference_error = max(max_reference_error, abs(ref - float(r["exact_regression_gap"])))
    if N == 256:
        rawpop.append(
            {
                "e": e,
                "beta": b,
                "comparison": key,
                "recomputed": ref,
                "displayed_reference": float(r["exact_regression_gap"]),
            }
        )
assert max_quantile_error < 1e-9 and max_reference_error < 1e-9
# Check the horizon means and pointwise intervals against the per-fit cost vectors.
horizon = EXPERIMENTS / "horizon" / "generated"
with (horizon / "figures" / "plotted_values.csv").open(newline="") as file:
    horizon_points = list(csv.DictReader(file))
expected_points = {(case, "prescribed", h) for case in (0, 1) for h in range(1, 11)}
expected_points.update((case, "oracle", 0) for case in (0, 1))
observed_points = set()
max_horizon_mean = 0.0
max_horizon_ci = 0.0
for case_index in (0, 1):
    with np.load(horizon / "data" / f"case{case_index}.npz") as data:
        vals = data["stationary_cost"]
    for point in horizon_points:
        if int(point["case"]) != case_index:
            continue
        assert int(point["stable_count"]) == 200
        controller = point["controller"]
        h = int(point["h"]) if controller == "prescribed" else 0
        observed_points.add((case_index, controller, h))
        values = vals[:, h - 1] if controller == "prescribed" else vals[:, 11]
        mean = values.mean()
        max_horizon_mean = max(max_horizon_mean, abs(float(point["mean"]) - mean))
        half = t.ppf(0.975, 199) * values.std(ddof=1) / np.sqrt(200)
        max_horizon_ci = max(
            max_horizon_ci,
            abs(float(point["ci_low"]) - (mean - half)),
            abs(float(point["ci_high"]) - (mean + half)),
        )
assert len(horizon_points) == len(expected_points) and observed_points == expected_points
assert max_horizon_mean < 1e-9 and max_horizon_ci < 1e-9
out = {
    "max_learning_quantile_abs_error": max_quantile_error,
    "max_exact_regression_reference_abs_error": max_reference_error,
    "max_horizon_mean_abs_error": max_horizon_mean,
    "max_horizon_interval_abs_error": max_horizon_ci,
    "exact_reference_values": rawpop,
}
(OUT / "plotted_values_recomputation.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
