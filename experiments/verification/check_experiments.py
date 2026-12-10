"""Independent covariance, training, and deployment checks for the main results.

Reads archived coefficients and trial data. Writes JSON reports under generated/.
Uses an augmented physical-step realization rather than archive cost routines.
"""

from pathlib import Path
import json
import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from scipy.stats import t
from numpy.lib.stride_tricks import sliding_window_view

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
OUT = HERE / "generated"
OUT.mkdir(exist_ok=True)
BUDGET = EXPERIMENTS / "learning_budget" / "generated"
HORIZON = EXPERIMENTS / "horizon" / "generated" / "data"


def dump(name, obj):
    def enc(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.generic):
            return v.item()
        raise TypeError(type(v))

    (OUT / name).write_text(json.dumps(obj, default=enc, indent=2, allow_nan=False) + "\n")


def ci(x):
    x = np.asarray(x)
    n = len(x)
    return {
        "n": n,
        "mean": float(x.mean()),
        "half": float(t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)),
    }


def phases(A, B, f):
    """State [x1,x2,held observation]. Noise [w1,w2,v]."""
    h = len(f)
    mats = []
    for j, k in enumerate(f):
        M = np.zeros((3, 3))
        M[:2, :2] = A
        G = np.zeros((3, 3))
        G[:2, :2] = np.eye(2)
        K = np.zeros(3)
        if j == 0:
            K[0] = k
            M[:2, 0] += B * k
            M[2, 0] = 1
            G[:2, 2] = B * k
            G[2, 2] = 1
            constant = 1 + k * k
        else:
            K[2] = k
            M[:2, 2] = B * k
            M[2, 2] = 1
            constant = 1.0
        R = np.outer(K, K)
        R[0, 0] += 1
        mats.append((M, G @ G.T, R, constant))
    return mats


def stationary(A, B, f):
    mats = phases(A, B, f)
    M = np.eye(3)
    Q = np.zeros((3, 3))
    for m, q, _, _ in mats:
        Q = m @ Q @ m.T + q
        M = m @ M
    rho = float(max(abs(np.linalg.eigvals(M))))
    if rho >= 1 or abs(rho - 1) <= 1e-10:
        return np.inf, rho, None
    S = solve_discrete_lyapunov(M, Q)
    values = []
    for m, q, r, d in mats:
        values.append(float(np.trace(r @ S) + d))
        S = m @ S @ m.T + q
    return float(np.mean(values)), rho, values


rows = json.loads((BUDGET / "controller_results.json").read_text())
archive = np.load(BUDGET / "fits.npz")
fits = {
    k: archive[k]
    for k in [
        "plant_index",
        "replicate_index",
        "N",
        "G_current",
        "F_current",
        "XtX_current",
        "XtY_current",
    ]
}
index = {
    (int(p), int(r), int(n)): i
    for i, (p, r, n) in enumerate(zip(fits["plant_index"], fits["replicate_index"], fits["N"]))
}
assert len(rows) == len(index) == 7200
recalc = {}
max_cost_rel = 0.0
max_rho_abs = 0.0
max_planner_abs = 0.0
max_normal_rel = 0.0
for row in rows:
    key = (row["plant_index"], row["replicate"], row["N"])
    i = index[key]
    G = fits["G_current"][i]
    Gu = G[:, 1:]
    F = -np.linalg.solve(np.eye(10) + Gu.T @ Gu, Gu.T @ G[:, :1])[:, 0]
    max_planner_abs = max(max_planner_abs, float(np.max(abs(F - fits["F_current"][i, :, 0]))))
    Gnormal = np.linalg.solve(fits["XtX_current"][i], fits["XtY_current"][i]).T
    max_normal_rel = max(max_normal_rel, float(np.max(abs(Gnormal - G)) / max(1, np.max(abs(G)))))
    A = np.array([[row["e"], 10], [0, 2 / 3]])
    B = np.array([row["beta"], 1.0])
    result = {}
    for name, coeff in [("original", F[:1]), ("chunk", F[:2]), ("half", F[:1] / 2)]:
        J, rho, p = stationary(A, B, coeff)
        result[name] = {"J": J, "rho": rho, "valid": bool(np.isfinite(J))}
        stored = row["J_" + name]
        assert np.isfinite(J) == np.isfinite(stored), (key, name, J, stored)
        assert bool(np.isfinite(J)) == (row["stable_" + name] and not row["unresolved_" + name]), (
            key,
            name,
        )
        if np.isfinite(J):
            max_cost_rel = max(max_cost_rel, abs(J - stored) / max(1, abs(stored)))
        max_rho_abs = max(max_rho_abs, abs(rho - row["rho_" + name]))
    recalc[key] = result
assert (
    max_cost_rel < 1e-9 and max_rho_abs < 1e-10 and max_planner_abs < 1e-12 and max_normal_rel < 1e-8
)
table = []
cells = []
for e in [0.0, 1 / 3]:
    rr = sorted(
        [r for r in rows if r["e"] == e and r["beta"] == 1 and r["N"] == 65536],
        key=lambda r: r["replicate"],
    )
    chunk = np.array([recalc[(r["plant_index"], r["replicate"], r["N"])]["chunk"]["J"] for r in rr])
    d = {"e": e, "controllers": {}}
    for name in ["original", "chunk", "half", "static"]:
        values = np.array(
            [
                (
                    (r["J_static_lower"] + r["J_static_upper"]) / 2
                    if name == "static"
                    else recalc[(r["plant_index"], r["replicate"], r["N"])][name]["J"]
                )
                for r in rr
            ]
        )
        d["controllers"][name] = {"cost": ci(values), "paired_gap": ci(values - chunk)}
    d["oracle_relative_improvement_percent"] = (
        100
        * d["controllers"]["static"]["paired_gap"]["mean"]
        / d["controllers"]["static"]["cost"]["mean"]
    )
    table.append(d)
for pi in range(4):
    for N in sorted(set(r["N"] for r in rows)):
        rr = [r for r in rows if r["plant_index"] == pi and r["N"] == N]
        assert len(rr) == 200
        Jo = np.array([recalc[(pi, r["replicate"], N)]["original"]["J"] for r in rr])
        Jc = np.array([recalc[(pi, r["replicate"], N)]["chunk"]["J"] for r in rr])
        lo = rr[0]["J_static_lower"]
        hi = rr[0]["J_static_upper"]
        vp = np.isfinite(Jo) & np.isfinite(Jc)
        vc = np.isfinite(Jc)
        delta = Jo[vp] - Jc[vp]
        gamma = (lo + hi) / 2 - Jc[vc]
        cells.append(
            {
                "plant_index": pi,
                "e": rr[0]["e"],
                "beta": rr[0]["beta"],
                "N": N,
                "delta_valid": int(vp.sum()),
                "gamma_valid": int(vc.sum()),
                "delta_quantiles": np.quantile(delta, [0.25, 0.5, 0.75]),
                "gamma_quantiles": np.quantile(gamma, [0.25, 0.5, 0.75]),
                "strict_static_win_count": int(
                    np.sum(vc & ((lo - Jc) > 1e-9 * np.maximum(1, np.maximum(abs(lo), abs(Jc)))))
                ),
                "oracle_beats_all_finite_chunks": bool(np.all(hi < Jc[vc])),
                "unstable": {
                    name: sum(not recalc[(pi, r["replicate"], N)][name]["valid"] for r in rr)
                    for name in ["original", "chunk", "half"]
                },
            }
        )
manifest = json.loads((BUDGET / "seed_manifest.json").read_text())
assert len(manifest) == 800 and len({tuple(x["seed_sequence"]) for x in manifest}) == 800
assert all(sum(x["plant_index"] == p for x in manifest) == 200 for p in range(4))
assert all(
    len({r["replicate"] for r in rows if r["plant_index"] == p and r["N"] == N}) == 200
    for p in range(4)
    for N in sorted(set(r["N"] for r in rows))
)

# Recreate representative actual training data and solve raw, unscaled least squares.
fresh = []
for pi, e, beta in [(0, 0.0, -1.0), (1, 0.0, 1.0), (2, 1 / 3, -1.0), (3, 1 / 3, 1.0)]:
    A = np.array([[e, 10.0], [0, 2 / 3]])
    B = np.array([beta, 1.0])
    Q = np.eye(2) + np.outer(B, B)
    L = np.linalg.cholesky(solve_discrete_lyapunov(A, Q))
    for rep in [0, 99, 199]:
        rng = np.random.default_rng(np.random.SeedSequence([2026110403, pi, rep]))
        x0 = L @ rng.standard_normal(2)
        u = rng.standard_normal(65536)
        w = rng.standard_normal((65536, 2))
        v = rng.standard_normal(65537)
        x = np.empty((65537, 2))
        x[0] = x0
        for j in range(65536):
            x[j + 1] = A @ x[j] + B * u[j] + w[j]
        y = x[:, 0] + v
        mm = next(m for m in manifest if m["plant_index"] == pi and m["replicate_index"] == rep)
        assert np.allclose(x0, mm["x0"], rtol=0, atol=1e-12)
        for N in [256, 1024, 65536]:
            ts = np.arange(1, N - 10 + 1)
            U = sliding_window_view(u[:N], 10)[1 : N - 10 + 1]
            Y = sliding_window_view(y[: N + 1], 10)[2 : N - 10 + 2]
            X = np.column_stack((y[ts], U))
            G = np.linalg.lstsq(X, Y, rcond=None)[0].T
            i = index[(pi, rep, N)]
            rel = float(np.max(abs(G - fits["G_current"][i])) / max(1, np.max(abs(G))))
            assert rel < 1e-9, (pi, rep, N, rel)
            fresh.append({"plant": pi, "replicate": rep, "N": N, "raw_ols_relative_error": rel})

dump(
    "learning_recomputation.json",
    {
        "cost_realization": "independent 3 state periodic realization",
        "n_fits": 7200,
        "n_costs": 21600,
        "max_relative_cost_error": max_cost_rel,
        "max_rho_abs_error": max_rho_abs,
        "max_planner_abs_error": max_planner_abs,
        "max_normal_equation_relative_error": max_normal_rel,
        "independent_seed_streams": 800,
        "raw_training_reconstructions": fresh,
        "table1": table,
        "budget_cells": cells,
    },
)
print("Learning checks complete", flush=True)

# Re-evaluate every archived horizon and all quantities entering main horizon plot.
archive = np.load(EXPERIMENTS / "inputs" / "selected_fits.npz")
zfit = {k: archive[k] for k in ["plant_index", "replicate_index", "N", "G_current", "F_current"]}
horizon = []
for case, e, pi in [(0, 0.0, 1), (1, 1 / 3, 3)]:
    archive = np.load(HORIZON / f"case{case}.npz")
    z = {k: archive[k] for k in archive.files}
    ix = np.flatnonzero(zfit["plant_index"] == pi)
    assert np.array_equal(zfit["replicate_index"][ix], np.arange(200))
    assert np.all(zfit["N"][ix] == 65536)
    A = np.array([[e, 10.0], [0, 2 / 3]])
    B = np.ones(2)
    J = np.empty((200, 12))
    max_error = 0.0
    phase_error = 0.0
    finite_error = 0.0
    for ii, i in enumerate(ix):
        j = index[(pi, ii, 65536)]
        assert np.array_equal(zfit["G_current"][i], fits["G_current"][j])
        F = zfit["F_current"][i, :, 0]
        for col, f in [(h - 1, F[:h]) for h in range(1, 11)] + [
            (10, F[:1] / 2),
            (11, np.array([float(z["oracle_gain"])])),
        ]:
            J[ii, col], rho, p = stationary(A, B, f)
            max_error = max(max_error, abs(J[ii, col] - z["stationary_cost"][ii, col]))
            if col < 10:
                phase_error = max(
                    phase_error,
                    float(np.max(abs(np.array(p) - z["phase_costs"][ii, col, : col + 1]))),
                )
            assert np.isfinite(J[ii, col])
    # Batched zero-state covariance propagation provides independent finite expectation.
    F = zfit["F_current"][ix, :, 0]
    finite = np.zeros((200, 12))
    S = np.zeros((200, 12, 3, 3))
    phase_batches = []
    for col, h in enumerate(list(range(1, 11)) + [1, 1]):
        ff = (
            F[:, :h]
            if col < 10
            else F[:, :1] / 2 if col == 10 else np.full((200, 1), float(z["oracle_gain"]))
        )
        pp = [phases(A, B, coeff) for coeff in ff]
        phase_batches.append(
            [
                (
                    np.stack([p[j][0] for p in pp]),
                    np.stack([p[j][1] for p in pp]),
                    np.stack([p[j][2] for p in pp]),
                    np.array([p[j][3] for p in pp]),
                )
                for j in range(h)
            ]
        )
    for tt in range(2520):
        for col, pb in enumerate(phase_batches):
            M, Q, R, d = pb[tt % len(pb)]
            finite[:, col] += np.einsum("nij,nji->n", R, S[:, col]) + d
            S[:, col] = M @ S[:, col] @ M.transpose(0, 2, 1) + Q
    finite /= 2520
    finite_error = float(np.max(abs(finite - z["finite_expected_cost"][:, :12])))
    assert finite_error < 1e-8 and max_error < 1e-8 and phase_error < 1e-8
    trial = z["rollout_final_trial_cost"][:, :, :12]
    cluster = trial.mean(axis=1)
    assert np.max(abs(cluster - z["rollout_cluster_mean"][:, :12])) < 1e-10
    err = cluster - finite
    checks = []
    for col in range(12):
        cc = ci(err[:, col])
        cc.update(
            controller=str(z["names"][col]),
            rollout_mean=float(cluster[:, col].mean()),
            finite_expected_mean=float(finite[:, col].mean()),
            within_pointwise_95=abs(cc["mean"]) <= cc["half"],
            relative_mean_error=float(cc["mean"] / finite[:, col].mean()),
        )
        checks.append(cc)
    assert np.all(np.argmin(J[:, :10], axis=1) == 1)
    horizon.append(
        {
            "case": case,
            "e": e,
            "n": 200,
            "max_stationary_abs_error": max_error,
            "max_phase_abs_error": phase_error,
            "max_finite_abs_error": finite_error,
            "all_2400_retained_laws_stable": bool(np.isfinite(J).all()),
            "best_h_counts": np.bincount(np.argmin(J[:, :10], axis=1) + 1, minlength=11)[1:],
            "min_per_fit_best_h_margin": float(
                np.min(np.min(J[:, :10][:, np.arange(10) != 1] - J[:, 1, None], axis=1))
            ),
            "mean_costs": [ci(J[:, h]) for h in range(10)],
            "mean_cost_below_original": [
                int(h + 1) for h in range(1, 10) if J[:, h].mean() < J[:, 0].mean()
            ],
            "mean_cost_below_oracle": [
                int(h + 1) for h in range(10) if J[:, h].mean() < J[:, 11].mean()
            ],
            "counts_below_oracle": [int(np.sum(J[:, h] < J[:, 11])) for h in range(10)],
            "rollout_finite_comparison": checks,
        }
    )
dump("horizon_recomputation.json", horizon)
print("Horizon and finite expectation checks complete", flush=True)

# Raw recorded stage arrays and first recorded trajectory support the deployment plot.
deployment = []
for case, e in [(0, 0.0), (1, 1 / 3)]:
    z = np.load(EXPERIMENTS / "instantaneous" / "generated" / f"steps_case{case}.npz")
    old = np.load(EXPERIMENTS / "rollout" / "data" / f"rollout_case{case}.npz")
    stage = z["stage_cluster_mean"]
    assert stage.shape == (200, 2, 2000)
    expected = z["exact_expected_stage_cost"]
    raw = old["example_state_output_action"][:, :2]
    example = raw[:, :, 2] ** 2 + raw[:, :, 3] ** 2
    assert np.max(abs(example - z["example_stage_cost"])) < 1e-10
    assert np.array_equal(raw[0, :, :2], np.zeros((2, 2)))
    cumulative = np.cumsum(stage, axis=2)[:, :, 1::2] / np.arange(2, 2001, 2)
    assert np.max(abs(cumulative - old["cluster_mean_cost"][:, :2])) < 1e-9
    assert np.max(abs(old["final_trial_cost"].mean(axis=1)[:, :2] - stage.mean(axis=2))) < 1e-9
    noise_v = raw[:, :, 2] - raw[:, :, 0]
    A = np.array([[e, 10.0], [0, 2 / 3]])
    B = np.ones(2)
    innovations = (
        raw[1:, :, :2] - np.einsum("ij,tmj->tmi", A, raw[:-1, :, :2]) - raw[:-1, :, 3, None] * B
    )
    noise_match = max(
        float(np.max(abs(noise_v[:, 0] - noise_v[:, 1]))),
        float(np.max(abs(innovations[:, 0] - innovations[:, 1]))),
    )
    assert noise_match < 1e-10
    gap = example[:60, 0] - example[:60, 1]
    deployment.append(
        {
            "case": case,
            "shape": stage.shape,
            "n_fits": 200,
            "n_paths_per_fit": old["final_trial_cost"].shape[1],
            "rollout_steps": 2000,
            "matched_noise_max_error": noise_match,
            "first60_chunk_wins": int(sum(gap > 1e-10)),
            "first60_original_wins": int(sum(gap < -1e-10)),
            "first60_ties": int(sum(abs(gap) <= 1e-10)),
            "late_chunk_phase_means": [float(stage[:, 1, 1000 + j :: 2].mean()) for j in range(2)],
            "late_exact_chunk_phase_means": [
                float(expected[:, 1, 1000 + j :: 2].mean()) for j in range(2)
            ],
            "first60_mean_cost": stage[:, :, :60].mean(axis=0),
            "first60_ci_half": t.ppf(0.975, 199)
            * stage[:, :, :60].std(axis=0, ddof=1)
            / np.sqrt(200),
        }
    )
dump("deployment_recomputation.json", deployment)
print("Deployment archive checks complete", flush=True)
