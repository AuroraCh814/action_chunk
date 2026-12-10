"""Verify learning curves, fitted planners and costs with an independent periodic realization.

Run after the training sweep with OPENBLAS_NUM_THREADS=1.
"""

from pathlib import Path
import hashlib
import json
import time
from fractions import Fraction

import numpy as np
from scipy.linalg import lstsq
from scipy.optimize import brentq
from scipy.stats import binom

import sys

HERE = Path(__file__).resolve().parent
STRUCTURAL = HERE.parent / "structural"
sys.path.insert(0, str(STRUCTURAL))
import audit_structural as audit
from audit_static import audit_certificates

ROOT = HERE / "generated"
OUT = ROOT / "audit"
NAMES = audit.NAMES
checked, error = audit.checked, audit.error


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def cp_interval(k, n, cells):
    tail = 0.05 / cells / 2
    lo = 0.0 if k == 0 else brentq(lambda p: binom.sf(k - 1, n, p) - tail, 0, 1, xtol=1e-14)
    hi = 1.0 if k == n else brentq(lambda p: binom.cdf(k, n, p) - tail, 0, 1, xtol=1e-14)
    return [lo, hi]


def compare_quantiles(key, values, reported):
    checked(key + "_denominator", len(values) == reported["n"])
    if values:
        error(
            key + "_quantiles",
            np.quantile(values, [0.25, 0.5, 0.75]),
            [reported["q25"], reported["median"], reported["q75"]],
            1e-9,
        )
    else:
        checked(key + "_empty", all(reported[v] is None for v in ("q25", "median", "q75")))


def main():
    start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((HERE / "protocol.json").read_text())
    protocol_hash = hashlib.sha256((HERE / "protocol.json").read_bytes()).hexdigest()
    checked(
        "frozen_protocol_hash", protocol_hash == (HERE / "protocol.sha256").read_text().split()[0]
    )
    budgets = protocol["N_transitions"]
    checked(
        "fixed_nine_budgets", budgets == [256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]
    )
    checked(
        "four_systems_200_trajectories",
        len(protocol["learning_plants"]) == 4
        and protocol["independent_replicates_per_plant"] == 200,
    )
    rows = json.loads((ROOT / "controller_results.json").read_text())
    summary = json.loads((ROOT / "summary.json").read_text())
    with np.load(ROOT / "fits.npz") as z:
        fits = {k: z[k] for k in z.files}
    checked("7200_fit_cases", len(rows) == 7200)
    keys = [(r["plant_index"], r["replicate"], r["N"]) for r in rows]
    checked(
        "unique_complete_cross_product",
        len(set(keys)) == 7200
        and set(keys) == {(pi, rep, n) for pi in range(4) for rep in range(200) for n in budgets},
    )
    certs = json.loads((HERE.parent / "inputs" / "static_certificates.json").read_text())["cases"]
    bounds = {
        (c["e_exact"], c["beta_exact"]): (c["J_static_lower"], c["J_static_upper"]) for c in certs
    }
    static_check = audit_certificates(HERE.parent / "inputs" / "static_certificates.json")
    dump(OUT / "static_certificate_audit.json", static_check)
    independent = []
    for i, row in enumerate(rows):
        pi, rep, n = (int(fits[k][i]) for k in ("plant_index", "replicate_index", "N"))
        p = protocol["learning_plants"][pi]
        checked(
            "fit_row_alignment",
            (pi, rep, n) == keys[i]
            and row["M"] == n - 10
            and row["e"] == p["e"]
            and row["beta"] == p["beta"],
        )
        A = np.array([[p["e"], 10.0], [0.0, 2 / 3]])
        B = np.array([p["beta"], 1.0])
        for kind, d in [("current", 1), ("memory", 3)]:
            G, F = fits["G_" + kind][i], fits["F_" + kind][i]
            error("all_planner_maps_augmented_lstsq", audit.planner(G, d), F, 1e-10)
            error(
                "all_OLS_normal_equations",
                fits["XtX_" + kind][i] @ G.T,
                fits["XtY_" + kind][i],
                1e-9,
            )
            error(
                "all_RMS_scales",
                np.sqrt(np.diag(fits["XtX_" + kind][i]) / (n - 10)),
                fits["scales_" + kind][i],
                1e-10,
            )
            checked("all_regressions_full_rank", int(fits["rank_" + kind][i]) == d + 10)
        bb = bounds[p["e_exact"], str(Fraction(p["beta"]))]
        ev = audit.audit_row(
            row, A, B, fits["F_current"][i], fits["F_memory"][i], bb, "all_learned"
        )
        ev.update(
            plant_index=pi,
            replicate=rep,
            N=n,
            bounds=bb,
            unresolved={name: row["unresolved_" + name] for name in NAMES},
        )
        independent.append(ev)
    for cell in summary["cells"]:
        rr = [
            r
            for r in independent
            if r["plant_index"] == cell["plant_index"] and r["N"] == cell["N"]
        ]
        checked("all_cells_denominator200", len(rr) == cell["n"] == 200)
        k = sum(r["primary_event"] for r in rr)
        checked("ordering_counts", k == cell["primary_successes"])
        error(
            "36_simultaneous_CP_intervals",
            cp_interval(k, 200, 36),
            cell["simultaneous_95_interval"],
            1e-11,
        )
        for name in NAMES:
            checked(
                "stable_counts", sum(r["valid"][name] for r in rr) == cell["stable_counts"][name]
            )
            checked(
                "unresolved_counts",
                sum(r["unresolved"][name] for r in rr) == cell["unresolved_counts"][name],
            )
            vals = [r["costs"][name] for r in rr if r["valid"][name]]
            compare_quantiles(
                "conditional_cost", vals, cell["stable_only_cost_quantiles_descriptive"][name]
            )
        for name, count in cell["secondary_counts_descriptive"].items():
            checked("secondary_counts", sum(r["secondary"][name] for r in rr) == count)
        for name, quant in cell["both_stable_gap_quantiles_descriptive"].items():
            if name.startswith("static_"):
                bi = 0 if "lower" in name else 1
                vals = [r["bounds"][bi] - r["costs"]["chunk"] for r in rr if r["valid"]["chunk"]]
            else:
                a, b = name.split("_minus_")
                vals = [
                    r["costs"][a] - r["costs"][b] for r in rr if r["valid"][a] and r["valid"][b]
                ]
            compare_quantiles("conditional_paired_gap", vals, quant)
    sample_trajectories = 0
    sample_refits = 0
    lookup = {key: i for i, key in enumerate(keys)}
    for pi, p in enumerate(protocol["learning_plants"]):
        A = np.array([[p["e"], 10.0], [0.0, 2 / 3]])
        B = np.array([p["beta"], 1.0])
        S, _ = audit.covariance(A, np.eye(2) + np.outer(B, B))
        for rep in (0, 99, 199):
            rng = np.random.Generator(
                np.random.PCG64(np.random.SeedSequence([2026110403, pi, rep]))
            )
            x0 = np.linalg.cholesky(S) @ rng.standard_normal(2)
            u = rng.standard_normal(65536)
            w = rng.standard_normal((65536, 2))
            v = rng.standard_normal(65537)
            x = np.empty((65537, 2))
            x[0] = x0
            for t in range(65536):
                x[t + 1] = A @ x[t] + B * u[t] + w[t]
            y = x[:, 0] + v
            sample_trajectories += 1
            for n in budgets:
                i = lookup[pi, rep, n]
                t = np.arange(1, n - 10 + 1)
                Y = np.stack([y[t + j] for j in range(1, 11)], axis=1)
                U = np.stack([u[t + j] for j in range(10)], axis=1)
                Xs = {
                    "current": np.column_stack((y[t], U)),
                    "memory": np.column_stack((y[t], y[t - 1], u[t - 1], U)),
                }
                error("independent_target_moments", Y.T @ Y, fits["YtY"][i], 1e-10)
                for kind, X in Xs.items():
                    coef, _, rank, _ = lstsq(X, Y, cond=None, lapack_driver="gelss")
                    checked("unscaled_OLS_rank", rank == X.shape[1])
                    error("direct_recursion_GELSS_refits", coef.T, fits["G_" + kind][i], 1e-9)
                    error("independent_Gram", X.T @ X, fits["XtX_" + kind][i], 1e-10)
                    error("independent_cross_moments", X.T @ Y, fits["XtY_" + kind][i], 1e-10)
                    sample_refits += 1
    result = dict(
        step="18E",
        status="PASS",
        elapsed_seconds=time.time() - start,
        protocol_sha256=protocol_hash,
        checks=audit.CHECKS,
        max_relative_errors=audit.METRICS,
        independently_evaluated_controller_outcomes=4 * len(rows),
        independently_evaluated_planner_maps=2 * len(rows),
        independently_reconstructed_training_trajectories=sample_trajectories,
        independently_refit_predictors=sample_refits,
        static_certificate_status=static_check["status"],
        static_certificate_cases=len(static_check["cases"]),
        methods=[
            "Separate held-observation periodic realization",
            "Kronecker covariance solve",
            "Augmented planner least squares",
            "Unscaled GELSS direct OLS",
            "Direct state recursion",
            "Binomial tail inversion",
            "Independent exact rational static certificate audit",
        ],
        scope="All 28,800 controller costs, stability flags and paired outcomes, all14,400 planner maps, all36cell summaries. Raw OLS audit samples12trajectories across all9budgets. Numerical cost checks are floating point, not interval certificates.",
        source_sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                Path(__file__),
                STRUCTURAL / "audit_structural.py",
                STRUCTURAL / "audit_static.py",
            ]
        },
    )
    dump(OUT / "audit_results.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
