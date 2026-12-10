"""Fit direct predictors at nine nested training budgets and evaluate their stationary costs."""

import argparse
import csv
import hashlib
import io
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

# Each worker handles a plant and uses a single BLAS thread.
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import scipy
from scipy.linalg import solve_discrete_lyapunov
from scipy.signal import lfilter
from scipy.stats import beta as beta_distribution
from numpy.lib.stride_tricks import sliding_window_view

HERE = Path(__file__).resolve().parent
INPUTS = HERE.parent / "inputs"
STRUCTURAL = HERE.parent / "structural"
sys.path.insert(0, str(STRUCTURAL))
from structural_study import (
    fit_predictor,
    evaluate,
    get_bounds,
    CONTROLLERS,
    SECONDARY,
    quantiles,
    jsonable,
)


def dump(path, obj):
    Path(path).write_text(json.dumps(jsonable(obj), indent=2, allow_nan=True) + "\n")


def valid(row, name):
    return row["stable_" + name] and not row["unresolved_" + name]


def generate(pi, rep, plant, protocol):
    N = max(protocol["N_transitions"])
    e = float(plant["e"])
    beta = float(plant["beta"])
    A = np.array([[e, 10.0], [0.0, 2 / 3]])
    B = np.array([[beta], [1.0]])
    Sigma = solve_discrete_lyapunov(A, np.eye(2) + B @ B.T)
    chol = np.linalg.cholesky(Sigma)
    seed = [protocol["seeds"]["base"], pi, rep]
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))
    x0 = chol @ rng.standard_normal(2)
    u = rng.standard_normal(N)
    w = rng.standard_normal((N, 2))
    v = rng.standard_normal(N + 1)
    x2 = np.empty(N + 1)
    x2[0] = x0[1]
    x2[1:] = lfilter([1.0], [1.0, -2 / 3], u + w[:, 1], zi=[2 / 3 * x0[1]])[0]
    x1 = np.empty(N + 1)
    x1[0] = x0[0]
    x1[1:] = lfilter([1.0], [1.0, -e], 10 * x2[:-1] + beta * u + w[:, 0], zi=[e * x0[0]])[0]
    y = x1 + v
    buf = io.BytesIO()
    np.savez_compressed(buf, x0=x0, u=u, y=y)
    sha = hashlib.sha256(buf.getvalue()).hexdigest()
    return A, B, x0, u, y, seed, sha


def fit_case(pi, rep, plant, N, A, B, u, y):
    H = 10
    t = np.arange(1, N - H + 1)
    U = sliding_window_view(u[:N], H)[1 : N - H + 1]
    Y = np.ascontiguousarray(sliding_window_view(y[: N + 1], H)[2 : N - H + 2])
    Xc = np.column_stack((y[t], U))
    Xm = np.column_stack((y[t], y[t - 1], u[t - 1], U))
    assert Xc.shape == (N - H, 11) and Xm.shape == (N - H, 13) and Y.shape == (N - H, 10)
    assert Y[-1, -1] == y[N] and Xc[-1, -1] == u[N - 1]
    fc = fit_predictor(Xc, Y, 1)
    fm = fit_predictor(Xm, Y, 3)
    lo, hi, _ = get_bounds(plant["e_exact"], plant["beta"])
    identity = dict(
        plant=plant["name"],
        plant_index=pi,
        replicate=rep,
        N=N,
        M=N - H,
        e=float(plant["e"]),
        e_exact=plant["e_exact"],
        beta=float(plant["beta"]),
        beta_exact=str(Fraction(str(plant["beta"]))),
        a=2 / 3,
        c=10.0,
        H=10,
        rank_current=fc["rank"],
        rank_memory=fm["rank"],
    )
    row, _ = evaluate(A, B, fc["F"], fm["F"], identity, lo, hi)
    return row, fc, fm, Y.T @ Y


def archive_index(z):
    return {
        (int(pi), int(rep), int(n)): i
        for i, (pi, rep, n) in enumerate(zip(z["plant_index"], z["replicate_index"], z["N"]))
    }


def check_endpoint(pi, rep, N, row, fc, fm, YtY, z, index, oldrows):
    old = oldrows[pi, rep, N]
    maxdiff = {}
    for name in CONTROLLERS:
        assert np.isclose(row["J_" + name], old["J_" + name], rtol=2e-10, atol=2e-10), (
            pi,
            rep,
            N,
            name,
        )
        for prefix in ["stable_", "unresolved_"]:
            assert row[prefix + name] == old[prefix + name]
    for key in SECONDARY + ["primary_event"]:
        assert row[key] == old[key], (pi, rep, N, key)
    if z is None:
        return maxdiff
    i = index[pi, rep, N]
    for kind, f in [("current", fc), ("memory", fm)]:
        for k in ["G", "F", "XtX", "XtY", "scales", "singular_values"]:
            target = z[k + "_" + kind][i]
            actual = f[k]
            diff = float(np.max(np.abs(target - actual)))
            assert np.allclose(actual, target, rtol=2e-10, atol=2e-10), (pi, rep, N, kind, k, diff)
            maxdiff[k + "_" + kind] = diff
    assert np.allclose(YtY, z["YtY"][i], rtol=2e-12, atol=2e-10)
    return maxdiff


def endpoint_references(path):
    arrays = None
    index = {}
    if path is not None:
        with np.load(path) as archive:
            arrays = {key: archive[key] for key in archive.files}
        index = archive_index(arrays)
    rows = {
        (r["plant_index"], r["replicate"], r["N"]): r
        for r in json.loads((INPUTS / "archived_controller_results.json").read_text())
    }
    with (HERE / "data" / "trajectory_sha256.csv").open(newline="") as source:
        hashes = {
            (int(r["plant_index"]), int(r["replicate"])): r["sha256"]
            for r in csv.DictReader(source)
        }
    return arrays, index, rows, hashes


def precheck(protocol, output, fits_path):
    z, idx, oldrows, oldmanifest = endpoint_references(fits_path)
    records = []
    for pi, plant in enumerate(protocol["learning_plants"]):
        A, B, x0, u, y, seed, sha = generate(pi, 0, plant, protocol)
        assert sha == oldmanifest[pi, 0], (pi, sha)
        for N in [8192, 65536]:
            row, fc, fm, yy = fit_case(pi, 0, plant, N, A, B, u, y)
            diffs = check_endpoint(pi, 0, N, row, fc, fm, yy, z, idx, oldrows)
            records.append(
                dict(
                    plant_index=pi,
                    replicate=0,
                    N=N,
                    max_absolute_differences=diffs,
                    raw_npz_hash_matches=True,
                )
            )
    dump(output / "precheck.json", dict(passed=True, cases=records))
    print("Verified eight reference fits and four trajectory hashes.", flush=True)


def run_plant(task):
    pi, plant, protocol, output, fits_path = task
    start = time.time()
    z, idx, oldrows, oldmanifest = endpoint_references(fits_path)
    keys = [
        "G",
        "F",
        "XtX",
        "XtY",
        "scales",
        "rank",
        "singular_values",
        "condition_scaled",
        "condition_raw",
        "normal_residual",
    ]
    arrays = {k: [] for k in ["plant_index", "replicate_index", "N", "YtY"]}
    for kind in ["current", "memory"]:
        arrays.update({k + "_" + kind: [] for k in keys})
    rows = []
    manifest = []
    maxdiffs = {}
    endpoint_count = 0
    for rep in range(protocol["independent_replicates_per_plant"]):
        A, B, x0, u, y, seed, sha = generate(pi, rep, plant, protocol)
        assert sha == oldmanifest[pi, rep], (pi, rep, sha, oldmanifest[pi, rep])
        manifest.append(
            dict(
                plant=plant["name"],
                plant_index=pi,
                replicate_index=rep,
                seed_sequence=seed,
                sha256=sha,
                archive_sha256_matches=True,
                n_transitions=65536,
                x0=x0.tolist(),
            )
        )
        for N in protocol["N_transitions"]:
            row, fc, fm, yy = fit_case(pi, rep, plant, N, A, B, u, y)
            rows.append(row)
            if N in [8192, 65536]:
                diffs = check_endpoint(pi, rep, N, row, fc, fm, yy, z, idx, oldrows)
                endpoint_count += 1
                for k, v in diffs.items():
                    maxdiffs[k] = max(maxdiffs.get(k, 0.0), v)
            for k, v in [("plant_index", pi), ("replicate_index", rep), ("N", N), ("YtY", yy)]:
                arrays[k].append(v)
            for kind, fit in [("current", fc), ("memory", fm)]:
                for k in keys:
                    arrays[k + "_" + kind].append(fit[k])
        if (rep + 1) % 25 == 0:
            completed = rep + 1
            print(
                f"{plant['name']}: {completed} trajectories, "
                f"{completed * len(protocol['N_transitions'])} fits in {time.time() - start:.1f}s",
                flush=True,
            )
    np.savez_compressed(output / f"fits_{pi}.npz", **{k: np.asarray(v) for k, v in arrays.items()})
    dump(output / f"controller_results_{pi}.json", rows)
    dump(output / f"seed_manifest_{pi}.json", manifest)
    dump(
        output / f"reproduction_{pi}.json",
        dict(
            passed=True,
            endpoint_cases=endpoint_count,
            raw_hash_matches=len(manifest),
            max_absolute_differences=maxdiffs,
        ),
    )
    return pi


def summarize(rows, protocol):
    cells = []
    tail = 0.05 / 36 / 2
    for pi, plant in enumerate(protocol["learning_plants"]):
        for N in protocol["N_transitions"]:
            rr = [r for r in rows if r["plant_index"] == pi and r["N"] == N]
            n = len(rr)
            assert n == 200
            k = sum(r["primary_event"] for r in rr)
            ci = [
                0.0 if k == 0 else float(beta_distribution.ppf(tail, k, n - k + 1)),
                1.0 if k == n else float(beta_distribution.ppf(1 - tail, k + 1, n - k)),
            ]
            gaps = {}
            for f, t in [("original", "chunk"), ("chunk", "half"), ("chunk", "memory")]:
                gaps[f + "_minus_" + t] = quantiles(
                    [r["J_" + f] - r["J_" + t] for r in rr if valid(r, f) and valid(r, t)]
                )
            for part in ["lower", "upper"]:
                gaps["static_" + part + "_minus_chunk"] = quantiles(
                    [r["J_static_" + part] - r["J_chunk"] for r in rr if valid(r, "chunk")]
                )
            cells.append(
                dict(
                    plant=plant["name"],
                    plant_index=pi,
                    e=plant["e"],
                    beta=plant["beta"],
                    N=N,
                    n=n,
                    J_static_lower=rr[0]["J_static_lower"],
                    J_static_upper=rr[0]["J_static_upper"],
                    primary_successes=k,
                    primary_probability=k / n,
                    simultaneous_95_interval=ci,
                    stable_counts={name: sum(valid(r, name) for r in rr) for name in CONTROLLERS},
                    unresolved_counts={
                        name: sum(r["unresolved_" + name] for r in rr) for name in CONTROLLERS
                    },
                    secondary_counts_descriptive={
                        name: sum(r[name] for r in rr) for name in SECONDARY
                    },
                    stable_only_cost_quantiles_descriptive={
                        name: quantiles([r["J_" + name] for r in rr if valid(r, name)])
                        for name in CONTROLLERS
                    },
                    both_stable_gap_quantiles_descriptive=gaps,
                )
            )
    return dict(
        step="18E",
        n_fit_cases=len(rows),
        n_predictors=2 * len(rows),
        n_controller_outcomes=4 * len(rows),
        n_independent_trajectories=800,
        n_system_budget_cells=36,
        cells=cells,
        all_ranks_full=all(r["rank_current"] == 11 and r["rank_memory"] == 13 for r in rows),
        unstable_controller_outcomes=sum(not r["stable_" + n] for r in rows for n in CONTROLLERS),
        unresolved_controller_outcomes=sum(r["unresolved_" + n] for r in rows for n in CONTROLLERS),
        max_lyapunov_residual=max(
            r["lyapunov_residual_" + n]
            for r in rows
            for n in CONTROLLERS
            if r["lyapunov_residual_" + n] is not None
        ),
        probability_note="36 simultaneous95%ClopperPearson intervals using Bonferroni tail.05/36/2. All200trials in denominators. Nestedbudget results are dependent.",
        cost_note="Conditional descriptive medians andIQR, not unconditional means or confidence bands. Bothcomparedcontrollers mustbe stably resolved. Static gaps require stablechunk.",
    )


def run(output, fits_path):
    start = time.time()
    protocol = json.loads((HERE / "protocol.json").read_text())
    sha = hashlib.sha256((HERE / "protocol.json").read_bytes()).hexdigest()
    assert sha == (HERE / "protocol.sha256").read_text().strip()
    for name, file in {
        "controller_results.json": INPUTS / "archived_controller_results.json",
        "static_results.json": INPUTS / "static_certificates.json",
    }.items():
        assert hashlib.sha256(file.read_bytes()).hexdigest() == protocol["archive_sha256"][name]
    precheck(protocol, output, fits_path)
    jobs = [(i, p, protocol, output, fits_path) for i, p in enumerate(protocol["learning_plants"])]
    with ProcessPoolExecutor(max_workers=4) as executor:
        list(executor.map(run_plant, jobs))
    rows = []
    manifest = []
    data = []
    reproductions = []
    for i in range(4):
        rows += json.loads((output / f"controller_results_{i}.json").read_text())
        manifest += json.loads((output / f"seed_manifest_{i}.json").read_text())
        reproductions.append(json.loads((output / f"reproduction_{i}.json").read_text()))
        with np.load(output / f"fits_{i}.npz") as z:
            data.append({k: z[k] for k in z.files})
    np.savez_compressed(
        output / "fits.npz", **{k: np.concatenate([d[k] for d in data]) for k in data[0]}
    )
    dump(output / "controller_results.json", rows)
    dump(output / "seed_manifest.json", manifest)
    dump(output / "reproduction_audit.json", dict(passed=True, plants=reproductions))
    with (output / "controller_results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows, protocol)
    dump(output / "summary.json", summary)
    dump(
        output / "runtime_metadata.json",
        dict(
            python=sys.version,
            numpy=np.__version__,
            scipy=scipy.__version__,
            platform=platform.platform(),
            protocol_sha256=sha,
            code_sha256={
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in [
                    Path(__file__),
                    STRUCTURAL / "structural_study.py",
                    STRUCTURAL / "generalized_control.py",
                ]
            },
            endpoint_matrices_checked=fits_path is not None,
            run_complete=True,
            worker_processes=4,
            blas_threads=1,
            elapsed_seconds=time.time() - start,
        ),
    )
    print(
        f"Completed {summary['n_fit_cases']} fits. Unstable controller outcomes: {summary['unstable_controller_outcomes']}.",
        flush=True,
    )
    for c in summary["cells"]:
        print(
            c["plant_index"],
            c["N"],
            "primary",
            c["primary_successes"],
            "stability",
            c["stable_counts"],
            "Delta",
            c["both_stable_gap_quantiles_descriptive"]["original_minus_chunk"]["median"],
            "Gamma",
            c["both_stable_gap_quantiles_descriptive"]["static_lower_minus_chunk"]["median"],
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--structural-fits",
        type=Path,
        metavar="FITS.NPZ",
        help="Also check regression matrices against the two-budget structural experiment.",
    )
    args = parser.parse_args()
    destination = HERE / "generated"
    destination.mkdir(exist_ok=True)
    outputs = [
        "summary.json",
        "fits.npz",
        "controller_results.json",
        "controller_results.csv",
        "seed_manifest.json",
        "precheck.json",
        "reproduction_audit.json",
        "runtime_metadata.json",
    ]
    with TemporaryDirectory(dir=destination) as temp:
        output = Path(temp)
        run(output, args.structural_fits)
        for filename in outputs:
            (output / filename).replace(destination / filename)


if __name__ == "__main__":
    main()
