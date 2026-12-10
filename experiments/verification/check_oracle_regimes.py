"""Read-only audit of archived static certificates and finite regime claims.

Uses independent symbolic covariance equations and independent numerical
predictor/controller evaluation. Never imports archived control code.
"""

from pathlib import Path
from fractions import Fraction
from collections import Counter
import hashlib
import json
import numpy as np
import scipy.linalg as la
from scipy.optimize import brentq
import sympy as s

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
OUT = HERE / "generated"
OUT.mkdir(exist_ok=True)
STATIC = EXPERIMENTS / "inputs" / "static_certificates.json"
REGIMES = EXPERIMENTS / "population" / "population_results.json"


def polynomial(vals, k):
    return s.Poly(sum(s.Rational(v) * k**i for i, v in enumerate(vals)), k)


def bernstein_range(poly, left, right):
    """Exact convex-hull bounds after mapping an interval onto [0,1]."""
    t = s.symbols("t")
    degree = poly.degree()
    transformed = s.Poly(poly.as_expr().subs(poly.gen, left + (right - left) * t), t)
    coeffs = [
        sum(transformed.nth(j) * s.binomial(i, j) / s.binomial(degree, j) for j in range(i + 1))
        for i in range(degree + 1)
    ]
    return min(coeffs), max(coeffs)


def static_audit():
    archived = json.loads(STATIC.read_text())["cases"]
    k = s.symbols("k")
    s11, s12, s22 = s.symbols("s11 s12 s22")
    Sig = s.Matrix([[s11, s12], [s12, s22]])
    records = []
    for row in archived:
        p = {key: s.Rational(value) for key, value in row["parameters"].items()}
        a, e, c, beta = (p[key] for key in ("a", "e", "c", "beta"))
        A = s.Matrix([[e, c], [0, a]])
        B = s.Matrix([beta, 1])
        C = s.Matrix([[1, 0]])
        M = A + B * k * C
        cov_residual = Sig - M * Sig * M.T - s.eye(2) - B * k**2 * B.T
        L, rhs = s.linear_eq_to_matrix(
            [cov_residual[0, 0], cov_residual[0, 1], cov_residual[1, 1]], [s11, s12, s22]
        )
        den = s.Poly(L.det(), k)
        L1 = L.copy()
        L1[:, 0] = rhs
        num = s.Poly((1 + k**2) * (L1.det() + den.as_expr()), k)
        assert num == polynomial(row["cost_numerator_ascending"], k)
        assert den == polynomial(row["cost_denominator_ascending"], k)

        trace, determinant = s.trace(M), M.det()
        factors = [1 - determinant, 1 - trace + determinant, 1 + trace + determinant]
        lower, upper = -s.oo, s.oo
        for f in factors:
            slope, intercept = s.diff(f, k), f.subs(k, 0)
            if slope > 0:
                lower = max(lower, -intercept / slope)
            elif slope < 0:
                upper = min(upper, -intercept / slope)
            else:
                assert intercept > 0
        assert lower < upper and lower.is_finite and upper.is_finite
        assert [lower, upper] == list(map(s.Rational, row["stable_gain_interval_exact"]))
        assert s.expand(s.prod(factors)) == den.as_expr()
        assert den.eval(lower) == den.eval(upper) == 0
        assert num.eval(lower) > 0 and num.eval(upper) > 0
        derivative = s.Poly(
            s.expand(num.diff().as_expr() * den.as_expr() - num.as_expr() * den.diff().as_expr()), k
        )
        assert derivative == polynomial(row["derivative_numerator_ascending"], k)
        count = derivative.count_roots(lower, upper)
        assert count == 1 == row["derivative_root_count"]
        for critical in row["critical_points"]:
            lo, hi = map(s.Rational, critical["gain_interval_exact"])
            assert lower < lo < hi < upper
            assert derivative.count_roots(lo, hi) == 1
            witness = s.Rational(critical["feasible_gain_exact"])
            cost = num.eval(witness) / den.eval(witness)
            assert cost == s.Rational(critical["feasible_cost_exact"])
            costlo, costhi = map(s.Rational, critical["cost_interval_exact"])
            assert costlo <= cost <= costhi
            nlo, nhi = bernstein_range(num, lo, hi)
            dlo, dhi = bernstein_range(den, lo, hi)
            assert nlo > 0 and dlo > 0
            assert costlo <= nlo / dhi and nhi / dlo <= costhi
        assert s.Rational(row["optimum_lower_exact"]) == min(
            s.Rational(q["cost_interval_exact"][0]) for q in row["critical_points"]
        )
        assert s.Rational(row["optimum_upper_exact"]) == min(
            s.Rational(q["feasible_cost_exact"]) for q in row["critical_points"]
        )
        exact_width = Fraction(row["optimum_upper_exact"]) - Fraction(row["optimum_lower_exact"])
        float_width = row["J_static_upper"] - row["J_static_lower"]
        assert 0 < float_width < 6e-14
        records.append(
            {
                "e": str(e),
                "beta": str(beta),
                "stationary_points": int(count),
                "stable_interval": [str(lower), str(upper)],
                "float_enclosure_width": float_width,
                "exact_enclosure_width": float(exact_width),
                "oracle": row["feasible_cost"],
                "covariance_polynomials_match": True,
                "boundary_divergence_verified": True,
                "cost_enclosures_independently_certified_by_bernstein_bounds": True,
            }
        )
    assert len(records) == 10
    return records


def predictor(A, B, H):
    C = np.array([[1.0, 0.0]])
    Sigma = la.solve_discrete_lyapunov(A, np.eye(2) + B @ B.T)
    L = Sigma @ C.T / (float((C @ Sigma @ C.T).item()) + 1.0)
    gz = np.vstack([C @ np.linalg.matrix_power(A, j) @ L for j in range(1, H + 1)])
    gu = np.zeros((H, H))
    for j in range(1, H + 1):
        for i in range(j):
            gu[j - 1, i] = (C @ np.linalg.matrix_power(A, j - 1 - i) @ B).item()
    return -la.solve(np.eye(H) + gu.T @ gu, gu.T @ gz).reshape(-1)


def chunk_cost(A, B, gains):
    C = np.array([[1.0, 0.0]])
    h = len(gains)
    Ls, Ds, Ns = [], [], []
    for j in range(h + 1):
        L, D, N = np.linalg.matrix_power(A, j), np.zeros((2, 1)), np.zeros((2, 2))
        for i in range(j):
            Aj = np.linalg.matrix_power(A, j - 1 - i)
            L = L + Aj @ B * gains[i] @ C
            D = D + Aj @ B * gains[i]
            N = N + Aj @ Aj.T
        Ls.append(L)
        Ds.append(D)
        Ns.append(N)
    rho = max(abs(la.eigvals(Ls[h])))
    assert rho < 1
    cov = la.solve_discrete_lyapunov(Ls[h], Ns[h] + Ds[h] @ Ds[h].T)
    cost = 0.0
    for j in range(h):
        phasecov = Ls[j] @ cov @ Ls[j].T + Ns[j] + Ds[j] @ Ds[j].T
        cost += (C @ phasecov @ C.T).item() + 1.0 + gains[j] ** 2 * ((C @ cov @ C.T).item() + 1.0)
    return cost / h, float(rho)


def regimes_audit():
    allrows = json.loads(REGIMES.read_text())
    rows = [r for r in allrows if r["case"] == "primary"]
    assert len(allrows) == 184 and len(rows) == 183
    counts, counts_c = Counter(), {}
    errors, minimum_delta = [], float("inf")
    for c in (3, 10, 30):
        selected = [r for r in rows if r["c"] == c]
        assert sorted(r["index"] for r in selected) == list(range(61))
        counts_c[c] = Counter()
        for r in selected:
            assert r["a"] == 2 / 3 and r["H"] == 10 and r["e"] == r["index"] / 180
            A, B = np.array([[r["e"], c], [0, 2 / 3]]), np.array([[0.0], [1.0]])
            F = predictor(A, B, 10)
            jo, rhoo = chunk_cost(A, B, F[:1])
            jc, rhoc = chunk_cost(A, B, F[:2])
            jw, rhow = chunk_cost(A, B, [r["static_witness_gain"]])
            T = 2 / 3 + r["e"]
            D = brentq(lambda d: d * (1 + d) ** 2 - T**2, max(0, T - 1), 1, xtol=5e-15)
            floor = c * c / ((1 - D) ** 2 * (1 + D))
            tol = 1e-9 * max(1, abs(jo))
            assert abs(tol - r["tolerance"]) < 1e-16
            lo, hi = floor - jc, jw - jc
            label = (
                "resistant_by_class_bound"
                if lo > tol
                else "removable_by_static_witness" if hi < -tol else "unresolved"
            )
            assert label == r["static_sign"]
            assert jo - jc > tol
            minimum_delta = min(minimum_delta, jo - jc)
            counts[label] += 1
            counts_c[c][label] += 1
            for name, value in [
                ("J_original", jo),
                ("J_chunk", jc),
                ("J_static_witness", jw),
                ("static_lower_bound", floor),
            ]:
                error = abs(value - r[name])
                errors.append(error)
                assert error < 1e-8 * max(1, abs(value)), (r["c"], r["index"], name, error)
    assert counts == Counter(
        removable_by_static_witness=151, resistant_by_class_bound=22, unresolved=10
    )
    return {
        "source_sha256": hashlib.sha256(REGIMES.read_bytes()).hexdigest(),
        "total_archived_rows": len(allrows),
        "primary_rows": len(rows),
        "excluded_reference_rows": 1,
        "counts": dict(counts),
        "counts_by_c": {str(c): dict(v) for c, v in counts_c.items()},
        "max_abs_cost_recomputation_error": max(errors),
        "minimum_original_minus_chunk": minimum_delta,
        "all_chunks_improve_original": True,
        "predictor_costs_recomputed_independently": True,
        "tolerance": "1e-9 * max(1, abs(J_original))",
    }


if __name__ == "__main__":
    result = {
        "static_source": str(STATIC.relative_to(EXPERIMENTS)),
        "regime_source": str(REGIMES.relative_to(EXPERIMENTS)),
        "static_certificates": static_audit(),
        "finite_regimes": regimes_audit(),
    }
    (OUT / "oracle_regimes.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"Verified {len(result['static_certificates'])} exact static certificates and {result['finite_regimes']['primary_rows']} classifications."
    )
