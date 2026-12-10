"""Symbolic identities and independent numerical checks of the calibration results.
No research implementation is imported. SymPy identities and SciPy Lyapunov
solves are derived directly from the displayed equations and closed-loop laws.
"""

from pathlib import Path
import json
import numpy as np
import sympy as sp
from scipy.linalg import solve_discrete_lyapunov

HERE = Path(__file__).resolve().parent
OUT = HERE / "generated"
OUT.mkdir(exist_ok=True)
checks = {}


def zero(name, expr):
    value = sp.factor(expr)
    checks[name] = {"passed": value == 0, "residual": str(value)}
    if value != 0:
        raise AssertionError((name, value))


def matrix_zero(name, mat):
    entries = [sp.factor(v) for v in mat]
    checks[name] = {"passed": all(v == 0 for v in entries), "residual": str(entries)}
    if not checks[name]["passed"]:
        raise AssertionError(name)


T, P, D, r, a, e, c, sig, Ru, v, wo, k, beta = sp.symbols(
    "T P D r a e c sig Ru v wo k beta", real=True
)
g = (1 + D) / ((1 - D) * ((1 + D) ** 2 - T**2))
R0 = sp.solve(
    sp.Eq(
        sp.Symbol("R0"),
        (T * T + D * D) * sp.Symbol("R0") - 2 * T * D * T * sp.Symbol("R0") / (1 + D) + 1,
    ),
    sp.Symbol("R0"),
)[0]
zero("static_variance_from_yule_walker", R0 - g)
zero(
    "static_variance_derivative",
    sp.diff(g, D)
    - 2 * (D * (1 + D) ** 2 - T * T) / ((D - 1) ** 2 * (D - T + 1) ** 2 * (D + T + 1) ** 2),
)
zero("static_minimum_value", g.subs(T * T, D * (1 + D) ** 2) - 1 / ((1 - D) ** 2 * (1 + D)))
Vz = (sig + Ru) / (1 - a * a)
XZ = a * Vz / (1 - a * e)
Vx = (1 + a * e) * Vz / ((1 - e * e) * (1 - a * e))
zero("exploration_variance_Z", Vz - a * a * Vz - sig - Ru)
zero("exploration_covariance_XZ", XZ - a * e * XZ - a * Vz)
zero("exploration_variance_X", Vx - e * e * Vx - 2 * e * XZ - Vz)
ell = a * (1 - e * e) / (1 + a * e)
zero("conditional_hidden_coefficient", XZ / Vx - ell)
Ts = a + e
Ps = a * e
Ss = Ts * Ts - Ps
b = Ts * Ts / (1 + Ps) - Ps
d = Ps * Ts / (1 + Ps)
zero("first_gain_from_cancellation", e * e + Ts * ell - b)
zero("second_gain_from_cancellation", Ps * (e + ell) - d)
As = sp.Matrix([[e, 1], [0, a]])
Bs = sp.Matrix([0, 1])
Cs = sp.Matrix([[1, 0]])
F0 = sp.Matrix([[-b]])
F1 = sp.Matrix([[d]])
M = As**2 + As * Bs * F0 * Cs + Bs * F1 * Cs
M_claim = sp.Matrix([[-Ts * ell, Ts], [-a * a * ell, a * a]])
matrix_zero("limiting_chunk_transition", M - M_claim)
q = Ps * (Ss - 1) / (1 + Ps)
zero("limiting_chunk_determinant", M.det())
zero("limiting_chunk_trace", sp.trace(M) - q)
matrix_zero("chunk_rank_one_identity", M * M - q * M)
N = Bs * Bs.T + As * Bs * Bs.T * As.T
N_claim = sp.Matrix([[1, a], [a, 1 + a * a]])
matrix_zero("chunk_boundary_noise", N - N_claim)
R = Cs.T * Cs + (Cs * As).T * (Cs * As)
matrix_zero("chunk_phase_cost_weight", R - sp.Matrix([[1 + e * e, e], [e, 1]]))
Sigma = N + M * N * M.T / (1 - q * q)
matrix_zero("chunk_covariance_solves_lyapunov", Sigma - M * Sigma * M.T - N)
C = (
    1
    + T * T / 2
    + (1 + (P * T / (1 + P)) ** 2)
    * (T * T + (T * T - P) ** 2)
    / (2 * (1 - (P * (T * T - P - 1) / (1 + P)) ** 2))
)
zero("chunk_cost_from_phase_covariance", sp.trace(R * Sigma) / 2 - C.subs({T: Ts, P: Ps}))
Crat = (
    (2 * P * P + 2 * P + 1) * T**4 + (P * P + 2 * P + 2) * T * T - P**4 - 2 * P**3 + P * P + 4 * P + 2
) / (2 * (1 + P * (T * T - P)) * (1 + 2 * P - P * (T * T - P)))
zero("chunk_cost_rational_expression", C - Crat)
C1 = (-(P**4) - 2 * P**3 + 4 * P * P + 8 * P + 5) / (2 * ((1 + P) ** 2 - P**4))
zero("persistence_cost_specialization", C.subs(T, 1) - C1)
deriv_num = -(P**6 - 3 * P**5 - 8 * P**4 - 4 * P**3 + 3 * P * P + P + 1)
zero(
    "persistence_derivative",
    sp.diff(C1, P) - deriv_num / ((P * P - P - 1) ** 2 * (P * P + P + 1) ** 2),
)
zero(
    "persistence_derivative_negative_term_bound",
    3 * sp.Rational(1, 4) ** 5
    + 8 * sp.Rational(1, 4) ** 4
    + 4 * sp.Rational(1, 4) ** 3
    - sp.Rational(99, 1024),
)
zero("persistence_upper_cost", C1.subs(P, sp.Rational(1, 5)) - sp.Rational(2107, 899))
sos = (
    19 * D * (D - sp.Rational(1, 2)) ** 2
    + 38 * (D - sp.Rational(1, 2) + sp.Rational(13, 304)) ** 2
    + sp.Rational(135, 2432)
)
zero("static_floor_sum_of_squares", 8 * (1 + D) - 19 * (1 - D) * D * (D + 2) - sos)
zero("strict_normalized_margin", sp.Rational(19, 8) - sp.Rational(2107, 899) - sp.Rational(225, 7192))
Jorig = (1 + r) / (1 - r**3)
Jchunk = 1 + r + r * r / 2
Jhalf = (1 + r / 2) / ((1 - r / 2) * (1 + r * r / 4))
zero("zero_persistence_original_limit", g.subs({T: sp.sqrt(r), D: r}) - Jorig)
zero("zero_persistence_chunk_limit", C.subs({T: sp.sqrt(r), P: 0}) - Jchunk)
zero("zero_persistence_half_limit", g.subs({T: sp.sqrt(r), D: r / 2}) - Jhalf)
zero(
    "original_minus_chunk_gap",
    Jorig - Jchunk - r * r * (r**3 + 2 * r * r + 2 * r - 1) / (2 * (1 - r**3)),
)
zero(
    "chunk_minus_half_gap", Jchunk - Jhalf - r * r * (4 - 2 * r - r**3) / (2 * (2 - r) * (r * r + 4))
)
rr = float(
    [
        z
        for z in sp.nroots(r**3 + 2 * r * r + 2 * r - 1)
        if abs(sp.im(z)) < 1e-10 and 0 < float(sp.re(z)) < 1
    ][0]
)
checks["threshold_value"] = {
    "passed": abs(np.sqrt(rr) - 0.5943) < 0.00005,
    "r_star": rr,
    "a_star": np.sqrt(rr),
}
# Symbolic derivation of empirical static covariance coefficients and determinant.
m = e + beta * k
Mk = sp.Matrix([[m, c], [k, a]])
L = sp.Matrix(
    [
        [1 - m * m, -2 * c * m, -c * c],
        [-m * k, 1 - a * m - c * k, -a * c],
        [-k * k, -2 * a * k, 1 - a * a],
    ]
)
Tk = a + e + beta * k
Dk = a * e + (a * beta - c) * k
psi = (1 - Dk) * (1 - Tk + Dk) * (1 + Tk + Dk)
zero("oracle_lyapunov_determinant", L.det() - psi)
p11, p12, p22 = sp.symbols("p11 p12 p22")
Pmat = sp.Matrix([[p11, p12], [p12, p22]])
res = Pmat - Mk * Pmat * Mk.T
matrix_zero(
    "oracle_covariance_linear_system",
    L * sp.Matrix([p11, p12, p22]) - sp.Matrix([res[0, 0], res[0, 1], res[1, 1]]),
)
chunk_expression = C
# Numerical general cost identity, versus an independent held-measurement realization.


def boundary_cost(A, B, C, W, V, F):
    h = len(F)
    n = A.shape[0]
    obs = C.shape[0]
    Q = np.zeros((n, n))
    rc = 0.0
    for j in range(h + 1):
        Lj = np.linalg.matrix_power(A, j)
        Dj = np.zeros((n, obs))
        Nj = np.zeros((n, n))
        for i in range(j):
            Ai = np.linalg.matrix_power(A, j - 1 - i)
            Dj += Ai @ B @ F[i]
            Nj += Ai @ W @ Ai.T
        Lj = Lj + Dj @ C
        if j < h:
            Q += Lj.T @ C.T @ C @ Lj + C.T @ F[j].T @ F[j] @ C
            rc += np.trace(C @ (Nj + Dj @ V @ Dj.T) @ C.T) + np.trace(V) + np.trace(F[j] @ V @ F[j].T)
        else:
            M = Lj
            Omega = Nj + Dj @ V @ Dj.T
    rho = max(abs(np.linalg.eigvals(M)))
    if rho >= 1:
        return None, rho
    Sig = solve_discrete_lyapunov(M, Omega)
    return float((np.trace(Q @ Sig) + rc) / h), float(rho)


def augmented_cost(A, B, C, W, V, F):
    n = A.shape[0]
    obs = C.shape[0]
    dim = n + obs
    Ph = np.eye(dim)
    Noise = np.zeros((dim, dim))
    phase = []
    for j, Fj in enumerate(F):
        if j == 0:
            Aj = np.block([[A + B @ Fj @ C, np.zeros((n, obs))], [C, np.zeros((obs, obs))]])
            Nj = np.block([[W + B @ Fj @ V @ Fj.T @ B.T, B @ Fj @ V], [V @ Fj.T @ B.T, V]])
            Qj = np.zeros((dim, dim))
            Qj[:n, :n] = C.T @ C + C.T @ Fj.T @ Fj @ C
            rj = np.trace(V) + np.trace(Fj @ V @ Fj.T)
        else:
            Aj = np.block([[A, B @ Fj], [np.zeros((obs, n)), np.eye(obs)]])
            Nj = np.zeros((dim, dim))
            Nj[:n, :n] = W
            Qj = np.zeros((dim, dim))
            Qj[:n, :n] = C.T @ C
            Qj[n:, n:] = Fj.T @ Fj
            rj = np.trace(V)
        phase.append((Aj, Nj, Qj, rj))
        Noise = Aj @ Noise @ Aj.T + Nj
        Ph = Aj @ Ph
    rho = max(abs(np.linalg.eigvals(Ph)))
    if rho >= 1:
        return None, rho
    Sig = solve_discrete_lyapunov(Ph, Noise)
    cost = 0.0
    for Aj, Nj, Qj, rj in phase:
        cost += np.trace(Qj @ Sig) + rj
        Sig = Aj @ Sig @ Aj.T + Nj
    return float(cost / len(F)), float(rho)


rng = np.random.default_rng(231209)
errs = []
rhoerrs = []
tested = 0
for n, mi, do in [(1, 1, 1), (2, 1, 1), (3, 2, 2), (4, 2, 3)]:
    for h in [1, 2, 3, 5, 8]:
        for rep in range(10):
            A = rng.normal(size=(n, n))
            A *= 0.65 / max(abs(np.linalg.eigvals(A)))
            B = rng.normal(size=(n, mi)) * 0.4
            C = rng.normal(size=(do, n)) * 0.5
            Qw = rng.normal(size=(n, n))
            W = Qw @ Qw.T + 0.1 * np.eye(n)
            Qv = rng.normal(size=(do, do))
            V = Qv @ Qv.T + 0.2 * np.eye(do)
            F = rng.normal(size=(h, mi, do)) * 0.08
            j1, rho1 = boundary_cost(A, B, C, W, V, F)
            j2, rho2 = augmented_cost(A, B, C, W, V, F)
            assert (j1 is None) == (j2 is None)
            if j1 is not None:
                errs.append(abs(j1 - j2) / max(1, abs(j1)))
                rhoerrs.append(abs(rho1 - rho2))
                tested += 1
checks["general_cost_independent_periodic_realization"] = {
    "passed": max(errs) < 1e-10,
    "stable_cases": tested,
    "max_relative_cost_error": max(errs),
    "max_rho_error": max(rhoerrs),
}
# Exact regression predictor and planner derived independently in scaled coordinates.


def exact_plan(av, ev, cv, H, wov=1.3, sv=0.7, vv=1.1, ruv=1.9):
    A = np.array([[ev, 1.0], [0, av]])
    B = np.array([[0.0], [1.0]])
    C = np.array([[1.0, 0.0]])
    W = np.diag([wov / cv**2, sv])
    V = np.array([[vv / cv**2]])
    Sex = solve_discrete_lyapunov(A, W + B @ B.T * ruv)
    cond = Sex @ C.T @ np.linalg.inv(C @ Sex @ C.T + V)
    Gz = np.vstack([C @ np.linalg.matrix_power(A, j) @ cond for j in range(1, H + 1)])
    Gu = np.zeros((H, H))
    for j in range(1, H + 1):
        for i in range(j):
            Gu[j - 1, i] = (C @ np.linalg.matrix_power(A, j - 1 - i) @ B).item()
    # Outputs scaled by c. Input penalty c^-2, predictor input is o=y/c.
    F = -np.linalg.solve(Gu.T @ Gu + np.eye(H) / cv**2, Gu.T @ Gz)
    return A, B, C, W, V, F


finite_checks = []
for av, ev in [
    (2 / 3, 0),
    (0.8, 0),
    (0.61, 0),
    (2 / 3, 1 / 3),
    (0.5, 0.5),
    (0.7236067977499789, 0.27639320225002106),
]:
    tv = av + ev
    pv = av * ev
    svv = tv * tv - pv
    bv = tv * tv / (1 + pv) - pv
    dv = pv * tv / (1 + pv)
    clim = float(chunk_expression.subs({T: tv, P: pv})) * 0.7
    for H in [3, 4, 10]:
        for cv in [10, 100, 1000]:
            A, B, Cv, W, V, F = exact_plan(av, ev, cv, H)
            j1, r1 = boundary_cost(A, B, Cv, W, V, F[:1].reshape((1, 1, 1)))
            j2, r2 = boundary_cost(A, B, Cv, W, V, F[:2].reshape((2, 1, 1)))
            jh, rh = boundary_cost(A, B, Cv, W, V, (F[:1] / 2).reshape((1, 1, 1)))
            # boundary_cost uses scaled output but unscaled input. Replace input coefficient
            # in cost only through independent phase covariance below, to evaluate true J/c^2.

            def scaled_cost(h, f):
                n = 2
                M = np.eye(n)
                D0 = np.zeros((n, 1))
                N0 = np.zeros((n, n))
                Q = np.zeros((n, n))
                rr = 0.0
                for j in range(h):
                    Lj = np.linalg.matrix_power(A, j) + D0 @ Cv
                    Fj = f[j].reshape(1, 1)
                    Q += Lj.T @ Cv.T @ Cv @ Lj + Cv.T @ Fj.T @ Fj @ Cv / cv**2
                    rr += (
                        np.trace(Cv @ (N0 + D0 @ V @ D0.T) @ Cv.T)
                        + V.item()
                        + np.trace(Fj @ V @ Fj.T) / cv**2
                    )
                    D0 = A @ D0 + B @ Fj
                    N0 = A @ N0 @ A.T + W
                M = np.linalg.matrix_power(A, h) + D0 @ Cv
                Sig = solve_discrete_lyapunov(M, N0 + D0 @ V @ D0.T)
                return float((np.trace(Q @ Sig) + rr) / h), float(max(abs(np.linalg.eigvals(M))))

            jj1, rr1 = scaled_cost(1, F[:1])
            jj2, rr2 = scaled_cost(2, F[:2])
            jjh, rrh = scaled_cost(1, F[:1] / 2)
            finite_checks.append(
                {
                    "a": av,
                    "e": ev,
                    "c": cv,
                    "H": H,
                    "gains": F[:2, 0].tolist(),
                    "gain_limit_error": float(max(abs(F[0, 0] + bv), abs(F[1, 0] - dv))),
                    "normalized_chunk": jj2,
                    "chunk_limit": clim,
                    "chunk_limit_error": abs(jj2 - clim),
                    "rho_original": rr1,
                    "rho_chunk": rr2,
                    "rho_half": rrh,
                    "original": jj1,
                    "half": jjh,
                }
            )
checks["finite_coupling_convergence"] = {
    "passed": all(
        x["gain_limit_error"] < 1e-5 and x["chunk_limit_error"] < 1e-5
        for x in finite_checks
        if x["c"] == 1000
    ),
    "cases": len(finite_checks),
    "max_gain_error_at_1000": max(x["gain_limit_error"] for x in finite_checks if x["c"] == 1000),
    "max_chunk_cost_error_at_1000": max(
        x["chunk_limit_error"] for x in finite_checks if x["c"] == 1000
    ),
}
# Exact stationary-point counts for every empirical oracle system.
oracles = []
for ev in [sp.Rational(0), sp.Rational(1, 3)]:
    for betav in [
        sp.Rational(-1),
        sp.Rational(-1, 2),
        sp.Rational(0),
        sp.Rational(1, 2),
        sp.Rational(1),
    ]:
        sub = {a: sp.Rational(2, 3), c: sp.Integer(10), e: ev, beta: betav}
        ll = L.subs(sub)
        ps = sp.factor(psi.subs(sub))
        rhs = sp.Matrix([1 + betav**2 * k * k, betav * k * k, 1 + k * k])
        ll1 = ll.copy()
        ll1[:, 0] = rhs
        nn = sp.factor((1 + k * k) * (ll1.det() + ps))
        deriv = sp.Poly(sp.expand(sp.diff(nn, k) * ps - nn * sp.diff(ps, k)), k)
        lower = -sp.oo
        upper = sp.oo
        for pp in [1 - Dk, 1 - Tk + Dk, 1 + Tk + Dk]:
            qq = sp.Poly(sp.expand(pp.subs(sub)), k)
            coef = qq.coeff_monomial(k)
            base = qq.coeff_monomial(1)
            if coef > 0:
                lower = max(lower, -base / coef)
            elif coef < 0:
                upper = min(upper, -base / coef)
            else:
                assert base > 0
        root_count = int(deriv.count_roots(lower, upper))
        assert (
            lower < upper
            and root_count == 1
            and ps.subs(k, lower) == 0
            and ps.subs(k, upper) == 0
            and nn.subs(k, lower) > 0
            and nn.subs(k, upper) > 0
        )
        intervals = deriv.intervals(eps=sp.Rational(1, 10**20))
        inside = [(ab, mult) for ab, mult in intervals if ab[0] > lower and ab[1] < upper]
        assert len(inside) == 1
        ab = inside[0][0]
        kr = (ab[0] + ab[1]) / 2
        jvalue = float((nn / ps).subs(k, kr))
        AA = np.array([[float(ev), 10.0], [0.0, 2 / 3]])
        BB = np.array([[float(betav)], [1.0]])
        CC = np.array([[1.0, 0.0]])
        jj, rho = boundary_cost(AA, BB, CC, np.eye(2), np.eye(1), np.array([[[float(kr)]]]))
        oracles.append(
            {
                "e": str(ev),
                "beta": str(betav),
                "stability_interval": [str(lower), str(upper)],
                "stationary_points": root_count,
                "minimizing_gain": str(kr),
                "cost": jvalue,
                "independent_lyapunov_cost": jj,
                "relative_cost_error": abs(jj - jvalue) / max(1, jvalue),
                "rho": rho,
            }
        )
checks["oracle_global_minima"] = {
    "passed": max(z["relative_cost_error"] for z in oracles) < 1e-12,
    "systems": len(oracles),
    "max_relative_cost_error": max(z["relative_cost_error"] for z in oracles),
}
report = {
    "checks": checks,
    "all_checks_passed": all(x["passed"] for x in checks.values()),
    "finite_coupling_cases": finite_checks,
    "oracle_cases": oracles,
}
(OUT / "independent_math_results.json").write_text(
    json.dumps(report, indent=2, default=lambda x: x.item() if isinstance(x, np.generic) else str(x))
)
print(
    json.dumps(
        {
            "all_checks_passed": report["all_checks_passed"],
            "number_of_checks": len(checks),
            "numeric_checks": {
                k: v
                for k, v in checks.items()
                if "cases" in v
                or "systems" in v
                or k in ["threshold_value", "general_cost_independent_periodic_realization"]
            },
        },
        indent=2,
        default=lambda x: x.item() if isinstance(x, np.generic) else str(x),
    )
)

if not report["all_checks_passed"]:
    raise AssertionError("A mathematical check failed. See the generated report.")
