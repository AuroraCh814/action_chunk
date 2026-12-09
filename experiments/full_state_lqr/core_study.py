"""Frozen deterministic full-state chunking study. Run: python core_study.py.

All reported costs are averages per physical time step, not per block.
The phase-augmented evaluator is a separate implementation of the same policy.
The gain scaling diagnostic uses the TRUE plant and is explicitly an oracle.
"""
from pathlib import Path
import json, csv
import numpy as np
from scipy.linalg import solve_discrete_are, solve_discrete_lyapunov

BASE = Path(__file__).resolve().parent
OUT = BASE / 'outputs'
OUT.mkdir(exist_ok=True)
PROTOCOL = json.loads((BASE / "protocol.json").read_text())


def rho(M):
    return float(np.max(np.abs(np.linalg.eigvals(M))))


def lqr(A, B, Q, R):
    P = solve_discrete_are(A, B, Q, R)
    F = -np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
    return P, F


def phase_augmented_audit(A, B, W, Q, R, Ks):
    """Independent periodic augmented z=(current x, last sampled x)."""
    n = len(A)
    h = len(Ks)
    Ts, Ns = [], []
    for j, K in enumerate(Ks):
        if j < h - 1:
            T = np.block([[A, B @ K], [np.zeros((n,n)), np.eye(n)]])
            N = np.block([[W, np.zeros((n,n))], [np.zeros((n,n)), np.zeros((n,n))]])
        else:
            T = np.block([[A, B @ K], [A, B @ K]])
            N = np.block([[W, W], [W, W]])
        Ts.append(T)
        Ns.append(N)
    Tcycle = np.eye(2*n)
    Ncycle = np.zeros((2*n,2*n))
    for T, N in zip(Ts, Ns):
        Tcycle = T @ Tcycle
        Ncycle = T @ Ncycle @ T.T + N
    Z = solve_discrete_lyapunov(Tcycle, Ncycle)
    costs, energies, inputs, phases = [], [], [], []
    for K, T, N in zip(Ks, Ts, Ns):
        Px = Z[:n,:n]
        Pu = K @ Z[n:,n:] @ K.T
        costs.append(float(np.trace(Q @ Px) + np.trace(R @ Pu)))
        energies.append(float(np.trace(Px)))
        inputs.append(float(np.trace(Pu)))
        phases.append(Px.copy())
        Z = T @ Z @ T.T + N
    return float(np.mean(costs)), float(np.mean(energies)), float(np.mean(inputs)), phases


def evaluate(A, B, W, Q, R, F, Rhat, h, oracle=None, audit=True):
    n = len(A)
    Ks, Ls, Ss = [], [np.eye(n)], [np.zeros((n,n))]
    Rpower = np.eye(n)
    for j in range(h):
        K = F @ Rpower
        Ks.append(K)
        Ls.append(A @ Ls[-1] + B @ K)
        Ss.append(A @ Ss[-1] @ A.T + W)
        Rpower = Rhat @ Rpower
    rad = rho(Ls[-1])
    result = {"h":h, "rho_block":rad, "rho_per_step":rad**(1/h),
              "stable":bool(rad < 1 - 1e-10), "J":None,
              "state_energy":None, "input_energy":None}
    if not result["stable"]:
        return result
    P0 = solve_discrete_lyapunov(Ls[-1], Ss[-1])
    P0 = (P0 + P0.T)/2
    assert np.min(np.linalg.eigvalsh(P0)) > -1e-8
    phase_P = [L @ P0 @ L.T + S for L,S in zip(Ls[:-1],Ss[:-1])]
    phase_U = [K @ P0 @ K.T for K in Ks]
    phase_J = [float(np.trace(Q @ P) + np.trace(R @ U)) for P,U in zip(phase_P,phase_U)]
    J = float(np.mean(phase_J))
    V = float(np.mean([np.trace(P) for P in phase_P]))
    U = float(np.mean([np.trace(P) for P in phase_U]))
    result.update(J=J,state_energy=V,input_energy=U,
                  phase_state_energy=[float(np.trace(P)) for P in phase_P],
                  phase_cost=phase_J, boundary_covariance=P0.tolist())
    residual = np.linalg.norm(P0-Ls[-1]@P0@Ls[-1].T-Ss[-1]) / max(1,np.linalg.norm(P0))
    result["lyapunov_relative_residual"] = float(residual)
    if oracle is not None:
        Ps, Fs = oracle
        Sstar = R + B.T @ Ps @ B
        C = float(np.mean([np.trace(Sstar @ (K-Fs@L) @ P0 @ (K-Fs@L).T)
                           for K,L in zip(Ks,Ls[:-1])]))
        N = float(np.mean([np.trace(Sstar @ Fs @ S @ Fs.T) for S in Ss[:-1]]))
        Jstar = float(np.trace(Ps @ W))
        err = abs(J-Jstar-C-N) / max(1,J)
        result.update(oracle_J=Jstar,calibration_term=C,postponed_feedback_term=N,
                      oracle_identity_relative_error=float(err))
        assert J >= Jstar - 1e-8*max(1,Jstar)
        assert err < 1e-8, (J,Jstar,C,N,err)
    if audit:
        Ja,Va,Ua,Pas = phase_augmented_audit(A,B,W,Q,R,Ks)
        err = max(abs(Ja-J),abs(Va-V),abs(Ua-U))/max(1,J,V,U)
        result["augmented_relative_error"] = float(err)
        assert err < 1e-8, (Ja,J,err)
        assert max(np.linalg.norm(Pa-P)/max(1,np.linalg.norm(P)) for Pa,P in zip(Pas,phase_P)) < 1e-8
        if h == 1:
            Pd = solve_discrete_lyapunov(A+B@F,W)
            Jd = float(np.trace((Q+F.T@R@F)@Pd))
            result["h1_direct_relative_error"] = abs(Jd-J)/max(1,J)
            assert abs(Jd-J)/max(1,J) < 1e-8
    return result


def calibration_scan(A,B,W,Q,R,F):
    alphas = sorted(set([float(round(a,8)) for a in np.arange(.05,2.00001,.005)]+[1.]))
    choices=[]
    for alpha in alphas:
        K=alpha*F
        M=A+B@K
        if rho(M) < 1-1e-10:
            P=solve_discrete_lyapunov(M,W)
            J=float(np.trace((Q+K.T@R@K)@P))
            choices.append((J,alpha,float(np.trace(P))))
    if not choices:
        return {"oracle_scale_J":None,"oracle_scale_alpha":None,"oracle_scale_state_energy":None}
    J,alpha,V=min(choices)
    return {"oracle_scale_J":J,"oracle_scale_alpha":alpha,"oracle_scale_state_energy":V}


def main():
    rows=[]
    models=[]
    for name,plant in PROTOCOL["plants"].items():
        A,B=np.array(plant["A"]),np.array(plant["B"])
        n,m=B.shape
        Q,W,R=np.eye(n),np.eye(n),np.eye(m)
        oracle=lqr(A,B,Q,R)
        for delta in PROTOCOL["delta"]:
            for beta in PROTOCOL["beta"]:
                Ahat=A+delta*np.eye(n)
                Bhat=(1+beta)*B
                Pnom,F=lqr(Ahat,Bhat,Q,R)
                Rhat=Ahat+Bhat@F
                calibration=calibration_scan(A,B,W,Q,R,F)
                base={"plant":name,"delta":delta,"beta":beta,"nominal_gain":F.tolist(),
                      "nominal_rho":rho(Rhat),"oracle_gain":oracle[1].tolist(),
                      "oracle_J":float(np.trace(oracle[0]@W)),**calibration}
                cell=[]
                for h in PROTOCOL["execution_horizons"]:
                    row={**base,**evaluate(A,B,W,Q,R,F,Rhat,h,oracle)}
                    cell.append(row)
                baseline=cell[0]
                for row in cell:
                    if baseline["stable"] and row["stable"]:
                        row["cost_difference_vs_h1"]=row["J"]-baseline["J"]
                        row["relative_cost_benefit"]=1-row["J"]/baseline["J"]
                        row["state_difference_vs_h1"]=row["state_energy"]-baseline["state_energy"]
                        row["relative_state_benefit"]=1-row["state_energy"]/baseline["state_energy"]
                        delta_check=(row["calibration_term"]-baseline["calibration_term"]+row["postponed_feedback_term"])
                        assert abs(delta_check-row["cost_difference_vs_h1"])/max(1,row["J"],baseline["J"]) < 1e-8
                    else:
                        row.update(cost_difference_vs_h1=None,relative_cost_benefit=None,
                                   state_difference_vs_h1=None,relative_state_benefit=None)
                    if delta==0 and beta==0 and row["stable"]:
                        assert row["calibration_term"] < 1e-8
                        assert row["J"] >= baseline["J"]-1e-8
                stable=[x for x in cell if x["stable"]]
                best=min(stable,key=lambda x:x["J"]) if stable else None
                model={**base,"h1_stable":baseline["stable"],"h1_J":baseline["J"],
                       "best_chunk_h":best["h"] if best else None,
                       "best_chunk_J":best["J"] if best else None,
                       "stable_horizons":[x["h"] for x in stable],
                       "any_cost_benefit":any(x["relative_cost_benefit"] is not None and x["relative_cost_benefit"]>1e-9 for x in cell),
                       "any_state_benefit":any(x["relative_state_benefit"] is not None and x["relative_state_benefit"]>1e-9 for x in cell)}
                model["best_chunk_beats_oracle_scale"]=bool(best is not None and calibration["oracle_scale_J"] is not None and best["J"] < calibration["oracle_scale_J"]-1e-9)
                models.append(model)
                rows.extend(cell)
    candidates=[r for r in rows if r["h"]>1 and r["stable"] and r["relative_cost_benefit"] is not None]
    selected={"largest_cost_benefit":max(candidates,key=lambda x:x["relative_cost_benefit"]),
              "largest_state_benefit":max(candidates,key=lambda x:x["relative_state_benefit"]),
              "fixed_zero_error_scalar":[r for r in rows if r["plant"]=="scalar_unstable" and r["delta"]==0 and r["beta"]==0]}
    counts={}
    for name in PROTOCOL["plants"]:
        rr=[r for r in rows if r["plant"]==name]
        mm=[m for m in models if m["plant"]==name]
        counts[name]={"cells":len(rr),"stable_cells":sum(r["stable"] for r in rr),
                      "unstable_cells":sum(not r["stable"] for r in rr),
                      "stable_h1_models":sum(m["h1_stable"] for m in mm),
                      "models_with_cost_benefit":sum(m["any_cost_benefit"] for m in mm),
                      "models_with_state_benefit":sum(m["any_state_benefit"] for m in mm),
                      "models_best_chunk_beats_oracle_scale":sum(m["best_chunk_beats_oracle_scale"] for m in mm),
                      "cost_improving_cells":sum(r["relative_cost_benefit"] is not None and r["relative_cost_benefit"]>1e-9 for r in rr),
                      "state_improving_cells":sum(r["relative_state_benefit"] is not None and r["relative_state_benefit"]>1e-9 for r in rr),
                      "stable_counts_by_h":{str(h):sum(r["stable"] for r in rr if r["h"]==h) for h in PROTOCOL["execution_horizons"]}}
    stable=[r for r in rows if r["stable"]]
    summary={"counts":counts,"total_cells":len(rows),"total_stable":len(stable),
             "max_augmented_relative_error":max(r["augmented_relative_error"] for r in stable),
             "max_oracle_identity_relative_error":max(r["oracle_identity_relative_error"] for r in stable),
             "max_lyapunov_relative_residual":max(r["lyapunov_relative_residual"] for r in stable),
             "selection_is_exploratory":True,
             "selection_interpretation":"Maximum signed benefit may be negative. In that case it is the least harmful tested chunk, not a beneficial result.",
             "stable_chunk_comparisons":len(candidates),
             "oracle_scale_improves_h1_models":sum(m["oracle_scale_J"] is not None and m["h1_J"] is not None and m["oracle_scale_J"]<m["h1_J"]-1e-9 for m in models)}
    payload={"protocol":PROTOCOL,"summary":summary,"models":models,"selected":selected,"rows":rows}
    (OUT/"core_results.json").write_text(json.dumps(payload,indent=2))
    scalar_keys=list(dict.fromkeys(k for row in rows for k,v in row.items() if not isinstance(v,list)))
    with (OUT/"core_results.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=scalar_keys,extrasaction="ignore")
        writer.writeheader();writer.writerows(rows)
    (OUT/"core_summary.json").write_text(json.dumps({"summary":summary,"selected":selected},indent=2))
    print(json.dumps(summary,indent=2))
    for name,r in selected.items():
        if isinstance(r,list):
            print(name,[(x["h"],round(x["J"],6),round(x["state_energy"],6)) for x in r])
        else:
            print(name,{k:r[k] for k in ["plant","delta","beta","h","J","state_energy","relative_cost_benefit","relative_state_benefit","oracle_scale_J","oracle_scale_alpha","oracle_J","calibration_term","postponed_feedback_term"]})


if __name__ == "__main__":
    main()
