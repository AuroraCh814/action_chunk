"""Reconstruct the preidentified Step 9B failure; this is not fresh evidence."""
import json
import numpy as np
from step9c_second_order import *
from run_step9c_validation import moments
from run_step9b_validation import simulate_batch

def main():
    old=HERE.parent/'mpc_step9b';records=json.loads((old/'step9b_raw.json').read_text())
    selected={r['rep']:r for r in records if (r['case'],r['method'],r['mode'],r['N'])==('harmful','previous_input','stationary_trajectory',8192)}
    fits=np.load(old/'step9b_full_fits.npz')['G'];case=plants()[1];mo=build_second(case,2,10);out=[];maxerr=0.
    for begin in range(0,300,20):
        reps=list(range(begin,min(begin+20,300)));seeds=[np.random.SeedSequence([20261029,1,0,r]) for r in reps]
        data=simulate_batch(case,seeds,8192,10,False);ww,CC,AA,gram,cross=moments(mo,data,8192)
        GG=np.linalg.solve(gram,cross.transpose(0,2,1)).transpose(0,2,1)
        for j,r in enumerate(reps):
            oldrow=selected[r];G=GG[j];maxerr=max(maxerr,float(np.max(abs(G-fits[oldrow['G_row_index']]))))
            ex=evaluate_expansion(mo,CC[j],AA[j],planner(G,2))
            assert abs(ex['linear']-oldrow['linear_influence'])<1e-10
            out.append(dict(rep=r,seed_entropy=oldrow['seed_entropy'],gap_error=oldrow['gap_error'],**ex,
                first_order_residual=oldrow['gap_error']-ex['linear'],second_order_residual=oldrow['gap_error']-ex['polynomial'],
                original_normal_covered=oldrow['approximate_95_covers']))
    assert maxerr<1e-12
    error=np.array([r['gap_error'] for r in out]);linear=np.array([r['linear'] for r in out]);poly=np.array([r['polynomial'] for r in out])
    summary=dict(case='harmful',method='previous_input',mode='stationary_trajectory',N=8192,replicates=300,
        provenance='Deterministic replay of the previously reported Step 9B failure, not new independent fits',
        maximum_fitted_G_discrepancy=maxerr,original_normal_coverage=sum(r['original_normal_covered'] for r in out),
        observed_gap_sd=float(np.std(error,ddof=1)),linear_sd=float(np.std(linear,ddof=1)),polynomial_sd=float(np.std(poly,ddof=1)),
        first_order_rmse=float(np.sqrt(np.mean((error-linear)**2))),second_order_rmse=float(np.sqrt(np.mean((error-poly)**2))),
        mean_gap_error=float(error.mean()),mean_polynomial=float(poly.mean()),finite_bounds=sum(np.isfinite(r['cubic_bound']) for r in out),
        bound_violations=sum(abs(r['second_order_residual'])>r['cubic_bound']+1e-9 for r in out))
    (HERE/'step9b_failure_replay.json').write_text(json.dumps(dict(summary=summary,rows=out),indent=2,default=json_default))
    print(json.dumps(summary,indent=2,default=json_default))

if __name__=='__main__':main()
