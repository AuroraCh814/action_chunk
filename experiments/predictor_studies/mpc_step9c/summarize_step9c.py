"""Aggregate the fixed validation, keeping abstentions distinct from coverage."""
from pathlib import Path
import json
import numpy as np
HERE=Path(__file__).resolve().parent

def main():
    raw=json.loads((HERE/'step9c_raw.json').read_text());cal={r['key']:r for r in json.loads((HERE/'step9c_calibration_summary.json').read_text())}
    groups=[];cases=['beneficial','harmful','near_tie','original'];Ns=[32,128,512,2048,8192]
    for ci,case in enumerate(cases):
      for q in [1,2]:
       for di in [0,1]:
        for N in Ns:
          rr=[r for r in raw if (r['case'],r['q'],r['design'],r['N'])==(case,q,di,N)]
          good=[r for r in rr if r['stable']];gate=[r for r in rr if r['finite_gate']];cc=cal[f'c{ci}_q{q}_d{di}_N{N}']
          err=np.array([r['gap_error'] for r in good]);lin=np.array([r['linear'] for r in good]);quad=np.array([r['quadratic'] for r in good]);poly=lin+quad
          f1=err-lin;f2=err-poly
          row=dict(case=case,q=q,method=rr[0]['method'],design=di,mode=rr[0]['mode'],N=N,total=len(rr),stable=len(good),unstable=len(rr)-len(good),
            population_gap=rr[0]['population_gap'],mean_gap=float(np.mean([r['gap'] for r in good])),h2_wins=sum(r['gap']<0 for r in good),
            mean_gap_error=float(err.mean()),mean_linear=float(lin.mean()),mean_quadratic=float(quad.mean()),mean_polynomial=float(poly.mean()),
            gap_sd=float(np.std(err,ddof=1)),empirical_linear_sd=float(np.std(lin,ddof=1)),empirical_polynomial_sd=float(np.std(poly,ddof=1)),
            first_order_rmse=float(np.sqrt(np.mean(f1*f1))),second_order_rmse=float(np.sqrt(np.mean(f2*f2))),
            linear_quadratic_covariance=float(np.cov(lin,quad)[0,1]),quadratic_sd=float(np.std(quad,ddof=1)),
            predicted_first_sd=float(np.sqrt(cc['linear_variance'])),predicted_gaussian_second_sd=float(np.sqrt(cc['gaussian_polynomial_variance'])),
            calibrated_polynomial_sd=cc['empirical_polynomial_sd'],polynomial_mean_formula=cc['polynomial_mean'],
            normal_first_covered=sum(r['normal_first_covered'] for r in rr),normal_bias_only_covered=sum(r['normal_bias_only_covered'] for r in rr),
            normal_gaussian_second_covered=sum(r['normal_gaussian_second_covered'] for r in rr),polynomial_only_covered=sum(r['polynomial_only_covered'] for r in rr),
            calibration_polynomial_covered=sum(r['polynomial_calibration_covers_itself'] for r in rr),
            finite_gate=len(gate),finite_abstained=len(rr)-len(gate),finite_interval_misses=sum(r['finite_interval_miss'] for r in rr),
            finite_cubic_bound_violations=sum(r['finite_cubic_bound_violation'] for r in rr),
            finite_sign_certificates=sum(bool(r['finite_choice']) for r in rr),finite_wrong_signs=sum(r['finite_choice_wrong'] for r in rr),
            finite_population_preserved=sum(r['finite_preserves_population'] for r in rr),
            median_cubic_bound=float(np.median([r['cubic_bound'] for r in gate])) if gate else None,
            max_cubic_ratio=max([abs(r['second_order_residual'])/max(r['cubic_bound'],1e-300) for r in gate],default=None),
            polynomial_lower=cc['q_lower'],polynomial_upper=cc['q_upper'])
          row['rmse_reduction']=row['first_order_rmse']/row['second_order_rmse']
          for field in ['quadratic_gram','quadratic_planner','quadratic_cost']:
              vv=np.array([r[field] for r in good]);row[field+'_mean']=float(vv.mean());row[field+'_sd']=float(vv.std(ddof=1))
          groups.append(row)
    pooled=[]
    for q in [1,2]:
      for N in Ns:
        rr=[r for r in raw if r['q']==q and r['N']==N]
        row=dict(q=q,N=N,total=len(rr))
        for field in ['stable','normal_first_covered','normal_bias_only_covered','normal_gaussian_second_covered','polynomial_only_covered','finite_gate','finite_interval_miss','finite_choice_wrong','finite_cubic_bound_violation']:
            row[field]=sum(r[field] for r in rr)
        row['sign_certificates']=sum(bool(r['finite_choice']) for r in rr);pooled.append(row)
    out=dict(fresh_training_datasets=2400,calibration_datasets=7992,paired_comparisons=len(raw),
        unstable=sum(not r['stable'] for r in raw),finite_cubic_violations=sum(r['finite_cubic_bound_violation'] for r in raw),
        finite_interval_misses=sum(r['finite_interval_miss'] for r in raw),wrong_certified_signs=sum(r['finite_choice_wrong'] for r in raw),
        rows=groups,pooled=pooled)
    (HERE/'step9c_validation_summary.json').write_text(json.dumps(out,indent=2))
    print(json.dumps({k:v for k,v in out.items() if k not in ['rows','pooled']},indent=2))
    print('N=8192 trajectory groups:')
    for r in groups:
      if r['N']==8192 and r['design']==0:
        print(r['case'],r['method'],{k:r[k] for k in ['normal_first_covered','normal_bias_only_covered','normal_gaussian_second_covered','polynomial_only_covered','rmse_reduction','finite_gate','finite_sign_certificates','finite_interval_misses','finite_wrong_signs']})

if __name__=='__main__':main()
