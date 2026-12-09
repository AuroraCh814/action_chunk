"""Compare separately computed certificates and physical realizations."""
from pathlib import Path
import json, math

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
def key(r):return r['plant'],r['mode'],r['p']
ind=json.loads((HERE/'independent_results.json').read_text())
main=json.loads((ROOT/'experiment/population_results.json').read_text())
checks=json.loads((ROOT/'experiment/numerical_checks.json').read_text())
mi={key(r):r for r in main};ci={key(r):r for r in checks};rows=[]
for r in ind['rows']:
    k=key(r);m=mi[k];c=ci[k]
    comparisons={
      'B2':abs(r['B2']-m['B2']), 'Dref':abs(r['Dref']-m['Dref']),
      'eta_raw':abs(r['eta']-m['eta']['raw']),
      'kappa_raw':abs(r['kappa']-m['kappa']['raw']),
      'forcing_prior':abs(r['Eprior']-m['forcing']['forgotten_prior_energy']),
      'forcing_gains':abs(r['Egain']-sum(m['forcing']['innovation_energies'])),
      'forcing_total':abs(r['Etotal']-m['forcing']['E2']),
      'physical_J':abs(r['physical']['cost']-c['actual']['J']),
      'physical_rho':abs(r['physical']['rho']-c['actual']['rho']),
      'physical_D':abs(r['penalty']['D']-c['actual']['D'])}
    applicable=(m['U'] is not None and r['U'] is not None)
    if applicable:comparisons['U_scaled']=abs(r['U']-m['U'])/max(1.,abs(r['U']))
    tol=1e-10*max(1.,abs(c['actual']['J']))
    below_resolution=(abs(r['penalty']['D'])<tol and abs(c['actual']['D'])<tol)
    rows.append(dict(plant=k[0],mode=k[1],p=k[2],absolute_discrepancies=comparisons,
      eta_upper_exceeds_independent=m['eta']['upper']>=r['eta'],
      kappa_upper_exceeds_independent=m['kappa']['upper']>=r['kappa'],
      applicability_agrees=(m['U'] is None)==(r['U'] is None),
      independent_U=r['U'],main_U=m['U'],
      independent_raw_D=r['penalty']['D'],main_raw_D=c['actual']['D'],
      physical_D_below_resolution=below_resolution,numerical_resolution_tolerance=tol,
      raw_bound_inequality=(r['penalty']['D']<=r['U']) if applicable else None,
      bound_with_numerical_tolerance=(r['penalty']['D']<=r['U']+tol) if applicable else None))
metrics=sorted(set(k for r in rows for k in r['absolute_discrepancies']))
out=dict(description='Independent 80-digit certificate versus double implementation; raw physical penalty retained, tiny values flagged.',
    rows=rows,maximum_discrepancies={m:max(r['absolute_discrepancies'].get(m,0) for r in rows) for m in metrics},
    all_applicability_agrees=all(r['applicability_agrees'] for r in rows),
    all_upper_transfer_norms_exceed_independent=all(r['eta_upper_exceeds_independent'] and r['kappa_upper_exceeds_independent'] for r in rows),
    all_applicable_bounds_with_numerical_tolerance=all(r['bound_with_numerical_tolerance'] for r in rows if r['bound_with_numerical_tolerance'] is not None),
    below_physical_resolution_count=sum(r['physical_D_below_resolution'] for r in rows),
    raw_inequality_violations_count=sum(r['raw_bound_inequality'] is False for r in rows),
    claim_limit='Not formal interval arithmetic; transfer norm inflation is separately checked on rounded matrices, full reference solves are independently checked at 80 digits.')
(HERE/'cross_implementation_checks.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
print(json.dumps({k:v for k,v in out.items() if k!='rows'},indent=2))
