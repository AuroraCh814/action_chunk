"""Reproduce population diagnostics and the paired statistical geometry."""
from pathlib import Path
import json
import numpy as np
from step9b_directional import *
HERE=Path(__file__).resolve().parent

def main():
    rows=[];development=[]
    for case in plants():
      for q in [1,2]:
        mo=build(case,q);r=population_report(mo);r['statistical_geometry']=[]
        dev=population_report(mo);dev['confidence']=[]
        for independent in [False,True]:
            cc=confidence(mo,8192,independent);BD=score_matrix(mo['direction']);K=1 if independent else mo['dependence_bound'];t=np.log(2*cc['union_count']/.05)
            D1=(mo['models'][0]['gradient']@mo['J']).reshape(mo['m'],mo['d']);D2=(mo['models'][1]['gradient']@mo['J']).reshape(mo['m'],mo['d'])
            v1=directional_variance(mo,score_matrix(D1),None,independent);v2=directional_variance(mo,score_matrix(D2),None,independent);vg=cc['long_run_variance']
            cc.update(mode='independent_stationary_windows' if independent else 'stationary_trajectory',
                coarse_directional_bound=float(2*K*nf(BD)*np.sqrt(t/8192)+2*K*n2(BD)*t/8192),
                individual_cost_variances=[v1,v2],cost_change_covariance=(v1+v2-vg)/2,
                paired_sd_ratio=float(np.sqrt(vg)/(np.sqrt(v1)+np.sqrt(v2))))
            r['statistical_geometry'].append(cc)
            for N in [8192,131072,1048576]:
                c=confidence(mo,N,independent);c['independent']=independent;dev['confidence'].append(c)
        rows.append(r);development.append(dev)
    (HERE/'step9b_population_geometry.json').write_text(json.dumps(rows,indent=2))
    (HERE/'population_development.json').write_text(json.dumps(development,indent=2))

if __name__=='__main__':main()
