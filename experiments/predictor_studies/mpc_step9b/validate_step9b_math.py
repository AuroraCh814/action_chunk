"""Independent checks of the statistical and control mappings before training validation."""
import json
from pathlib import Path
import numpy as np
from scipy.linalg import block_diag
from step9b_directional import *

def validate():
    rng=np.random.default_rng(20261030);errs=dict(lag_covariance=0.,variance=0.,population_cost=0.,directional_derivative=0.,planner_remainder_ratio=0.)
    checks=dict(models=0,dense_variance=0,derivatives=0,planner_remainders=0)
    for case in plants():
      for q in [1,2]:
        mo=build(case,q);A=mo['A'];m,d=mo['m'],mo['d'];dim=m+d;F=mo['F'];G=mo['G'];base=mo['lag_base']
        for k in [base,base+1,base+5,base+15]:
            direct=mo['T']@raw_cov(*case[1:],mo['items'],k)@mo['T'].T
            analytic=mo['tail_L']@np.linalg.matrix_power(A,k-base).T@mo['tail_O']
            errs['lag_covariance']=max(errs['lag_covariance'],nf(direct-analytic));assert np.allclose(direct,analytic,atol=1e-10)
        for j,h in enumerate([1,2]):
            old=cost(*full_blocks(*case[1:],F,h));err=abs(old['J']-mo['models'][j]['J'])
            errs['population_cost']=max(errs['population_cost'],err);assert err<1e-9
        for N in [3,19,27]:
            lags=[mo['T']@raw_cov(*case[1:],mo['items'],k)@mo['T'].T for k in range(N)]
            KN=np.block([[lags[j-i] if j>=i else lags[i-j].T for j in range(N)] for i in range(N)])
            for mat in [score_matrix(mo['direction']),sym(rng.normal(size=(dim,dim)))]:
                BN=np.kron(np.eye(N),mat)/N
                exact=2*np.trace((BN@KN)@(BN@KN));formula=directional_variance(mo,mat,N)
                err=abs(exact-formula);errs['variance']=max(errs['variance'],err);assert err<1e-8*max(1,abs(exact));checks['dense_variance']+=1
            assert np.linalg.eigvalsh(KN)[-1]<mo['dependence_bound']+1e-10
        for rep in range(12):
            X=rng.normal(size=(m,d));X/=nf(X);E=mo['Rh']@X@mo['Vi'];dx=mo['J']@X.reshape(-1)
            step=1e-5;vals=[]
            for sg in [1,-1]:
                FF=planner(G+sg*step*E,q)
                js=[cost(*full_blocks(*case[1:],FF,h))['J'] for h in [1,2]];vals.append(js[1]-js[0])
            fd=(vals[0]-vals[1])/(2*step);pred=float(mo['direction'].reshape(-1)@X.reshape(-1))
            errs['directional_derivative']=max(errs['directional_derivative'],abs(fd-pred));assert abs(fd-pred)<1e-5;checks['derivatives']+=1
            e=.1/(mo['planner_k1']+np.sqrt(mo['planner_k2'])+1)*rng.uniform(.1,1)
            FF=planner(G+e*E,q);res=nf(FF[:2]-F[:2]-e*dx.reshape(2,q));bound=planner_remainder(mo,e)
            assert res<=bound+1e-12;errs['planner_remainder_ratio']=max(errs['planner_remainder_ratio'],res/bound);checks['planner_remainders']+=1
        checks['models']+=1
    r=dict(checks=checks,maximum_errors=errs)
    Path(__file__).with_name('step9b_math_validation.json').write_text(json.dumps(r,indent=2));return r

if __name__=='__main__':print(json.dumps(validate(),indent=2))
