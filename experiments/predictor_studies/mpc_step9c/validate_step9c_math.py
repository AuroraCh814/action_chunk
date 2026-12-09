"""Deterministic checks independent of calibration and held-out training seeds."""
from pathlib import Path
import json
import numpy as np
from step9c_second_order import *

def gap_at(mo,F):
    vals=[cost(*full_blocks(mo['A'],mo['B'],mo['W'],mo['V'],F,h)) for h in [1,2]]
    assert all(x['stable'] for x in vals)
    return vals[1]['J']-vals[0]['J']

def direct_gradient(mo,F):
    out=[]
    for h in [1,2]:
        M,N,Q,k,D=gain_blocks(mo['A'],mo['B'],mo['W'],mo['V'],F,h)
        S=lyap(M,N);V=lyap(M.T,Q);g=[]
        for ij in np.ndindex(F[:2].shape):
            e=np.zeros_like(F);e[ij]=1
            Me,_,_,_,De=gain_blocks(mo['A'],mo['B'],mo['W'],mo['V'],F+e,h)
            E=Me-M;D1=De-D
            g.append(np.trace((D.T@D1+D1.T@D+E.T@V@M+M.T@V@E)@S))
        out.append(np.array(g))
    return out[1]-out[0]

def main():
    rng=np.random.default_rng(20261031);counts=dict(models=0,hessian_directions=0,moment_covariance=0,dense_variance=0,expansion_directions=0,cubic_bound=0)
    errors=dict(hessian=0.,moment_covariance=0.,dense_variance=0.,quadratic_identity=0.,gain_quadratic_identity=0.,cubic_bound_ratio=0.)
    scaling=[]
    for case in plants():
      for q in [1,2]:
        mo=build_second(case,q);counts['models']+=1
        for N in [1,3,13,19,100]:
          for independent in [False,True]:
            cov=moment_covariance(mo,N,independent)
            assert np.linalg.eigvalsh(cov).min()>-1e-9
            w=rng.normal(size=mo['moment_dim']);w/=np.linalg.norm(w)
            b=np.einsum('i,ijk->jk',w,mo['moment_B'])
            err=abs(w@cov@w-directional_variance(mo,b,N,independent))
            errors['moment_covariance']=max(errors['moment_covariance'],float(err));counts['moment_covariance']+=1
        N=3;dim=mo['d']+mo['m'];stack=np.block([[mo['gam'][j-i] if j>=i else mo['gam'][i-j].T for j in range(N)] for i in range(N)])
        for rep in range(2):
            w=rng.normal(size=mo['moment_dim']);w/=np.linalg.norm(w);b=np.einsum('i,ijk->jk',w,mo['moment_B'])
            bb=np.kron(np.eye(N),b)/N
            v=float(2*np.trace(bb@stack@bb@stack));err=abs(v-w@moment_covariance(mo,N)@w)
            errors['dense_variance']=max(errors['dense_variance'],float(err));counts['dense_variance']+=1
        for rep in range(12):
            e=rng.normal(size=mo['Fa'].shape);e/=nf(e);eps=1e-5
            gplus=direct_gradient(mo,mo['Fa']+eps*e);gminus=direct_gradient(mo,mo['Fa']-eps*e)
            err=float(np.linalg.norm((gplus-gminus)/(2*eps)-mo['gap_Hessian']@e.reshape(-1)))
            errors['hessian']=max(errors['hessian'],err);counts['hessian_directions']+=1
            C=rng.normal(size=(mo['m'],mo['d']));C/=nf(C)
            A=sym(rng.normal(size=(mo['d'],mo['d'])));A/=nf(A)
            w=moment_vector(mo,C,A);g1,g2=gain_terms(mo,C,A)
            quad=mo['grad']@g2+.5*g1@mo['gap_Hessian']@g1
            errors['quadratic_identity']=max(errors['quadratic_identity'],abs(float(quad-w@mo['quadratic']@w)))
            one=[]
            for scale in [.02,.01,.005]:
                G=mo['G']+mo['Rh']@np.linalg.solve((np.eye(mo['d'])+scale*A).T,(scale*C).T).T@mo['Vi']
                F=planner(G,q);result=evaluate_expansion(mo,scale*C,scale*A,F)
                err=abs(gap_at(mo,F)-mo['gap']-result['polynomial'])
                assert np.isfinite(result['cubic_bound'])
                assert err<=result['cubic_bound']+2e-11
                errors['cubic_bound_ratio']=max(errors['cubic_bound_ratio'],float(err/result['cubic_bound']))
                one.append(err);counts['cubic_bound']+=1
                errors['gain_quadratic_identity']=max(errors['gain_quadratic_identity'],abs(result['quadratic']-(result['quadratic_gram']+result['quadratic_planner']+result['quadratic_cost'])))
            if min(one)>1e-10:scaling.append(float(np.log2(one[0]/one[1])))
            counts['expansion_directions']+=1
    assert errors['hessian']<2e-5
    assert errors['moment_covariance']<1e-9
    assert errors['dense_variance']<1e-10
    assert errors['quadratic_identity']<1e-9
    report=dict(checks=counts,maximum_errors=errors,cubic_scaling_orders=dict(min=min(scaling),median=float(np.median(scaling)),max=max(scaling)))
    (HERE/'step9c_math_validation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':main()
