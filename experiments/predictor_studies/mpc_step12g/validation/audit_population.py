"""Independent Step 12G history geometry and population certificate audit.

Rebuilds finite-window memory envelopes with 80-digit arithmetic and direct
Gaussian conditioning, then checks cost derivatives with a separate physical
evaluation. No Step 12G production routine is imported.
"""
from pathlib import Path
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import importlib.util,json,hashlib
import numpy as np
import mpmath as mp
from scipy.linalg import solve_discrete_lyapunov

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;BASE=ROOT/'baseline'
if not (BASE/'mpc_step12f').exists():BASE=ROOT.parent
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
old=load('step12g_independent_80digit',BASE/'mpc_step12a/validation/independent_step12a.py')
pair=load('step12g_independent_paired',BASE/'mpc_step12e/validation/audit_paired.py')
law=load('step12g_independent_training',BASE/'mpc_step12b/statistics/dependent_gaussian.py')
mp.mp.dps=80

def main():
    source=json.loads((ROOT/'population/history_anatomy.json').read_text())
    pop=json.loads((ROOT/'population/population_constants.json').read_text())
    lookup={(r['plant'],r['p']):r for r in source};configs={r['name']:r for r in old.core.plants()}
    failures=[];errors={};rows=[];rng=np.random.default_rng(2026102841)
    def check(name,a,b,scale=1.,tol=1e-8):
        aa=np.asarray(a,dtype=float);bb=np.asarray(b,dtype=float);err=float(np.max(abs(aa-bb)))
        errors[name]=max(errors.get(name,0.),err)
        if err>tol*max(scale,float(np.max(abs(bb)))):failures.append(dict(kind=name,error=err))
    for name in ['coupled_a0.85_v1','coupled_a0.85_v10']:
        config=configs[name];A,B,C,W,V=map(old.mm,old.core.matrices(config));n=A.rows
        P,_=old.riccati(A,B,C.T*C,mp.eye(1));S=1+(B.T*P*B)[0];K=-(B.T*P*A)/S
        Pi,_=old.riccati(A.T,C.T,W,V);Sy=(C*Pi*C.T+V)[0];L=Pi*C.T/Sy;D=L*L.T*Sy
        prior=old.lyap(A,W+B*B.T)
        O=mp.matrix([[(C*A**(i+1))[j] for j in range(n)] for i in range(10)])
        T=mp.matrix([[(C*A**(i-j)*B)[0] if j<=i else 0 for j in range(10)] for i in range(10)])
        KH=(-(mp.eye(10)+T.T*T)**-1*T.T*O)[0:1,:]
        AH=A+B*KH;Sig=old.lyap(AH,D);Q0=AH*Sig*AH.T;dk=KH-K
        dref=S*(dk*Sig*dk.T)[0];B2=S*(K*D*K.T)[0]/2
        kap,_,_,_=old.extrema(AH,B,dk,True);E=prior.copy();F=None;terms=[]
        for p in range(1,9):
            rec=lookup[name,p];model=pop[f'{name}_p{p}']
            Li=E*C.T/(C*E*C.T+V)[0];J=mp.eye(n)-Li*C
            if p==1:F=J
            else:F=J*A*F;terms=[J*A*z for z in terms]
            terms.append(Li-L)
            ep=S*(KH*F*Q0*F.T*KH.T)[0]
            eg=S*sum((KH*z*z.T*KH.T)[0]*Sy for z in terms)
            eta,_,_,_=old.extrema(AH,B,KH*F,False)
            U=(mp.sqrt(dref)+kap*mp.sqrt(ep+eg)/(1-eta))**2 if eta<1 else None
            E=J*E*J.T+Li*V*Li.T;E=A*E*A.T+W
            for field,value in [('Dref',dref),('B2',B2),('forgotten_prior_energy',ep),('gain_mismatch_innovation_energy',eg),('memory_eta',eta),('memory_kappa',kap)]:
                check('high_precision_'+field,float(value),rec[field],tol=1e-10)
            if U is not None:
                check('high_precision_U',float(U),rec['U'],tol=1e-9)
                if rec['U']<float(U)-1e-13:failures.append(dict(kind='population_bound_deflation',plant=name,p=p))
            elif rec['U'] is not None:failures.append(dict(kind='population_gate',plant=name,p=p))
            batch=old.batch_estimator(config,p);population=old.core.population(config,p)
            check('batch_conditional_mean',batch,population['Lp'],tol=1e-10)
            ident=old.discrepancy_check(config,p,batch,np.array(F.tolist(),float),[np.array(z.tolist(),float) for z in terms],np.array(L.tolist(),float))
            check('window_error_identity',ident,0.,tol=1e-10)
            exact=old.old_ind.direct_penalty(*old.core.matrices(config),population['F'],p,1)
            check('independent_positive_cost',exact['D'],rec['D0'],tol=1e-9)
            ctx=pair.context(config,p,model);check('adjoint_gradient',ctx['gradient'],np.asarray(rec['action_gradient']).ravel(),tol=1e-9)
            fd=pair.gradient_check(ctx);check('gradient_finite_difference',fd['maximum_gradient_finite_difference_error'],0.,tol=2e-7)
            Gamma=np.asarray(model['Gamma']);ll=law.root(Gamma);wg=np.linalg.solve(ll,ctx['gradient'])
            check('normalized_gradient',wg,np.asarray(rec['weighted_action_gradient']).ravel(),tol=1e-9)
            normbound=2*model['kappa']*np.sqrt(rec['D0'])*model['nu']
            if np.linalg.norm(wg)>normbound+1e-9:failures.append(dict(kind='normalized_sensitivity_bound',plant=name,p=p))
            q=2*p-1;G=population['G'];res=np.asarray(rec['residual_covariance']);rh=law.root(res)
            Sigma_phi=np.zeros((q+10,q+10));Sigma_phi[:q,:q]=Gamma;Sigma_phi[q:,q:]=np.eye(10)
            shi=np.linalg.inv(law.root(Sigma_phi));jc=np.asarray(rec['scalar_predictor_cost_map']).ravel()
            directional_errors=[]
            for rep in range(8):
                direction=rng.normal(size=G.shape);direction/=np.linalg.norm(direction)
                delta=rh@direction@shi;eps=1e-5
                plus=pair.plan(G+eps*delta,q)[0];minus=pair.plan(G-eps*delta,q)[0]
                scalar=float(ctx['gradient']@((plus-minus)/(2*eps)))
                pred=float(jc@direction.ravel());directional_errors.append(abs(scalar-pred))
                check('full_predictor_scalar_derivative',scalar,pred,tol=2e-7)
            ev=np.linalg.eigvalsh(Gamma)
            check('covariance_condition',ev[-1]/ev[0],rec['history_covariance_condition'],tol=1e-10)
            check('feature_dimension',len(Gamma),2*p-1,tol=0)
            if bool(float(U)<float(B2))!=rec['population_certificate']:failures.append(dict(kind='certificate_boolean',plant=name,p=p))
            rows.append(dict(plant=name,p=p,U_80digit=mp.nstr(U,65),Dref_80digit=mp.nstr(dref,65),B2_80digit=mp.nstr(B2,65),
                independent_cost=exact,window_identity_error=ident,gradient_finite_difference=fd,
                normalized_gradient_norm=float(np.linalg.norm(wg)),normalized_gradient_upper=normbound,
                maximum_full_predictor_scalar_derivative_error=max(directional_errors),
                certification=rec['population_certificate']))
        print(name,'independent population history audit complete',flush=True)
    out=dict(histories_checked=len(rows),high_precision_digits=80,full_predictor_directional_checks=8*len(rows),
        maximum_absolute_differences=errors,rows=rows,failures=failures,
        scope='Numerical proof and algebra validation, not formal interval certification or a new training experiment.')
    (HERE/'population_checks.json').write_text(json.dumps(out,indent=2))
    print(json.dumps({k:v for k,v in out.items() if k!='rows'},indent=2))
    if failures:raise AssertionError(failures)

if __name__=='__main__':main()
