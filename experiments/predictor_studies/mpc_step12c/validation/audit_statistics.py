"""Independent new-score identities, direct variances, and final confidence checks."""
from pathlib import Path
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import importlib.util,json
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
def mod(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
new=mod('new_projected_statistics',ROOT/'statistics/projected_confidence.py')

def doubled_sums(K,n):
    """P=K^n,S0=sum K^j,S1=sum j K^j, computed by binary recursion."""
    I=np.eye(len(K));Z=np.zeros_like(K)
    if n==0:return I,Z,Z
    m=n//2;P,S0,S1=doubled_sums(K,m)
    P2=P@P;S02=S0+P@S0;S12=S1+P@(S1+m*S0)
    if n%2:return P2@K,S02+P2,S12+2*m*P2
    return P2,S02,S12

def independent_variance(model,B,N):
    # Compute each quadratic covariance directly; large geometric tails use
    # binary matrix sums rather than the production resolvent formula.
    val=N*np.trace(B@B);base=model['base']
    for k in range(1,min(N,base)):
        g=model['_audit_covs'][k]
        val+=2*(N-k)*np.trace(B@g@B@g.T)
    D=N-base
    if D>0:
        L,O=model['L'],model['O'];X=L.T@B@L;Y=O@B@O.T
        K=np.kron(model['A'].T,model['A'].T)
        if D not in model['_audit_sums']:model['_audit_sums'][D]=doubled_sums(K,D)
        _,s0,s1=model['_audit_sums'][D]
        val+=2*(X.reshape(-1,order='F')@(D*s0-s1)@Y.reshape(-1,order='F'))
    return float(2*val/N**2)

def direct_lag_variances(model,selectors,N):
    b=np.stack(selectors);s=N*np.einsum('aij,aji->a',b,b)
    for k in range(1,N):
        g=model['transform']@new.st.raw_cov(model['config'],model['items'],k)@model['transform'].T
        s+=2*(N-k)*np.einsum('aij,aji->a',b@g,b@g.T)
    return 2*s/N**2

def independent_confidence(model,N,delta):
    d,m=model['d'],model['m'];groups=model['groups']
    count=d*(d+1)//2+d*m+sum(len(x['selectors']) for x in groups.values())
    t=np.log(2*count/delta); gram=np.zeros((d,d));score=np.zeros((m,d))
    def radius(B):
        vv=independent_variance(model,B,N)
        if vv < -1e-12:raise ValueError('Negative quadratic variance')
        return np.sqrt(2*max(0.,vv)*t)+2*model['K']*np.linalg.norm(B,2)*t/N
    for i in range(d):
        for j in range(i,d):
            B=np.zeros((d+m,d+m));B[i,j]+=.5;B[j,i]+=.5
            gram[i,j]=gram[j,i]=radius(B)
    for i in range(m):
        for j in range(d):
            B=np.zeros((d+m,d+m));B[d+i,j]=B[j,d+i]=.5
            score[i,j]=radius(B)
    rho=np.linalg.norm(gram,2);beta=np.linalg.norm(score,'fro')
    norms={};details={}
    for name,g in groups.items():
        a=np.linalg.norm([radius(B) for B in g['selectors']])
        corr=np.linalg.norm(g['J'],2)*beta*rho/(1-rho) if rho<1 else None
        details[name]=dict(score_radius=float(a),gram_correction=float(corr) if corr is not None else None)
        if corr is not None:norms[name]=a+corr
    bound=None;remainder=None
    if rho<1:
        b,q,x,s,l,a,lin=(norms[k] for k in ['b','q','x','s','l','a','linear'])
        candidates=[model['geometry']['A_norm']]
        if s<1:candidates.append(1/(1-s))
        if b<1:candidates.append(1/(1-b)**2)
        remainder=a*q+(l+b*a)*min(candidates)*(x+b*q)
        bound=lin+remainder
    return dict(N=N,count=count,gram_radius=float(rho),score_radius=float(beta),groups=details,
                first_action_gain_radius=float(bound) if bound is not None else None,
                remainder=float(remainder) if remainder is not None else None)

def main():
    rng=np.random.default_rng(2026102813)
    results=json.loads((ROOT/'statistics/projected_confidence_results.json').read_text())
    configs={x['name']:x for x in new.st.core.plants()}
    out=[];fails=[];total=0;max_point=max_rotate=maxvar=maxdense=maxbinary=maxconf=0.;dense_checks=0
    for result in results:
        model=new.build(configs[result['plant']],result['p']);d,m=model['d'],model['m'];dim=d+m
        model['_audit_covs']=[model['transform']@new.st.raw_cov(model['config'],model['items'],k)@model['transform'].T for k in range(model['base'])]
        model['_audit_sums']={}
        selectors=[];parts=[];indexes=[]
        for name,g in model['groups'].items():
            O=g['rotation'];J=g['J']
            max_rotate=max(max_rotate,float(np.max(abs(O.T@O-np.eye(len(O))))))
            # Arbitrary Gaussian vectors test the quadratic selector identity
            # without relying on a simulated training data distribution.
            W=rng.normal(size=(23,dim));CN=W[:,d:].T@W[:,:d]/len(W)
            exact=g['rotated_map']@CN.ravel()
            for j,B in enumerate(g['selectors']):
                point=np.einsum('ni,ij,nj->',W,B,W)/len(W)
                max_point=max(max_point,abs(point-exact[j]));selectors.append(B);parts.append(g['parts'][j]);indexes.append((name,j))
        for N in [5,17,64]:
            direct=direct_lag_variances(model,selectors,N)
            cached=np.array([new.st.variance_from_parts(model,s,N) for s in parts])
            maxvar=max(maxvar,float(np.max(abs(direct-cached))));total+=len(selectors)
        for N in [5,17]:
            stack=np.block([[model['transform']@new.st.raw_cov(model['config'],model['items'],j-i)@model['transform'].T for j in range(N)] for i in range(N)])
            for k in [0,len(selectors)//2,len(selectors)-1]:
                D=np.kron(np.eye(N),selectors[k])/N
                direct=2*np.trace(D@stack@D@stack)
                calc=new.st.variance_from_parts(model,parts[k],N)
                maxdense=max(maxdense,float(abs(direct-calc)));dense_checks+=1
        checks=[]
        for N in [8192 if result['p']==4 else 8191,result['checked_sufficient_window_count']]:
            reference=new.confidence(model,N,result['delta'])
            audited=independent_confidence(model,N,result['delta'])
            diffs=[abs(reference['gram_radius']-audited['gram_radius']),abs(reference['score_radius']-audited['score_radius'])]
            if audited['first_action_gain_radius'] is not None:
                diffs.append(abs(reference['first_action_gain_radius']-audited['first_action_gain_radius']))
            for name,g in audited['groups'].items():
                diffs.append(abs(g['score_radius']-reference['projection_bounds'][name]['score_radius']))
                if g['gram_correction'] is not None:diffs.append(abs(g['gram_correction']-reference['projection_bounds'][name]['gram_correction']))
            maxconf=max(maxconf,max(diffs));audited['target_gain_radius']=result['target_gain_radius']
            audited['satisfies_radius']=audited['first_action_gain_radius'] is not None and audited['first_action_gain_radius']<result['target_gain_radius']
            checks.append(audited)
        if not checks[-1]['satisfies_radius']:fails.append({'plant':result['plant'],'kind':'final_count_not_sufficient'})
        # Independent binary sums checked against a direct finite sum.
        K=np.kron(model['A'].T,model['A'].T)
        for n in [1,2,3,16,37,128]:
            _,s0,s1=doubled_sums(K,n);direct0=np.zeros_like(K);direct1=np.zeros_like(K);P=np.eye(len(K))
            for j in range(n):direct0+=P;direct1+=j*P;P=P@K
            maxbinary=max(maxbinary,float(np.max(abs(s0-direct0))),float(np.max(abs(s1-direct1))))
        out.append(dict(plant=result['plant'],p=result['p'],selectors=len(selectors),confidence_checks=checks))
        print(result['plant'],'audited',flush=True)
    if max(max_point,max_rotate,maxvar,maxdense,maxconf)>1e-9:fails.append({'kind':'implementation_discrepancy_above_tolerance'})
    summary=dict(records=out,failures=fails,total_pointwise_selectors=sum(x['selectors'] for x in out),direct_lag_variance_checks=total,dense_stack_checks=dense_checks,
       max_pointwise_score_identity_error=max_point,max_rotation_orthogonality_error=max_rotate,max_direct_lag_variance_error=maxvar,max_dense_stack_variance_error=maxdense,
       max_binary_sum_error=maxbinary,max_final_confidence_discrepancy=maxconf)
    (HERE/'statistics_checks.json').write_text(json.dumps(summary,indent=2));print(json.dumps({k:v for k,v in summary.items() if k!='records'},indent=2))
if __name__=='__main__':main()
