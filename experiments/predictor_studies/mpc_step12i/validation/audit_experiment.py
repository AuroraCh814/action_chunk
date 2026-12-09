"""Independent Step 12I audit of recorded fits, physical costs and raw training.

The saved sufficient statistics are independently solved using Cholesky. A
second realization/adjoint Lyapunov calculation evaluates every saved control
law. Four fixed seed cases are regenerated with a scalar order-two recursion,
which does not use the production eigencoordinate state generator.
"""
from pathlib import Path
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import json,hashlib,argparse,time
import numpy as np
from scipy.linalg import solve_discrete_lyapunov,cho_factor,cho_solve
from scipy.signal import lfilter
from independent_physical import cost

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
EXP=ROOT/'experiment'
BUDGETS=(4096,16384,32768,65536,131072)
MASTER=20261029012
CONFIGS=[dict(name='coupled_a0.85_v1',A=[[.45,.6],[.05,.85]],B=[[.25],[1.]],C=[[1.,0.]],W=[[.5,0.],[0.,1.]],V=[[1.]]),
         dict(name='coupled_a0.85_v10',A=[[.45,.6],[.05,.85]],B=[[.25],[1.]],C=[[1.,0.]],W=[[.5,0.],[0.,1.]],V=[[10.]])]

def scalar_generation(ci,rep):
    cfg=CONFIGS[ci]
    A,B,W,V=(np.asarray(cfg[k]) for k in ('A','B','W','V'))
    n=131085
    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([MASTER,ci,rep])))
    P=solve_discrete_lyapunov(A,W+B@B.T)
    x0=np.linalg.cholesky(P)@rng.standard_normal(2)
    u=rng.standard_normal(n)
    w=rng.standard_normal((n,2))@np.linalg.cholesky(W).T
    v=np.sqrt(V.item())*rng.standard_normal(n)
    d=w+u[:,None]*B[:,0]
    den=[1.,-np.trace(A),np.linalg.det(A)]
    xfirst=lfilter([0.,1.,-A[1,1]],den,d[:,0],zi=[x0[0],A[0,1]*x0[1]-A[1,1]*x0[0]])[0]
    xfirst+=lfilter([0.,0.,A[0,1]],den,d[:,1])
    return xfirst+v,u,x0,w,v

def literal_scatter(y,u,p,B,chunk=65536):
    d=2*p-1+20;S=np.zeros((d,d))
    for begin in range(p-1,B+3,chunk):
        t=np.arange(begin,min(B+3,begin+chunk))
        X=np.column_stack([y[t+j] for j in range(-p+1,1)]+[u[t+j] for j in range(-p+1,0)]+[u[t+j] for j in range(10)]+[y[t+j] for j in range(1,11)])
        S+=X.T@X
    return S

def audit_one(path):
    obj=json.loads(path.read_text());ci=obj['case_index'];rep=obj['rep'];cfg=CONFIGS[ci]
    z=np.load(path.with_suffix('.npz'))
    fails=[];out=dict(case_index=ci,rep=rep,controllers=0,fits=0,max_cost_error=0.,max_relative_cost_error=0.,max_radius_error=0.,max_fit_error=0.,max_planner_error=0.,max_adjoint_residual=0.)
    if obj['plant']!=cfg['name'] or obj['metadata']['seed_entropy']!=[MASTER,ci,rep]: fails.append('seed_or_plant')
    if list(z['budgets'])!=list(BUDGETS): fails.append('budget_axis')
    A,B,C=(np.asarray(cfg[k]) for k in ('A','B','C'))
    x=z['initial_state'].copy();err=0.
    for t in range(256):
        err=max(err,abs(float(C@x)+z['first_measurement'][t]-z['prefix_outputs'][t]))
        x=A@x+B[:,0]*z['prefix_inputs'][t]+z['first_process'][t]
    out['prefix_recursion_error']=err
    if err>1e-10: fails.append('prefix_recursion')
    for bi,Bbudget in enumerate(BUDGETS):
        row=obj['rows'][bi]
        if row['B']!=Bbudget or row['raw_prefix_length']!=Bbudget+13: fails.append('budget_index')
        for p in (1,6,8):
            ctrl=row['controllers'][f'p{p}']
            if ctrl['status'] != 'ok':
                fails.append(dict(p=p,B=Bbudget,kind='recorded_fit_failure',details=ctrl));continue
            S=z[f'scatter_p{p}'][bi];d=2*p-1+10;G=z[f'G_p{p}'][bi];F=z[f'F_p{p}'][bi]
            Gcheck=cho_solve(cho_factor(S[:d,:d],lower=True),S[:d,d:]).T
            U=Gcheck[:,2*p-1:];Z=Gcheck[:,:2*p-1]
            Fcheck=-cho_solve(cho_factor(np.eye(10)+U.T@U,lower=True),U.T@Z)
            gd=float(np.max(abs(G-Gcheck)));fd=float(np.max(abs(F-Fcheck)))
            out['max_fit_error']=max(out['max_fit_error'],gd);out['max_planner_error']=max(out['max_planner_error'],fd);out['fits']+=1
            if gd>1e-9 or fd>1e-9: fails.append(dict(p=p,B=Bbudget,kind='fit',G=gd,F=fd))
            ctrl=row['controllers'][f'p{p}']
            if ctrl['n_windows']!=Bbudget+4-p: fails.append('usable_windows')
            for h in (range(1,11) if p==1 else [1]):
                original=ctrl[f'h{h}'];check=cost(cfg,F,p,h);out['controllers']+=1
                rd=abs(original['rho']-check['rho']);out['max_radius_error']=max(out['max_radius_error'],rd)
                if original['stable']!=check['stable']: fails.append(dict(p=p,h=h,B=Bbudget,kind='stability'))
                if check['stable'] and original['stable']:
                    diff=abs(original['J']-check['J']);relative=diff/max(1.,abs(check['J']))
                    out['max_cost_error']=max(out['max_cost_error'],diff);out['max_relative_cost_error']=max(out['max_relative_cost_error'],relative)
                    out['max_adjoint_residual']=max(out['max_adjoint_residual'],check['adjoint_residual'])
                    if relative>1e-9: fails.append(dict(p=p,h=h,B=Bbudget,kind='cost',relative=relative))
                if rd>1e-9: fails.append(dict(p=p,h=h,B=Bbudget,kind='radius',difference=rd))
    out['failures']=fails
    out['input_npz_sha256']=hashlib.sha256(path.with_suffix('.npz').read_bytes()).hexdigest()
    return out

def raw_audit(ci,rep):
    path=EXP/'replicates'/f'c{ci}_r{rep:03d}.json';obj=json.loads(path.read_text());z=np.load(path.with_suffix('.npz'))
    y,u,x0,w,v=scalar_generation(ci,rep)
    checks=dict(case_index=ci,rep=rep,initial_error=float(np.max(abs(z['initial_state']-x0))),
        process_error=float(np.max(abs(z['first_process']-w[:256]))),measurement_error=float(np.max(abs(z['first_measurement']-v[:256]))),
        input_prefix_error=float(np.max(abs(z['prefix_inputs']-u[:256]))),output_prefix_error=float(np.max(abs(z['prefix_outputs']-y[:256]))),
        input_full_hash_matches=hashlib.sha256(u.tobytes()).hexdigest()==obj['metadata']['input_sha256'],scatter_checks=[],failures=[])
    choices={B:[1,6,8] for B in BUDGETS}
    for bi,B in enumerate(BUDGETS):
        for p in choices[B]:
            S=literal_scatter(y,u,p,B);saved=z[f'scatter_p{p}'][bi]
            err=float(np.max(abs(saved-S))/max(1.,np.max(abs(S))))
            checks['scatter_checks'].append(dict(B=B,p=p,relative_error=err))
            if err>1e-10:checks['failures'].append(dict(kind='scatter',B=B,p=p,error=err))
    for k in ['initial_error','process_error','measurement_error','input_prefix_error','output_prefix_error']:
        if checks[k]>1e-10:checks['failures'].append(k)
    if not checks['input_full_hash_matches']:checks['failures'].append('input_hash')
    return checks

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--raw',action='store_true');ap.add_argument('--expect-complete',action='store_true');args=ap.parse_args()
    dest=HERE/'replicate_audits';dest.mkdir(exist_ok=True)
    paths=sorted((EXP/'replicates').glob('*.json'))
    for i,path in enumerate(paths):
        outpath=dest/path.name
        if not outpath.exists():
            result=audit_one(path);outpath.write_text(json.dumps(result,indent=2)+'\n')
            if result['failures']:raise AssertionError(result)
        if (i+1)%50==0:print('AUDITED',i+1,flush=True)
    results=[json.loads(p.read_text()) for p in sorted(dest.glob('*.json'))]
    summary=dict(trajectories=len(results),fits=sum(r['fits'] for r in results),controllers=sum(r['controllers'] for r in results),failures=[r for r in results if r['failures']])
    for k in ['max_cost_error','max_relative_cost_error','max_radius_error','max_fit_error','max_planner_error','max_adjoint_residual','prefix_recursion_error']:
        summary[k]=max([r[k] for r in results],default=0.)
    if args.expect_complete and len(results)!=400:summary['failures'].append('incomplete')
    (HERE/'experiment_checks.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)
    if args.raw:
        raw=[]
        for ci,rep in [(0,0),(0,199),(1,0),(1,199)]:
            item=raw_audit(ci,rep);raw.append(item);print('RAW',ci,rep,max(x['relative_error'] for x in item['scatter_checks']),flush=True)
        (HERE/'raw_training_checks.json').write_text(json.dumps(raw,indent=2)+'\n')
        if any(r['failures'] for r in raw):raise AssertionError(raw)
    if summary['failures']:raise AssertionError(summary)

if __name__=='__main__':main()
