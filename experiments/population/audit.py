"""Independent audit of frozen Step17B.1 population experiment.

Uses dense joint Gaussian regression from independent primitive noises and
an augmented periodic state carrying the observed plan input. It does not
import population_study.py or its evaluators.
"""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parent

def covsolve(M, Q):
    n = len(M)
    S = np.linalg.solve(np.eye(n*n)-np.kron(M,M), Q.reshape(-1)).reshape(n,n)
    return (S+S.T)/2

def relative(x,y):
    return float(np.max(np.abs(np.asarray(x)-np.asarray(y)))/max(1.,np.max(np.abs(y))))

def regression(A,B,C,H):
    """Build all observations from t=-1,...,H on common primitive noise."""
    S = covsolve(A, np.eye(2)+B@B.T)
    input_start=2
    w_start=input_start+H+1
    v_start=w_start+2*(H+1)
    n=v_start+H+2
    Q=np.eye(n); Q[:2,:2]=S
    I=np.eye(n)
    x={-1:I[:2]}
    u={t:I[input_start+t+1:input_start+t+2] for t in range(-1,H)}
    for t in range(-1,H):
        x[t+1]=A@x[t]+B@u[t]+I[w_start+2*(t+1):w_start+2*(t+1)+2]
    y={t:C@x[t]+I[v_start+t+1:v_start+t+2] for t in range(-1,H+1)}
    Y=np.vstack([y[t] for t in range(1,H+1)])
    U=np.vstack([u[t] for t in range(H)])
    ret=[]
    for Z in [y[0], np.vstack([y[0],y[-1],u[-1]])]:
        X=np.vstack([Z,U]); Gram=X@Q@X.T; cross=Y@Q@X.T
        G=np.linalg.solve(Gram, cross.T).T
        Gz=G[:,:len(Z)]; Gu=G[:,len(Z):]
        F=-np.linalg.solve(np.eye(H)+Gu.T@Gu,Gu.T@Gz)
        ret.append((Gz,Gu,F))
    return ret

def ordinary_cost(A,B,C,k):
    M=A+B@C*k
    Q=np.eye(2)+(B*k)@(B*k).T
    rho=max(abs(np.linalg.eigvals(M)))
    if rho>=1: return float('inf'),float(rho),None,0.
    S=covsolve(M,Q)
    J=float((1+k*k)*(C@S@C.T+1).item())
    residual=relative(S,M@S@M.T+Q)
    return J,float(rho),S,residual

def chunk_cost(A,B,C,f0,f1):
    # s=(x_t, stored observation). Phase0 overwrites stored observation.
    M0=np.zeros((3,3)); M0[:2,:2]=A+B@C*f0; M0[2,:2]=C.ravel()
    M1=np.eye(3); M1[:2,:2]=A; M1[:2,2]=B.ravel()*f1
    N0=np.zeros((3,3)); N0[:2,:2]=np.eye(2); N0[:2,2]=B.ravel()*f0; N0[2,2]=1
    N1=np.zeros((3,3)); N1[:2,:2]=np.eye(2)
    Q0=N0@N0.T; Q1=N1@N1.T
    M=M1@M0; Q=M1@Q0@M1.T+Q1
    rho=max(abs(np.linalg.eigvals(M)))
    if rho>=1: return float('inf'),float(rho),0.
    S0=covsolve(M,Q); S1=M0@S0@M0.T+Q0
    g0=np.r_[f0*C.ravel(),0.]; g1=np.array([0.,0.,f1]); cy=np.r_[C.ravel(),0.]
    J0=cy@S0@cy+1+g0@S0@g0+f0*f0
    J1=cy@S1@cy+1+g1@S1@g1
    residual=relative(S0,M1@S1@M1.T+Q1)
    return float((J0+J1)/2),float(rho),residual

def memory_cost(A,B,C,f):
    # s=(x_t,y_(t-1),u_(t-1)); current measurement noise shared in u and shift.
    f=np.asarray(f).ravel(); g=np.r_[f[0]*C.ravel(), f[1:]]
    M=np.zeros((4,4)); M[:2,:2]=A; M[:2,:]+=B@g[None,:]
    M[2,:2]=C.ravel(); M[3,:]=g
    N=np.zeros((4,3)); N[:2,:2]=np.eye(2); N[:2,2]=B.ravel()*f[0]; N[2,2]=1; N[3,2]=f[0]
    Q=N@N.T; rho=max(abs(np.linalg.eigvals(M)))
    if rho>=1: return float('inf'),float(rho),0.
    S=covsolve(M,Q); cy=np.r_[C.ravel(),0.,0.]
    J=cy@S@cy+1+g@S@g+f[0]*f[0]
    return float(J),float(rho),relative(S,M@S@M.T+Q)

def run():
    rows=json.loads((ROOT/'population_results.json').read_text())
    matrices=json.loads((ROOT/'controller_matrices.json').read_text())
    assert len(rows)==len(matrices)==184
    max_cost=max_reg=max_gain=max_rho=max_res=max_floor_formula=max_floor_root=0.
    min_witness_floor_slack=float('inf'); min_witness_stability=float('inf')
    failures=[]; comparisons=[]
    for i,(r,m) in enumerate(zip(rows,matrices)):
        A=np.array([[r['e'],r['c']],[0.,r['a']]])
        B=np.array([[0.],[1.]]); C=np.array([[1.,0.]])
        got=regression(A,B,C,r['H'])
        for idx,label in enumerate(['current','memory']):
            Gz,Gu,F=got[idx]
            max_reg=max(max_reg,relative(Gz,m['regression']['Gz_'+label]),relative(Gu,m['regression']['Gu']))
            max_gain=max(max_gain,relative(F,m['regression']['F_'+label]))
        f=got[0][2][:,0]; fm=got[1][2][0]
        values={
            'original':ordinary_cost(A,B,C,f[0]),
            'half':ordinary_cost(A,B,C,f[0]/2),
            'chunk':chunk_cost(A,B,C,f[0],f[1]),
            'memory':memory_cost(A,B,C,fm),
            'static_witness':ordinary_cost(A,B,C,r['static_witness_gain'])
        }
        for name,v in values.items():
            cost,rho=v[:2]; residual=v[-1]
            max_res=max(max_res,residual)
            reference=r['J_'+name]
            key='rho_chunk_block' if name=='chunk' else 'rho_'+name
            max_cost=max(max_cost,relative(cost,reference)); max_rho=max(max_rho,relative(rho,r[key]))
            if not np.isfinite(cost) or relative(cost,reference)>1e-9:
                failures.append({'index':i,'controller':name,'audit_cost':cost,'source_cost':reference})
        # Verify the hidden-noise floor formula for seven stable D values,
        # not by reusing its closed-form covariance derivation.
        T=r['a']+r['e']; P=r['a']*r['e']; c=r['c']
        roots=np.roots([1.,2.,1.,-T*T]); ds=[z.real for z in roots if abs(z.imag)<1e-10 and T-1<z.real<1]
        assert len(ds)==1
        dstar=ds[0]; bound=c*c/((1-dstar)**2*(1+dstar))
        max_floor_root=max(max_floor_root,relative(bound,r['static_lower_bound']))
        for D in np.linspace(T-1+0.02*(2-T),1-0.02*(2-T),7):
            k=(P-D)/c; M=A+B@C*k
            S=covsolve(M,np.diag([0.,1.]))
            yvar=float((C@S@C.T).item())
            formula=c*c*(1+D)/((1-D)*((1+D)**2-T*T))
            max_floor_formula=max(max_floor_formula,relative(yvar,formula))
        min_witness_floor_slack=min(min_witness_floor_slack,r['J_static_witness']-bound)
        min_witness_stability=min(min_witness_stability,1-values['static_witness'][1])
        comparisons.append({'index':i,'case':r['case'],'a':r['a'],'e':r['e'],'c':c,
            'costs':{key:v[0] for key,v in values.items()},'floor':bound})
    max_all=max(max_cost,max_reg,max_gain,max_rho,max_res,max_floor_formula,max_floor_root)
    result={
        'status':'PASS' if not failures and max_all<1e-9 and min_witness_floor_slack>0 and min_witness_stability>0 else 'FAIL',
        'cases':len(rows),'controller_and_static_witness_comparisons':len(rows)*5,
        'independent_joint_regressions':len(rows)*2,'hidden_noise_floor_identity_checks':len(rows)*7,
        'max_relative_cost_error':max_cost,'max_relative_regression_error':max_reg,
        'max_relative_gain_error':max_gain,'max_absolute_rho_error':max_rho,
        'max_relative_lyapunov_residual':max_res,'max_relative_floor_identity_error':max_floor_formula,
        'max_relative_floor_root_error':max_floor_root,
        'min_static_witness_minus_floor':min_witness_floor_slack,
        'min_static_witness_stability_margin':min_witness_stability,
        'failures':failures,
        'interpretation':'Floating-point independent audit, not interval certification. Static witness cost is only an upper bound on the infimum. Analytic floor supports the lower bound for all stable constant linear gains. No finite-data or robustness claim.',
        'anchor':comparisons[-1]
    }
    (ROOT/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    (ROOT/'audit_costs.json').write_text(json.dumps(comparisons,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    assert result['status']=='PASS'

if __name__=='__main__': run()
