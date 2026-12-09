"""Independent physical timing / high precision audit of the fixed replay.

This script is an auditor, never a selector. No true plant quantities enter
the replay or witness search. Witness costs are rebuilt in physical
coordinates, with separate process and measurement noises, at 80 digits.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import mpmath as mp

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'mpc_step10a'
if not BASE.is_dir():
    BASE = HERE.parent / 'baseline' / 'mpc_step10a'
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE.parent / 'mpc_step9b'))
from step9b_directional import plants


def physical_cost(theta, F, h):
    """Physical augmented state (x1,x2,y), post observation, fixed chunk.

    x1+=c*x2+w1; x2+=a*x2+u+w2; y+=x1++v.
    Var(w1)=Var(v)=r/2, Var(w2)=sigma/c^2. Costs use y_t,u_t.
    """
    a, c, g0, g1 = [mp.mpf(float(x)) for x in theta]
    sigma = g1*(1/a-a)-c*c
    r = g0-g1/a
    assert sigma > 0 and r > 0
    A = mp.matrix([[0,c,0],[0,a,0],[0,c,0]])
    B = mp.matrix([0,1,0])
    W = mp.matrix([[r/2,0,r/2],[0,sigma/(c*c),0],[r/2,0,r]])
    O = mp.matrix([[0,0,1]])
    M, N, Q = mp.eye(3), mp.zeros(3), mp.zeros(3)
    stage_noise = mp.mpf('0')
    for j in range(h):
        K = mp.matrix([[0,0,mp.mpf(float(F[j,0]))]])
        Q += M.T*O.T*O*M + K.T*K
        stage_noise += (O*N*O.T)[0]
        M, N = A*M+B*K, A*N*A.T+W
    # Row-major direct Lyapunov solve, independently assembled.
    L, b = mp.eye(9), mp.zeros(9,1)
    for i in range(3):
        for j in range(3):
            row = 3*i+j
            b[row] = N[i,j]
            for k in range(3):
                for ell in range(3):
                    L[row,3*k+ell] -= M[i,k]*M[j,ell]
    s = mp.lu_solve(L,b)
    X = mp.matrix([[s[3*i+j] for j in range(3)] for i in range(3)])
    return (sum(Q[i,j]*X[j,i] for i in range(3) for j in range(3))+stage_noise)/h


def main():
    mp.mp.dps=80
    raw=json.loads((BASE/'step10a_raw.json').read_text())
    z=np.load(BASE/'step10a_sufficient_statistics.npz')
    if '--witnesses' in sys.argv:
        witness_rows=[json.loads(line) for line in (HERE/'witness_results.jsonl').read_text().splitlines()]
        assert len(witness_rows)==300
        original_records={r['fit_index']:r for r in raw['records'] if r['N_id']==131072}
        count=0;max_error=0.;minimum_margin=mp.inf
        for row in witness_rows:
            i=row['fit_index'];F=z['F'][i,:,:1]
            assert hashlib.sha256(F.tobytes()).hexdigest()==row['F_sha256']
            piv=row['pivots'];box=piv['confidence']['box'];base=piv['confidence']['base']
            old=original_records[i]
            S=z['identification_scatter'][old['identification_scatter_index']]
            assert hashlib.sha256(S.tobytes()).hexdigest()==row['S_sha256']
            assert piv['confidence']==old['selector']['confidence']
            for region in ('C','B'):
                for sign in ('negative','positive'):
                    w=row.get(region,{}).get(sign)
                    if w is None:continue
                    assert w['verified']
                    theta=w['theta'];a,c,g0,g1=map(lambda x:mp.mpf(float(x)),theta)
                    for x,bounds in zip((a,c,g0,g1),box):
                        assert mp.mpf(bounds[0])<x<mp.mpf(bounds[1])
                    assert 0<a<1 and c>0 and g1*(1/a-a)-c*c>0 and g0-g1/a>0
                    if region=='C':
                        values=(c,a*c,g0,2*(g0+g1),2*(g0-g1))
                        intervals=(base[0],base[1],base[2],piv['plus'],piv['minus'])
                        for x,bounds in zip(values,intervals):
                            sl=min(x-mp.mpf(bounds[0]),mp.mpf(bounds[1])-x)
                            assert sl>0
                            minimum_margin=min(minimum_margin,sl)
                    J=[physical_cost(theta,F,h) for h in (1,2)]
                    gap=J[1]-J[0];lo,hi=map(mp.mpf,w['gap_interval'])
                    assert lo<=gap<=hi,(i,region,sign,str(gap),w['gap_interval'])
                    assert (gap<0) if sign=='negative' else (gap>0)
                    for k,j in enumerate(J):
                        bounds=w['enclosure']['costs'][k]
                        assert mp.mpf(bounds[0])<=j<=mp.mpf(bounds[1])
                    count+=1
                    max_error=max(max_error,float(abs(gap-(lo+hi)/2)))
        report=dict(saved_cases=300,verified_witness_occurrences=count,mpmath_digits=80,
                    physical_costs_checked=2*count,maximum_gap_to_interval_midpoint=max_error,
                    smallest_original_pivot_membership_margin=float(minimum_margin),
                    all_membership_and_gap_checks_passed=True,
                    note='Some witnesses recur in both nested regions. This is deterministic verification, not new experimental replications. Frozen numerical quantile endpoints are checked; no special-function formal verification is claimed.')
        (HERE/'independent_witness_validation.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report,indent=2));return
    cohort=[i for i,f in enumerate(raw['fits']) if f['N_fit']==8192 and f['history']==1]
    truth={}
    for name,A,B,W,V in plants()[:3]:
        a,c=float(A[1,1]),float(A[0,1])
        r=float(W[0,0]+V)
        g0=c*c*(float(W[1,1])+1)/(1-a*a)+r
        truth[name]=[a,c,g0,a*(g0-r)]
    fit_errors=[];cost_errors=[];gap_errors=[]
    for i in cohort:
        f=raw['fits'][i];S=z['fit_scatter'][f['fit_scatter_index']]
        ix=[0]+list(range(2,12))
        G=np.linalg.solve(S[np.ix_(ix,ix)],S[12:,ix].T).T
        Gu=G[:,1:];F=-np.linalg.solve(np.eye(10)+Gu.T@Gu,Gu.T@G[:,:1])
        fit_errors.append(float(np.max(abs(F-z['F'][i,:,:1]))))
        assert np.max(abs(G-z['G'][i,:,:11]))<1e-12
        J=[physical_cost(truth[f['case']],z['F'][i,:,:1],h) for h in [1,2]]
        for k in range(2):
            cost_errors.append(float(abs(J[k]-f['costs'][k]['J'])/max(1,abs(J[k]))))
        gap_errors.append(float(abs((J[1]-J[0])-f['gap'])))
    assert max(fit_errors)<1e-12 and max(cost_errors)<1e-10
    report={'mpmath_digits':80,'fixed_saved_fits':len(cohort),'fit_reconstruction_max_abs_error':max(fit_errors),
            'physical_cost_checks':2*len(cohort),'physical_cost_max_relative_error':max(cost_errors),
            'physical_gap_max_abs_error':max(gap_errors),
            'note':'Independent physical coordinates, output timing, and high precision direct Lyapunov solve. Evaluation audit only.'}
    (HERE/'independent_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
