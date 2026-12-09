"""Exact rational certificates for Step 4B's history reversal.

Floating-point Lyapunov solutions propose rational certificate matrices.
Every stability test and cost enclosure is then checked with Fraction
arithmetic. No eigenvalue rounding or floating-point sign establishes a claim.
Run python certify_step4b.py > step4b_certificates.json.
"""
import json
import sys
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from scipy.linalg import solve_discrete_lyapunov
here=Path(__file__).resolve().parent
for folder in ['mpc_step4a','mpc_step3','mpc_step2']:
    if (here.parent/folder).exists(): sys.path.insert(0,str(here.parent/folder))
from history_cost import augment
from validate_step2 import exact_solve,exact_lyap,rational_matrix


def eye(n): return rational_matrix(np.eye(n,dtype=int).tolist())
def zeros(n,m): return rational_matrix([[0]*m for _ in range(n)])


def positive_definite(A):
    """Exact LDL decomposition, without square roots."""
    assert np.array_equal(A,A.T)
    B=A.copy()
    for k in range(len(A)):
        if B[k,k]<=0: return False
        for i in range(k+1,len(A)):
            for j in range(i,len(A)):
                B[i,j]-=B[i,k]*B[j,k]/B[k,k]; B[j,i]=B[i,j]
    return True


def proposed_rational(A):
    A=(A+A.T)/2
    return np.array([[F(format(x,'.14e')) for x in row] for row in A],dtype=object)


def enclose(lo,hi,digits=8):
    """Outward decimal endpoints, stored as exact rational strings."""
    scale=10**digits
    low=(lo*scale).numerator//(lo*scale).denominator
    up=-((-hi*scale).numerator//(-hi*scale).denominator)
    if F(low,scale)==lo: low-=1
    if F(up,scale)==hi: up+=1
    return dict(lower=str(F(low,scale)),upper=str(F(up,scale)),
                display_lower=low/scale,display_upper=up/scale)


def predictor(p,H=10):
    A=rational_matrix([['1/2',1],[0,'3/4']]); B=rational_matrix([['1/4'],[1]])
    C=rational_matrix([[1,0]]); W=eye(2); V=eye(1)
    Ptr=exact_lyap(A,B@B.T+W); E=Ptr.copy(); L=zeros(2,2*p-1)
    for i in range(p):
        Ki=exact_solve(C@E@C.T+V,C@E).T
        L=(eye(2)-Ki@C)@L; L[:,i:i+1]+=Ki
        E=E-Ki@C@E
        if i<p-1:
            L=A@L; L[:,p+i:p+i+1]+=B; E=A@E@A.T+W
    O=np.vstack([C@np.linalg.matrix_power(A,j+1) for j in range(H)])
    T=zeros(H,H)
    for j in range(H):
        for k in range(j+1): T[j,k]=(C@np.linalg.matrix_power(A,j-k)@B)[0,0]
    K=-exact_solve(eye(H)+T.T@T,T.T@O)
    return dict(A=A,B=B,C=C,E=E,L=L,F=K@L,K=K,T=T,Ptr=Ptr)


def setup(p,g):
    mod=augment(*[np.asarray(g[k],dtype=float) for k in ['A','B','C']],p)
    # Every entry here is a dyadic rational from the stated exact plant.
    return {key:np.array([[F(float(v)) for v in row] for row in mod[key]],dtype=object)
            for key in ['A','B','Gw','Gv','O','Z']}


def certificate(mod,g,h):
    A,B,O,Z=[mod[k] for k in ['A','B','O','Z']]; n=len(A)
    M=eye(n); Q=zeros(n,n)
    for j in range(h):
        Kj=g['F'][j:j+1]@Z
        Q+=M.T@O.T@O@M+Kj.T@Kj
        M=A@M+B@Kj
    Mf,Qf=np.asarray(M,dtype=float),np.asarray(Q,dtype=float)
    P=proposed_rational(solve_discrete_lyapunov(Mf.T,np.eye(n)))
    L=P-M.T@P@M
    assert positive_definite(P) and positive_definite(L)
    S=proposed_rational(solve_discrete_lyapunov(Mf.T,Qf))
    residual=S-M.T@S@M-Q
    eps=F(1,10**9)
    assert positive_definite(eps*L-residual) and positive_definite(eps*L+residual)
    bounds={}
    for name,ws,vs in [('process',1,0),('measurement',0,1),('total',1,1)]:
        Xi=ws*(mod['Gw']@mod['Gw'].T)+vs*(mod['Gv']@mod['Gv'].T)
        Om=zeros(n,n); const=F(0)
        for j in range(h):
            const+=np.trace(O@Om@O.T)
            Om=A@Om@A.T+Xi
        center=(np.trace(S@Om)+const)/h
        radius=eps*np.trace(P@Om)/h
        assert radius>=0
        bounds[name]=(center-radius,center+radius)
    return bounds,dict(h=h,Schur_certified=True,cost_residual_certified=True,
        epsilon=str(eps),rho_display=float(max(abs(np.linalg.eigvals(Mf)))),
        rational_witness_P=[[str(v) for v in row] for row in P],
        rational_witness_S=[[str(v) for v in row] for row in S],
        cost=enclose(*bounds['total']))


def difference(a,b,scale=1): return (scale*(a[0]-b[1]),scale*(a[1]-b[0]))


def main():
    all_bounds={}; rows=[]; gs={}
    for p in [1,2,4]:
        g=predictor(p); gs[p]=g; mod=setup(p,g); all_bounds[p]={}; costrows=[]
        for h in range(1,11):
            bb,row=certificate(mod,g,h); all_bounds[p][h]=bb; costrows.append(row)
        winner=2 if p==1 else 1
        assert all(all_bounds[p][winner]['total'][1]<all_bounds[p][h]['total'][0]
                   for h in range(1,11) if h!=winner)
        a=difference(all_bounds[p][2]['process'],all_bounds[p][1]['process'],2)
        b=difference(all_bounds[p][2]['measurement'],all_bounds[p][1]['measurement'],2)
        assert b[1]<0
        if p==1:
            assert a[1]<0; threshold=None
        else:
            assert a[0]>0
            threshold=enclose(a[0]/(-b[0]),a[1]/(-b[1]),6)
        rows.append(dict(p=p,estimation_error_trace_exact=str(np.trace(g['E'])),
            estimation_error_trace=float(np.trace(g['E'])),unique_best_h=winner,
            L_exact=[[str(v) for v in row] for row in g['L']],
            F_exact=[[str(v) for v in row] for row in g['F']],
            E_exact=[[str(v) for v in row] for row in g['E']],
            all_candidate_orderings_certified=True,costs=costrows,
            h2_process_coefficient=enclose(*a),h2_measurement_coefficient=enclose(*b),
            frozen_predictor_h2_noise_ratio_threshold=threshold))
        print('Certified p='+str(p),file=sys.stderr,flush=True)
    Rplan=eye(10)+gs[1]['T'].T@gs[1]['T']; K=gs[1]['K']; reductions=[]
    for old,new in [(1,2),(2,4)]:
        reduction=gs[old]['E']-gs[new]['E']
        assert positive_definite(reduction)
        benefit=np.trace(Rplan@K@reduction@K.T)
        assert benefit>0
        reductions.append(dict(old_p=old,new_p=new,error_reduction_positive_definite=True,
            one_plan_cost_reduction_exact=str(benefit),one_plan_cost_reduction=float(benefit)))
    increase=difference(all_bounds[2][3]['total'],all_bounds[1][3]['total'])
    assert increase[0]>0
    j1change=difference(all_bounds[4][1]['total'],all_bounds[1][1]['total'])
    j2change=difference(all_bounds[4][2]['total'],all_bounds[1][2]['total'])
    gapchange=difference(j2change,j1change)
    assert gapchange[0]>0
    print(json.dumps(dict(plant=dict(A=[['1/2','1'],['0','3/4']],B=[['1/4'],['1']],C=[['1','0']]),
        H=10,training=dict(input_covariance=1,W='I_2',V=1),evaluation=dict(W='I_2',V=1),
        certification='Exact rational LDL checks of Schur and dual cost-enclosure certificates; floating point only proposes witnesses.',
        rows=rows,estimation_and_one_plan_reductions=reductions,
        fixed_h3_cost_increase_p1_to_p2=enclose(*increase),
        baseline_cost_change_p1_to_p4=enclose(*j1change),
        h2_cost_change_p1_to_p4=enclose(*j2change),
        execution_gap_change_p1_to_p4=enclose(*gapchange)),indent=2))


if __name__=='__main__': main()
