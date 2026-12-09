"""Exact rational audit of the frozen H=10, h=2 oracle reset controller.

Uses only Python standard-library Fraction arithmetic. No fitting or controller
retuning occurs. State is z=(x1,sqrt(s)*x2), scaled input nu=sqrt(s)*u.
"""
from fractions import Fraction as F
from pathlib import Path
import json

def mat(rows): return [[F(x) for x in row] for row in rows]
def tr(a): return [list(x) for x in zip(*a)]
def mul(a,b): return [[sum((x*y for x,y in zip(row,col)),F(0)) for col in zip(*b)] for row in a]
def add(a,b): return [[x+y for x,y in zip(r,t)] for r,t in zip(a,b)]
def scale(k,a): return [[k*x for x in row] for row in a]
def eye(n): return [[F(i==j) for j in range(n)] for i in range(n)]
def outer(a,b): return mul(a,tr(b))
def solve(a,b):
    n=len(a); cols=len(b[0]); aug=[list(r)+list(t) for r,t in zip(a,b)]
    for j in range(n):
        p=next(i for i in range(j,n) if aug[i][j])
        aug[j],aug[p]=aug[p],aug[j]
        q=aug[j][j]; aug[j]=[v/q for v in aug[j]]
        for i in range(n):
            if i!=j:
                q=aug[i][j];aug[i]=[v-q*w for v,w in zip(aug[i],aug[j])]
    return [r[n:n+cols] for r in aug]
def quad(a,p): return mul(mul(a,p),tr(a))
def enc(x):
    if isinstance(x,F):return {"exact":str(x),"float":float(x)}
    if isinstance(x,list):return [enc(v) for v in x]
    if isinstance(x,dict):return {k:enc(v) for k,v in x.items()}
    return x

def run():
    a=F(3,4); s=F(1359,160);V=F(1,2);H=10
    A=mat([[0,1],[0,a]]);B=mat([[0],[1]]);C=mat([[1,0]])
    W=mat([[F(1,2),0],[0,s]])
    Pi=mat([[F(19,2),F(27,4)],[F(27,4),F(2169,160)]])
    innov=quad(C,Pi)[0][0]+V
    K=scale(1/innov,mul(mul(A,Pi),tr(C)))
    ric_res=add(add(quad(A,Pi),W),scale(-1,add(scale(innov,outer(K,K)),Pi)))
    assert ric_res==mat([[0,0],[0,0]])
    # Trace and determinant certify error eigenvalues 0 and .075.
    Abar=add(A,scale(-1,mul(K,C)))
    Abar_trace=Abar[0][0]+Abar[1][1]
    Abar_det=Abar[0][0]*Abar[1][1]-Abar[0][1]*Abar[1][0]
    assert Abar_trace==F(3,40) and Abar_det==0
    powers=[eye(2)]
    for j in range(H):powers.append(mul(powers[-1],A))
    O=[mul(C,powers[j])[0] for j in range(H)]
    T=[[mul(mul(C,powers[j-k]),B)[0][0] if k<=j else F(0) for k in range(H)] for j in range(H)]
    R=add(scale(1/s,eye(H)),mul(tr(T),T))
    rhs=scale(-1,mul(mul(tr(T),O),K))
    G=solve(R,rhs)
    assert mul(R,G)==rhs
    g0,g1=G[0][0],G[1][0]
    M0=add(A,scale(g0,mul(B,C)))
    D=add(scale(g0,mul(A,B)),scale(g1,B))
    Phi=add(mul(A,A),mul(D,C))
    Omega=add(add(quad(A,W),W),scale(V,outer(D,D)))
    # Solve symmetric covariance equation in three independent entries.
    bases=[mat([[1,0],[0,0]]),mat([[0,1],[1,0]]),mat([[0,0],[0,1]])]
    uv=lambda m:[m[0][0],m[0][1],m[1][1]]
    coef=tr([uv(add(e,scale(-1,quad(Phi,e)))) for e in bases])
    pp=solve(coef,[[x] for x in uv(Omega)])
    P0=mat([[pp[0][0],pp[1][0]],[pp[1][0],pp[2][0]]])
    assert P0==add(quad(Phi,P0),Omega)
    assert P0[0][0]>0 and P0[0][0]*P0[1][1]-P0[0][1]**2>0
    P1=add(add(quad(M0,P0),W),scale(V*g0*g0,outer(B,B)))
    var_y0=quad(C,P0)[0][0]+V
    cost0=(1+g0*g0/s)*var_y0
    cost1=quad(C,P1)[0][0]+V+g1*g1/s*var_y0
    J=(cost0+cost1)/2
    tau=Phi[0][0]+Phi[1][1];det=Phi[0][0]*Phi[1][1]-Phi[0][1]*Phi[1][0]
    jury=[1-tau+det,1+tau+det,1-det]
    assert all(x>0 for x in jury)
    Jw=F(2083753,136202)
    assert F(160658,10000)<J<F(160659,10000)
    assert F(152989,10000)<Jw<F(152990,10000)
    assert J-Jw>F(7668,10000)
    result=dict(H=H,a=a,s=s,V=V,Pi=Pi,K=K,Abar_trace=Abar_trace,Abar_det=Abar_det,
                chunk_gains=[g0,g1],Phi=Phi,Omega=Omega,P0=P0,P1=P1,
                jury_positive_terms=jury,phase_costs=[cost0,cost1],chunk_cost=J,
                static_witness_cost=Jw,chunk_minus_static=J-Jw,
                relative_improvement=(J-Jw)/J,
                finite_horizon_vs_infinite_gain_differences=[g0+F(729,1600),g1+F(2187,64000)],
                exact_assertions_passed=True)
    out=Path(__file__).parent/'exact_chunk_certificate.json'
    out.write_text(json.dumps(enc(result),indent=2)+'\n')
    print(json.dumps({k:enc(result[k]) for k in ['chunk_gains','chunk_cost','static_witness_cost','chunk_minus_static','relative_improvement','jury_positive_terms','finite_horizon_vs_infinite_gain_differences','exact_assertions_passed']},indent=2))
    return result

if __name__=='__main__':run()
