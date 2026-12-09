"""Exact rational check of the compact population direct-predictor repair.

This is a deterministic population audit, not a learned-data experiment.
"""
import json
from pathlib import Path
import sympy as s

half=s.Rational(1,2)
A=s.Matrix([[half,10],[0,half]])
B=s.Matrix([0,1]); C=s.Matrix([[1,0]]); H=10

def lyap(M,N):
    n=M.rows
    z=s.symbols('z:'+str(n*n))
    X=s.Matrix(n,n,z)
    sol=s.linsolve(list(X-M*X*M.T-N),z)
    return X.subs(dict(zip(z,next(iter(sol)))))

S=lyap(A,s.eye(2)+B*B.T)
var=(C*S*C.T)[0]+1; lag=(C*A*S*C.T)[0]
HH=s.Matrix([[var,lag,0],[lag,var,0],[0,0,1]])
XH=s.Matrix.hstack(S*C.T,A*S*C.T,B)
L=XH*HH.inv()
O=s.Matrix.vstack(*[C*A**j for j in range(1,H+1)])
T=s.zeros(H)
for j in range(H):
    for i in range(j+1): T[j,i]=(C*A**(j-i)*B)[0]
F=-(s.eye(H)+T.T*T).inv()*T.T*O*L
f=F[0,:]
K=s.Matrix([[f[0],0,f[1],f[2]]])
M=s.zeros(4); M[:2,:2]=A; M[:2,:]+=B*K
M[2,0]=1; M[3,:]=K
R=s.zeros(4,3); R[:2,:2]=s.eye(2)
R[:2,2]=B*f[0]; R[2,2]=1; R[3,2]=f[0]
N=R*R.T
# A positive definite exact Lyapunov solution certifies Schur stability.
P=lyap(M.T,s.eye(4))
minors=[s.factor(P[:i,:i].det()) for i in range(1,5)]
assert P-P.T==s.zeros(4)
assert all(v>0 for v in minors)
assert P-M.T*P*M==s.eye(4)
Scl=lyap(M,N)
Q=s.diag(1,0,0,0)+K.T*K
J=s.factor(s.trace(Q*Scl)+1+f[0]**2)
prior=json.loads((Path(__file__).resolve().parent/'structural_finite_exact_results.json').read_text())
Jchunk=s.Rational(prior['costs']['chunk']['exact'])
assert J<Jchunk<s.Rational(475,2)
out={
    'population_first_action':[str(v) for v in f],
    'population_cost_exact':str(J),
    'population_cost_decimal':float(J),
    'chunk_minus_repair_exact':str(s.factor(Jchunk-J)),
    'chunk_minus_repair_decimal':float(Jchunk-J),
    'stability_certificate':'P-M.T*P*M=I4 and all four leading principal minors of P are exactly positive',
    'positive_lyapunov_minors':[str(v) for v in minors],
    'checks':'Exact rational population repair cost < exact population chunk cost < 237.5; no random fits generated.'
}
out_dir = Path(__file__).resolve().parent / 'outputs'
out_dir.mkdir(exist_ok=True)
(out_dir / 'population_exact.json').write_text(json.dumps(out,indent=2))
print(out['checks'])
print('Repair cost',float(J),'chunk-minus-repair',float(Jchunk-J))
