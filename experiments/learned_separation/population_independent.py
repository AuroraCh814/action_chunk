"""Independent population direct-predictor history repair audit.
No stochastic fits are generated. True plant is used only for population analysis.
"""
from pathlib import Path
import json
import numpy as np
from scipy.linalg import solve_discrete_lyapunov

A=np.array([[.5,10.],[0.,.5]])
B=np.array([[0.],[1.]])
C=np.array([[1.,0.]])
W=np.eye(2); V=1.; Ru=1.; H=10
S=solve_discrete_lyapunov(A,W+Ru*(B@B.T))
O=np.vstack([C@np.linalg.matrix_power(A,j) for j in range(1,H+1)])
T=np.zeros((H,H))
for j in range(H):
    for i in range(j+1): T[j,i]=(C@np.linalg.matrix_power(A,j-i)@B).item()

def population(p):
    if p==1:
        XH=S@C.T
        HH=C@S@C.T+V
    else:
        XH=np.column_stack([S@C.T,A@S@C.T,B*Ru])
        var=(C@S@C.T).item()+V
        lag=(C@A@S@C.T).item()
        yu=(C@B).item()*Ru
        HH=np.array([[var,lag,yu],[lag,var,0.],[yu,0.,Ru]])
    L=np.linalg.solve(HH,XH.T).T
    G=O@L
    F=-np.linalg.solve(np.eye(H)+T.T@T,T.T@G)
    return XH,HH,L,G,F

def history_cost(f):
    f=np.asarray(f).ravel()
    k=np.r_[f[0]*C.ravel(),f[1:]]
    M=np.zeros((4,4))
    M[:2,:2]=A
    M[:2,:]+=B@k[None,:]
    M[2,:2]=C
    M[3,:]=k
    R=np.zeros((4,3))
    R[:2,:2]=np.eye(2)
    R[:2,2]=(B*f[0]).ravel()
    R[2,2]=1.
    R[3,2]=f[0]
    N=R@np.diag([1.,1.,V])@R.T
    rho=max(abs(np.linalg.eigvals(M)))
    if rho>=1:return dict(stable=False,rho=float(rho),cost=float('inf'))
    P=solve_discrete_lyapunov(M,N)
    cy=np.r_[C.ravel(),0.,0.]
    Q=np.outer(cy,cy)+np.outer(k,k)
    J=float(np.trace(Q@P)+V*(1+f[0]**2))
    residual=np.linalg.norm(P-M@P@M.T-N,ord='fro')
    return dict(stable=True,rho=float(rho),cost=J,lyapunov_residual=float(residual),M=M.tolist(),N=N.tolist(),Q=Q.tolist())

x1,h1,l1,g1,f1=population(1)
x2,h2,l2,g2,f2=population(2)
res={'setting':{'a':.5,'e':.5,'c':10,'H':10,'w1':1,'w2':1,'v':1,'Ru':1},'training_covariance':S.tolist(),'history_crosscovariance':x2.tolist(),'history_covariance':h2.tolist(),'population_estimator':l2.tolist(),'p1_first_two_gains':f1[:2].ravel().tolist(),'p2_first_action_gains':f2[0].tolist(),'p2':history_cost(f2[0]),'known_parameter_witness':history_cost([-.075,.025,-1.])}
out_dir = Path(__file__).resolve().parent / 'outputs'
out_dir.mkdir(exist_ok=True)
(out_dir / 'population_independent.json').write_text(json.dumps(res,indent=2))
print(json.dumps({k:res[k] for k in ['p1_first_two_gains','p2_first_action_gains']},indent=2))
print('Population learned-form repair',res['p2']['cost'],'rho',res['p2']['rho'])
print('Classical witness',res['known_parameter_witness']['cost'])
