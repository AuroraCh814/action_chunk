"""Independent population/history audit; no random data and no learned fits."""
import json
from pathlib import Path
import numpy as np
from scipy.linalg import solve_discrete_lyapunov

A=np.array([[.5,10.],[0.,.5]])
B=np.array([[0.],[1.]])
C=np.array([[1.,0.]])
W=np.eye(2);V=1.;RU=1.;H=10

S=solve_discrete_lyapunov(A,W+RU*B@B.T)
var_y=(C@S@C.T).item()+V
lag=(C@A@S@C.T).item()
R=np.array([[var_y,lag,0.],[lag,var_y,0.],[0.,0.,RU]])
XH=np.hstack([S@C.T,A@S@C.T,RU*B])
L=XH@np.linalg.inv(R)
O=np.vstack([C@np.linalg.matrix_power(A,j) for j in range(1,H+1)])
T=np.zeros((H,H))
for j in range(H):
    for i in range(j+1):
        T[j,i]=(C@np.linalg.matrix_power(A,j-i)@B).item()
Ghist=O@L
F=-np.linalg.solve(np.eye(H)+T.T@T,T.T@Ghist)
f0,f1,f2=F[0]
K=np.array([[f0,0.,f1,f2]])
M=np.zeros((4,4));M[:2,:2]=A;M[:2,:]+=B@K
M[2,0]=1.;M[3,:]=K
G=np.zeros((4,3));G[:2,:2]=np.eye(2);G[:2,2:]=B*f0;G[2,2]=1;G[3,2]=f0
Sigma=solve_discrete_lyapunov(M,G@np.diag([1.,1.,V])@G.T)
Cy=np.array([[1.,0.,0.,0.]])
Q=Cy.T@Cy+K.T@K
J=np.trace(Q@Sigma)+V*(1+f0*f0)
resid=np.max(np.abs(Sigma-M@Sigma@M.T-G@G.T))
result={
 'training_state_covariance':S.tolist(), 'history_covariance':R.tolist(),
 'state_history_cross_covariance':XH.tolist(), 'population_estimator':L.tolist(),
 'population_p2_first_action_gain':F[0].tolist(),
 'population_p2_cost':float(J),'spectral_radius':float(max(abs(np.linalg.eigvals(M)))),
 'Lyapunov_residual_maxabs':float(resid),
 'scope':'Population analytical covariance calculation only; no fitted stochastic datasets.'}
out_dir = Path(__file__).resolve().parent / 'outputs'
out_dir.mkdir(exist_ok=True)
(out_dir / 'protocol_population_audit.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
