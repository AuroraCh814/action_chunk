import numpy as np
from scipy.linalg import solve_discrete_lyapunov

def setup(a,e,c,H=10,Ru=1,w1=1,w2=1,v=1):
 A=np.array([[e,c],[0,a]]); B=np.array([[0.],[1.]]); C=np.array([[1.,0]])
 W=np.diag([w1,w2]); S=solve_discrete_lyapunov(A,W+Ru*B@B.T)
 L=S@C.T/(C@S@C.T+v).item()
 O=np.vstack([C@np.linalg.matrix_power(A,j+1) for j in range(H)])
 T=np.zeros((H,H))
 for j in range(H):
  for i in range(j+1):T[j,i]=(C@np.linalg.matrix_power(A,j-i)@B).item()
 F=-np.linalg.solve(np.eye(H)+T.T@T,T.T@O@L).ravel()
 return A,B,C,W,v,F

def cost(a,e,c,F,h,W=None,v=1):
 A=np.array([[e,c],[0,a]]);B=np.array([[0.],[1.]]);C=np.array([[1.,0]])
 if W is None: W=np.eye(2)
 # state at boundary [physical state, sensed noise]
 E=np.column_stack([np.eye(2),np.zeros(2)])
 Q=np.zeros((3,3)); offset=0.;N=np.zeros((2,2))
 for j in range(h):
  K=F[j]*np.array([[1.,0.,1.]])
  Q+=E.T@C.T@C@E+K.T@K
  # actual current y noise correlated with boundary eta at phase0
  if j==0:Q-=E.T@C.T@C@E;Q+=np.array([[1.],[0.],[1.]])@np.array([[1.,0.,1.]])
  else:offset+=v
  offset+=np.trace(C@N@C.T)
  E=A@E+B@K
  N=A@N@A.T+W
 M=E[:,:2];rho=max(abs(np.linalg.eigvals(M)))
 if rho>=1:return float('inf'),rho
 S=solve_discrete_lyapunov(M,N+v*E[:,2:]@E[:,2:].T)
 Z=np.zeros((3,3));Z[:2,:2]=S;Z[2,2]=v
 return (np.trace(Q@Z)+offset)/h,rho
if __name__=='__main__':
 for a in [.65,.75,.85]:
  for e in [.25,.5,.75]:
   A,B,C,W,v,F=setup(a,e,100)
   print(a,e,'g',-100*F[:2], 'costs',*[cost(a,e,100,f,h)[0]/10000 for f,h in [(F*.5,1),(F,2),(F,1)]])
