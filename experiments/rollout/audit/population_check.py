from pathlib import Path
import json
import numpy as np
from scipy.linalg import solve_discrete_lyapunov

def model(e,beta=1,H=10):
 A=np.array([[e,10],[0,2/3]]); B=np.array([[beta],[1.]]); C=np.array([[1.,0.]])
 S=solve_discrete_lyapunov(A,np.eye(2)+B@B.T); sy=float((C@S@C.T).item()+1)
 Z=np.array([[sy,(C@A@S@C.T).item(),beta],[(C@A@S@C.T).item(),sy,0.],[beta,0.,1.]])
 XZ=np.column_stack([S@C.T,A@S@C.T,B])
 Gu=np.array([[(C@np.linalg.matrix_power(A,i-j)@B).item() if i>=j else 0 for j in range(H)] for i in range(H)])
 G1=np.vstack([C@np.linalg.matrix_power(A,i+1)@S@C.T/sy for i in range(H)])
 G2=np.vstack([C@np.linalg.matrix_power(A,i+1)@XZ@np.linalg.inv(Z) for i in range(H)])
 F1=-np.linalg.solve(np.eye(H)+Gu.T@Gu,Gu.T@G1).ravel()
 F2=-np.linalg.solve(np.eye(H)+Gu.T@Gu,Gu.T@G2)
 return A,B,C,F1,F2

def static(A,B,C,k):
 P=solve_discrete_lyapunov(A+B*k@C,np.eye(2)+(B*k)@(B*k).T)
 return (1+k*k)*((C@P@C.T).item()+1)

def mem(A,B,C,k):
 ky,ko,ku=k
 M=np.block([[A+B*ky@C,B*ko,B*ku],[C,np.zeros((1,2))],[ky*C,np.array([[ko,ku]])]])
 L=np.block([[np.eye(2),B*ky],[np.zeros((1,2)),np.ones((1,1))],[np.zeros((1,2)),np.array([[ky]])]])
 P=solve_discrete_lyapunov(M,L@L.T)
 u=np.r_[ky*C.ravel(),ko,ku]
 return P[0,0]+1+u@P@u+ky**2

def chunk(A,B,C,f0,f1):
 M=A@A+A@B*f0@C+B*f1@C
 N=np.column_stack([A,np.eye(2),A@B*f0+B*f1])
 P=solve_discrete_lyapunov(M,N@N.T)
 A0=A+B*f0@C
 P1=A0@P@A0.T+np.eye(2)+(B*f0)@(B*f0).T
 sy=(C@P@C.T).item()+1
 return ((1+f0*f0)*sy+(C@P1@C.T).item()+1+f1*f1*sy)/2
if __name__=='__main__':
 records=json.loads((Path(__file__).resolve().parents[2]/'inputs/population_results.json').read_text())
 for e in [0.,1/3]:
  A,B,C,F1,F2=model(e)
  out={'J_original':static(A,B,C,F1[0]),'J_half':static(A,B,C,F1[0]/2),'J_chunk':chunk(A,B,C,*F1[:2]),'J_memory':mem(A,B,C,F2[0])}
  target=[r for r in records if r['e']==e and r['beta']==1][0]
  err={k:out[k]-target[k] for k in out}
  print(e,F1[:2],F2[0],out,err)
  assert max(abs(v) for v in err.values())<1e-9
 print('Population stage cost and controllers independently reproduce all eight archived values.')
