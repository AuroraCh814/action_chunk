import numpy as np
from scipy.linalg import solve_discrete_lyapunov as lyap

def calc(a,d):
 D=1+d*d+2*a*d
 b=(1+a*d)*(a+d)/(d*D)
 A=np.array([[a,0],[1,0.]])
 B=np.array([1.,0]); C=np.array([d,1.])
 def static(b):
  M=A-np.outer(B,C)*b
  if max(abs(np.linalg.eigvals(M)))>=1:return np.nan
  S=lyap(M,np.diag([1.,0]));return C@S@C
 f=-1/d
 M=A@A-b*np.outer(A@B+f*B,C)
 if max(abs(np.linalg.eigvals(M)))<1:
  S=lyap(M,A@np.diag([1.,0])@A.T+np.diag([1.,0]))
  M1=A-b*np.outer(B,C)
  S1=M1@S@M1.T+np.diag([1.,0])
  j2=(C@S@C+C@S1@C)/2
 else:j2=np.nan
 return b,static(b),j2,static(b/2)
for a in [.6,.8,.95]:
 for d in [.1,.3,.5,.8,1.,1.2,2,4]: print(a,d,calc(a,d))
