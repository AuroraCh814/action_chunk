"""Method-design exploration only: action-error small-gain population bound."""
import numpy as np
from pathlib import Path
from scipy.linalg import solve_discrete_are as dare,solve_discrete_lyapunov as lyap

def root(P):
 e,U=np.linalg.eigh((P+P.T)/2);return (U*np.sqrt(e))@U.T

def l1_bound(A,b,c,M=64):
 P=lyap(A.T,np.eye(len(A)));T=root(P);Ti=np.linalg.inv(T)
 r=np.linalg.norm(T@A@Ti,2)
 if r>=1: return np.inf,dict(r=r)
 Ap=np.eye(len(A));partial=0.
 for j in range(M):
  partial+=abs(float((c@Ap@b).item()));Ap=Ap@A
 tail=float(np.linalg.norm(c@Ap@Ti,2)*np.linalg.norm(T@b,2)/(1-r))
 return partial+tail,dict(r=r,partial=partial,tail=tail,M=M)

def certificate(a,v,p,H=10):
 A=np.array([[.45,.6],[.05,a]]);B=np.array([[.25],[1.]]);C=np.array([[1.,0.]])
 W=np.diag([.5,1]);V=np.array([[v]])
 P=dare(A,B,C.T@C,np.eye(1));S=1+float((B.T@P@B).item());K=-np.linalg.solve(np.array([[S]]),B.T@P@A)
 Pi=dare(A.T,C.T,W,V);Sy=C@Pi@C.T+V;L=np.linalg.solve(Sy,C@Pi).T;D=L@Sy@L.T
 O=np.vstack([C@np.linalg.matrix_power(A,j+1) for j in range(H)])
 T=np.zeros((H,H))
 for j in range(H):
  for ell in range(j+1):T[j,ell]=(C@np.linalg.matrix_power(A,j-ell)@B).item()
 KH=(-np.linalg.solve(np.eye(H)+T.T@T,T.T@O))[:1]
 AH=A+B@KH;Sig=lyap(AH,D);B2=S*float((K@D@K.T).item())/2
 E=lyap(A,W+B@B.T);F=None;terms=[];gains=[]
 for i in range(p):
  Li=np.linalg.solve(C@E@C.T+V,C@E).T;J=np.eye(2)-Li@C
  if i==0:F=J.copy()
  else:F=J@A@F;terms=[J@A@x for x in terms]
  terms.append(Li-L);gains.append(Li)
  E=J@E@J.T+Li@V@Li.T
  E=A@E@A.T+W
 f=KH@F
 prior=float((f@AH@Sig@AH.T@f.T).item())
 gain=sum(float((KH@x@Sy@x.T@KH.T).item()) for x in terms)
 rho,ri=l1_bound(AH,B,f)
 perturb,qi=l1_bound(AH,B,KH-K)
 q=1+perturb
 dref=S*float(((KH-K)@Sig@(KH-K).T).item())
 U=(np.sqrt(max(0,dref))+np.sqrt(S)*q*np.sqrt(max(0,prior+gain))/(1-rho))**2 if rho<1 else np.inf
 return dict(a=a,V=v,p=p,B2=B2,Dref=dref,U=U,ratio=U/B2,rho=rho,q=q,prior=prior,gain=gain,ri=ri,qi=qi,F=F.tolist(),K=K.tolist(),KH=KH.tolist(),terms=[x.tolist() for x in terms])

if __name__=='__main__':
 import json
 rows=[certificate(a,v,p) for a in [.3,.65,.85] for v in [.1,1,10] for p in [1,2,3,4,6,8]]
 for a in [.3,.65,.85]:
  for v in [.1,1,10]:
   rr=[r for r in rows if r['a']==a and r['V']==v]
   print(a,v,'ratios',[(r['p'],round(r['ratio'],4),round(r['rho'],4)) for r in rr])
 Path(__file__).with_name('action_small_gain_design.json').write_text(json.dumps(rows,indent=2)+'\n')
