import sympy as S, json
from pathlib import Path
R=S.Rational
A=S.Matrix([[R(1,2),10],[0,R(1,2)]]);B=S.Matrix([0,1]);C=S.Matrix([[1,0]]);W=S.eye(2);V=S.Integer(1);H=10

def lyap(M,N):
 n=M.rows;symbols=S.symbols('q:'+str(n*n));X=S.Matrix(n,n,symbols)
 sol=S.solve(list(X-M*X*M.T-N),symbols)
 return X.subs(sol)
def jury(M):
 t=S.trace(M);d=M.det();return [1-t+d,1+t+d,1-d]
Train=lyap(A,W+B*B.T)
L=Train*C.T/(C*Train*C.T+S.Matrix([[V]]))[0]
O=S.Matrix.vstack(*[C*A**(j+1) for j in range(H)])
T=S.zeros(H)
for j in range(H):
 for i in range(j+1):T[j,i]=(C*A**(j-i)*B)[0]
F=-(S.eye(H)+T.T*T).inv()*T.T*O*L

def cost(h,scale=S.Integer(1)):
 E=S.Matrix([[1,0,0],[0,1,0]]);Q=S.zeros(3);N=S.zeros(2);offset=0
 for j in range(h):
  K=scale*F[j]*S.Matrix([[1,0,1]])
  output=S.Matrix([[1,0,1]]) if j==0 else C*E
  Q+=output.T*output+K.T*K
  offset+=(V if j else 0)+(C*N*C.T)[0]
  E=A*E+B*K
  N=A*N*A.T+W
 M=E[:,:2]
 Z=S.zeros(3);Z[:2,:2]=lyap(M,N+V*E[:,2:]*E[:,2:].T);Z[2,2]=V
 J=S.factor((S.trace(Q*Z)+offset)/h)
 return J,jury(M)
J1,S1=cost(1);Jh,Sh=cost(1,R(1,2));J2,S2=cost(2)
# Current observation plus previous observation/input memory witness.
a=e=R(1,2); c=S.Integer(10);tau=a+e;prod=a*e
Ky=S.Matrix([[-(tau**2-prod)/c,0,tau*prod/c,-tau]])
# state [physicalx1,physicalz,previous measured y,previous input]
Am=S.zeros(4);Am[:2,:2]=A;Am[:2,:]=Am[:2,:]+B*Ky
Am[2,0]=1;Am[3,:]=Ky
noise=S.zeros(4,3);noise[0,0]=1;noise[1,1]=1;noise[:2,2]=B*Ky[0];noise[2,2]=1;noise[3,2]=Ky[0]
Sm=lyap(Am,noise*noise.T)
Qm=S.diag(1,0,0,0)+Ky.T*Ky
Jm=S.factor(S.trace(Qm*Sm)+V*(1+Ky[0]**2))
assert Am**4==S.zeros(4)
for arr in [S1,Sh,S2]:assert all(x>0 for x in arr)
assert Jm<J2<100*R(19,8)<Jh<J1
out={'setting':{'a':'1/2','e':'1/2','c':10,'H':H,'w1':1,'w2':1,'v':1,'Ru':1},'gains_first_two':[str(x) for x in F[:2]],'costs':{},'static_uniform_floor':237.5,'checks':'exact rational strict ordering, all Jury inequalities, memory nilpotence verified'}
for n,J in [('original',J1),('half',Jh),('chunk',J2),('memory',Jm)]:out['costs'][n]={'exact':str(J),'decimal':float(J)}
out_dir = Path(__file__).resolve().parent / 'outputs'
out_dir.mkdir(exist_ok=True)
(out_dir / 'finite_exact_results.json').write_text(json.dumps(out,indent=2))
print({k:v['decimal'] for k,v in out['costs'].items()});print('exact checks passed')
