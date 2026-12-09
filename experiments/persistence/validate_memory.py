import numpy as np
from scipy.linalg import solve_discrete_lyapunov
for a,e,c in [(.5,.5,10),(.3,.5,3),(.6,.2,8)]:
 T=a+e;P=a*e;S=a*a+a*e+e*e;s=c*c;wo=.7;v=.4;sig=1.3
 M=np.array([[e,1,0,0],[-S,a,P*T,-T],[1,0,0,0],[-S,0,P*T,-T]])
 Bw=np.array([0.,1,0,0]);Bx=np.array([1.,0,0,0]);Bv=np.array([0.,-S,1,-S])
 NN=sig*np.outer(Bw,Bw)+wo/s*np.outer(Bx,Bx)+v/s*np.outer(Bv,Bv)
 Cov=solve_discrete_lyapunov(M,NN)
 L=np.array([-S,0,P*T,-T]);j=Cov[0,0]+v/s+(L@Cov@L+S*S*v/s)/s
 R=wo*(1+e*e+a*a*T*T)+v*(1+S*S+P*P*T*T)
 U0=S*S+P*P*T*T
 Ux=S*S+(a*T*T+P*e)**2+(a*P*T)**2
 Uv=S*S+T**6+P*P*(T*T+S)**2+P**4*T*T
 formula=sig*(1+T*T)+(R+sig*U0)/s+(wo*Ux+v*Uv)/s**2
 print(a,e,c,j,formula,abs(j-formula))
 assert abs(j-formula)<1e-11
