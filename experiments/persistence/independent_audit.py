import sympy as S
r=S.Rational
a=e=r(1,2);T=a+e;P=a*e;k=a*(1-e*e)/(1+P);b=T*T/(1+P)-P;d=P*T/(1+P)
A=S.Matrix([[e,1],[0,a]]);B=S.Matrix([0,1]);C=S.Matrix([[1,0]])
M=A*A+(-b*A*B+d*B)*C; W=S.diag(0,1);N=A*W*A.T+W;Q=(C.T*C+(C*A).T*(C*A))/2
vec=(S.eye(4)-S.kronecker_product(M,M)).inv()*S.Matrix(list(N))
Sigma=S.Matrix(2,2,list(vec));J2=S.factor(S.trace(Q*Sigma))
D=S.symbols('D',real=True)
F=(1+D)/((1-D)*((1+D)**2-T*T))
print('matrices',M,N,Q,'Sigma',Sigma,'Jchunk',J2,float(J2))
print('Joriginal',S.factor(F.subs(D,P+b)),'half',S.factor(F.subs(D,P+b/2)))
print('derivative',S.factor(S.diff(F,D)))
for floor in [r(7,3),r(19,8),r(119,50)]:
 poly=S.factor(S.together(F-floor)).as_numer_denom()[0]
 print('floor',floor,'poly',poly,'realroots',S.polys.polytools.count_roots(poly,0,1),'at0',poly.subs(D,0),'gapfloorchunk',floor-J2)
print('dopt',S.nroots(D*(1+D)**2-1))
a,e=S.symbols('a e'); T=a+e; P=a*e; K=T*T-P
Mm=S.Matrix([[e,1,0,0],[-K,a,T*P,-T],[1,0,0,0],[-K,0,T*P,-T]])
print('memorychar',S.factor(Mm.charpoly().as_expr()),'memoryM4zero',S.simplify(Mm**4)==S.zeros(4))
# Noise sources xi=w1/c, w=w2, nu=measurement/c independent
G=S.Matrix([[1,0,0],[0,1,-K],[0,0,1],[0,0,-K]])
Q=S.diag(1,0,0,0)
urow=S.Matrix([[-K,0,T*P,-T]])
# y= c*(X+nu); u=urow*state-K*nu, no state-currentnu correlation.
s,w1,w2,v=S.symbols('s w1 w2 v',positive=True)
N=G*S.diag(w1/s,w2,v/s)*G.T
Sig=sum((Mm**j*N*(Mm.T)**j for j in range(4)),S.zeros(4))
Jm=S.factor(s*Sig[0,0]+v+(urow*Sig*urow.T)[0]+K*K*v/s)
print('Jm=',Jm)
print('at half',S.factor(Jm.subs({a:r(1,2),e:r(1,2),w1:1,w2:1,v:1})))
