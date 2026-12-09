import sympy as S
A,E=S.symbols('a e',positive=True);T=A+E;P=A*E;K=A*(1-E**2)/(1+P)
B=T*T/(1+P)-P;D=T*T/(1+P);DH=(D+P)/2
M=S.Matrix([[-T*K,T],[-A*A*K,A*A]])
N=S.Matrix([[1,A],[A,A*A+1]])
Q=S.Matrix([[1+E*E,E],[E,1]])/2
t=S.trace(M)
J2=S.factor(S.trace(Q*N)+S.trace(Q*M*N*M.T)/(1-t*t))
def js(d):return (1+d)/((1-d)*((1+d)**2-T*T))
J1=S.factor(js(D));JH=S.factor(js(DH));

if __name__ == '__main__':
    print('J2=',J2)
    for key,x in [('gap12',J1-J2),('gap2H',J2-JH)]:
        print(key,S.factor(x))
        print('e1/2',S.factor(x.subs(E,S.Rational(1,2))))
        print('a=e',S.factor(x.subs(E,A)))
