from sensor_symbolic import A, E, S, J1, J2, T, js
JC=S.factor(js(T*T/2));gap=S.factor(J2-JC)
print('gap=',gap)
print('symnum=',S.symmetrize(S.fraction(S.cancel(gap))[0],[A,E],formal=True)[:2])
f=S.lambdify((A,E),(J1,J2,JC),'numpy')
for a,e in [(.1,.5),(.3,.5),(.5,.5),(.6,.5),(.01,.8),(.2,.8),(.8,.01)]: print(a,e,f(a,e))
