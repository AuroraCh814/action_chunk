from sensor_symbolic import A, E, S, J1, J2, JH
f=S.lambdify((A,E),(J1,J2,JH),'numpy')
for a in [.1,.2,.3,.4,.5,.6]:print(a, f(a,.5))
# symmetric reductions elementary polynomials
for nm,x in [('J2',J2),('gap12',J1-J2),('gap2H',J2-JH)]:
 nn,dd=S.fraction(S.cancel(x)); sn=S.symmetrize(nn,[A,E],formal=True); sd=S.symmetrize(dd,[A,E],formal=True);print(nm,sn[:2],sd[:2])
