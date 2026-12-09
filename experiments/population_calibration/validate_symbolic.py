"""Exact algebra checks for the post-14B consolidation. No simulation sweep."""
from pathlib import Path
import json
import sympy as sp

r,b,a,s,q,v=sp.symbols('r b a s q v',positive=True)
L1=(1+r)/(1-r**3)
L2=1+r+r**2/2
Lhalf=(1+r/2)/((1-r/2)*(1+r**2/4))
gap=sp.factor(L2-Lhalf)
assert sp.simplify(gap-r**2*(4-2*r-r**3)/(2*(2-r)*(r**2+4)))==0
assert sp.simplify(Lhalf-(1+r)-r**2*(r**2-r+2)/((2-r)*(r**2+4)))==0
assert sp.simplify(L1-L2-r**2*(r**3+2*r**2+2*r-1)/(2*(1-r**3)))==0
tail=(r-b)**2+r*(r-2*b)**2
bmin=r*(1+2*r)/(1+4*r)
delta=r**3/(1+4*r)
assert sp.simplify(tail-(1+4*r)*(b-bmin)**2-delta)==0

# Solve the normalized static AR(2) covariance independently.
p11,p12,p22=sp.symbols('p11 p12 p22')
P=sp.Matrix([[p11,p12],[p12,p22]])
M=sp.Matrix([[0,1],[-b,a]])
res=P-M*P*M.T-sp.diag(0,v)
sol=sp.solve([res[0,0],res[0,1],res[1,1]],[p11,p12,p22])
formula=v*(1+b)/((1-b)*((1+b)**2-a*a))
assert sp.simplify(sol[p22]-formula)==0
assert sp.simplify((formula/v).subs(b,a*a/2)-Lhalf.subs(r,a*a))==0

# Exact finite-c static cost from independent process/measurement noises.
varhidden=(v+b*b*q/s)*(1+b)/((1-b)*((1+b)**2-a*a))
Jstatic=(s+b*b)*(varhidden+q/s)
assert sp.simplify(sp.limit(Jstatic/s,s,sp.oo)-formula)==0

# Memory witness: impulse coefficient sums from independent w and eta streams.
Jmemory=s*v*(1+r)+q*(1+r*r)+r*r*v+r*r*(1+r)*q/s
lower=s*v*(1+r+delta)
D=v*delta; AA=q*(1+r*r)+r*r*v; BB=r*r*(1+r)*q
assert sp.simplify(s*(lower-Jmemory)-(D*s*s-AA*s-BB))==0
Mchunk=sp.Matrix([[-a*a,a],[-a**3,a*a]])
Mmemory=sp.Matrix([[a,-a*a,-a],[1,0,0],[0,-a*a,-a]])
assert Mchunk**2==sp.zeros(2)
assert Mmemory**3==sp.zeros(3)

out={'all_checks_passed':True,'method':'Exact symbolic rational identities; no trained models or simulated trajectories',
     'chunk_minus_half':str(gap),'half_minus_full_history_limit':str(sp.factor(Lhalf-1-r)),
     'original_minus_chunk':str(sp.factor(L1-L2)),
     'tail_completion_of_square':str((1+4*r)*(b-bmin)**2+delta),
     'uniform_static_lower_excess':str(delta),
     'static_covariance':str(formula),'memory_witness_cost':str(Jmemory),
     'chunk_limit_nilpotence':True,'memory_internal_nilpotence':True,
     'r_star':str(sp.nroots(r**3+2*r*r+2*r-1)[0]),
     'scope':'Exact identities for the population costs and memory controller.'}
root=Path(__file__).resolve().parent / 'outputs'
root.mkdir(exist_ok=True)
(root/'symbolic_validation.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({'all_checks_passed':True,'identities':'all exact','new_stochastic_experiments':False},indent=2))
