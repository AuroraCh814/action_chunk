"""Post-run numerical-risk extrema checks, not independent training evidence.

Select the spectral radius nearest to one and the stable radius nearest to
one among all stored controllers. Check these two extrema at 80 digits using
physical transition matrices assembled afresh from encoded inputs.
"""
from pathlib import Path
import json,hashlib
import numpy as np
import mpmath as mp
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent/'experiment'
r=[json.loads(l) for l in (ROOT/'step11_raw.jsonl').read_text().splitlines()]
cfg=json.loads((ROOT/'protocol_step11.json').read_text())['configs'];f=np.load(ROOT/'step11_fits_statistics.npz')
entries=[(abs(1-c['rho']),x['index'],x['case'],name,h,c['stable'],c['rho']) for x in r for name,y in x['controllers'].items() for h,c in y.items() if h in ['h1','h2']]
selected=[min(entries),min(x for x in entries if x[-2])]

def matrix(a):return mp.matrix([[mp.mpf(repr(float(x))) for x in row] for row in np.asarray(a)])
def spectrum(config,F,p,h):
 with mp.workdps(80):
    A=matrix(config['A']);B=matrix(config['B']);C=matrix(config['C']);F=matrix(F);n=A.rows;d=n+2*p-1
    T=mp.zeros(d);b=mp.zeros(d,1);Z=mp.zeros(2*p-1,d)
    for i in range(n):
      for j in range(n):T[i,j]=A[i,j]
      b[i]=B[i]
    CA=C*A;CB=C*B
    for j in range(n):T[n,j]=CA[0,j]
    b[n]=CB[0]
    for i in range(1,p):T[n+i,n+i-1]=1
    if p>1:
      b[n+p]=1
      for i in range(1,p-1):T[n+p+i,n+p+i-1]=1
    for i in range(p):Z[i,n+p-1-i]=1
    for i in range(p-1):Z[p+i,n+2*p-2-i]=1
    M=mp.eye(d)
    for j in range(h):M=T*M+b*F[j:j+1,:]*Z
    eig=mp.eig(M,left=False,right=False);rho=max(abs(x) for x in eig)
    return dict(rho_60digits=mp.nstr(rho,60),rho=float(rho),stable=bool(rho<1),eigenvalues_40digits=[mp.nstr(x,40) for x in eig])

out={'selection_rule':'Nearest-to-one spectral radius overall and nearest-to-one among stable saved controllers; post-run numerical-risk extrema, no new training evidence','spectral_checks':[]}
for _,i,name,method,htag,stable,rho in selected:
 row=r[i];p=1 if method=='short' else 4;h=int(htag[-1]);check=spectrum(cfg[row['case_index']],f['F_'+method][i],p,h)
 check.update(index=i,case=name,method=method,h=h,primary_rho=rho,primary_stable=stable,absolute_difference=abs(rho-check['rho']))
 out['spectral_checks'].append(check)
Ds=[(abs(x['controllers']['repair']['h1']['D']-x['B2']),x['index'],x['case'],x['rep'],x['N'],x['controllers']['repair']['h1']['D']-x['B2']) for x in r if x['controllers']['repair']['h1']['stable']]
out['minimum_abs_repair_floor_margin']=dict(zip(['absolute_margin','index','case','rep','N','signed_D_minus_B2'],min(Ds)))
out['smallest_absolute_gap']=min(abs(x['Gamma']) for x in r if x['Gamma'] is not None)
out['source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
out['passed']=all(x['stable']==x['primary_stable'] and x['absolute_difference']<1e-12 for x in out['spectral_checks'])
(HERE/'numerical_risk_audit.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
if not out['passed']:raise SystemExit(1)
