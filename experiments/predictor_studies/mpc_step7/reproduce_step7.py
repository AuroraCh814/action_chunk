"""Reconstruct Step 7 from the recorded protocol; no hidden-state training labels.
Run OPENBLAS_NUM_THREADS=1 python reproduce_step7.py. NumPy/SciPy only.
"""
from pathlib import Path
import json
import numpy as np
from scipy.linalg import solve_discrete_are, solve_discrete_lyapunov

HERE=Path(__file__).resolve().parent
NS=[32,128,512,2048,8192]
CASES=[('beneficial',.75,8.49375),('harmful',.5,8.775),('near_tie',.75,1.990781928942166)]

class RNG:
    """Vectorized, bit-exact Mulberry32; Box--Muller with a cached spare."""
    def __init__(self,seeds): self.state=np.array(seeds,dtype=np.uint32); self.spare=None
    def uniform(self):
        self.state=self.state+np.uint32(0x6D2B79F5)
        t=self.state.copy(); t=(t^(t>>15))*(t|np.uint32(1))
        t^=t+(t^(t>>7))*(t|np.uint32(61))
        return ((t^(t>>14)).astype(np.float64))/4294967296.
    def normal(self):
        if self.spare is not None:
            z=self.spare; self.spare=None; return z
        r=np.sqrt(-2*np.log(np.maximum(self.uniform(),1/4294967296.)))
        angle=2*np.pi*self.uniform(); self.spare=r*np.sin(angle); return r*np.cos(angle)

def alpha(a,s):
    b=s+a*a-1; p=(b+np.hypot(b,2*np.sqrt(s)))/2
    return p/(1+p)

def cost(M,N,Q,kappa=0.):
    rho=float(np.max(np.abs(np.linalg.eigvals(M))))
    if rho>=1: return dict(stable=False,rho=rho,J=None)
    S=solve_discrete_lyapunov(M,N)
    return dict(stable=True,rho=rho,J=float(np.trace(Q@S)+kappa))

def controlled_blocks(a,s,b,d=0.):
    al=alpha(a,s); f=a*(1-al); g=a*al*b; k=a*al*d
    ell=np.array([-g,0.,-k])
    M1=np.array([[0.,1.,0.],[-g,a,-k],ell])
    M2=np.array([[-g,a,-k],[-g*(a+f),a*a,-k*(a+f)],f*ell])
    N1=np.diag([1/s,1.,0.]); N2=np.zeros((3,3));N2[:2,:2]=[[1+1/s,a],[a,1+a*a]]
    Q1=np.diag([s,0.,0.])+np.outer(ell,ell)
    Q2=np.diag([s/2,s/2,0.])+.5*(1+f*f)*np.outer(ell,ell)
    return [(M1,N1,Q1,0.),(M2,N2,Q2,.5)]

def controlled():
    rows=[]
    for mi,mode in enumerate(['trajectory','independent']):
        for ci,(name,a,s) in enumerate(CASES):
            seeds=[(20261020^(((ci+1)*0x9E3779B9)&0xffffffff)^(((r+1)*0x85EBCA6B)&0xffffffff)^(((mi+1)*0xC2B2AE35)&0xffffffff)) for r in range(500)]
            rng=RNG(seeds); px=2/(1-a*a)
            x=np.sqrt(px)*rng.normal(); z=x+np.sqrt(1/s)*rng.normal()
            zz=np.zeros(500);zu=zz.copy();uu=zz.copy();zt=zz.copy();ut=zz.copy()
            for n in range(1,NS[-1]+1):
                if mode=='independent': x=np.sqrt(px)*rng.normal();z=x+np.sqrt(1/s)*rng.normal()
                u=rng.normal(); nx=a*x+u+rng.normal();target=nx+np.sqrt(1/s)*rng.normal()
                zz+=z*z;zu+=z*u;uu+=u*u;zt+=z*target;ut+=u*target
                x,z=nx,target
                if n not in NS: continue
                b0=zt/zz;det=zz*uu-zu*zu;b1=(zt*uu-ut*zu)/det;d1=(ut*zz-zt*zu)/det
                for method,bs,ds in [('observation_only',b0,np.zeros(500)),('same_slope_plus_input',b0,np.ones(500)),('joint_fit',b1,d1)]:
                    for rep,(b,d) in enumerate(zip(bs,ds)):
                        v=[cost(*v) for v in controlled_blocks(a,s,b,d)]
                        rows.append(dict(case=name,mode=mode,N=n,rep=rep,seed=seeds[rep],method=method,b=float(b),d=float(d),h1=v[0],h2=v[1]))
    return rows

def full_blocks(A,B,W,V,F,h):
    Phi=np.array([[1.,0.,0.],[0.,1.,0.]])
    sensor=np.zeros(2);noise=np.zeros((2,2));Q=np.zeros((3,3));kap=0.
    for j in range(h):
        fy=F[j,0];fp=0. if F.shape[1]==1 else F[j,1]
        ell=np.array([fy,0.,fp])
        Q+=np.outer(Phi[0],Phi[0])+np.outer(ell,ell)
        kap+=V+noise[0,0]+V*sensor[0]**2+V*fy**2
        Phi=A@Phi+np.outer(B,ell);sensor=A@sensor+B*fy;noise=A@noise@A.T+W
    M=np.vstack([Phi,ell]);N=np.zeros((3,3));N[:2,:2]=noise+V*np.outer(sensor,sensor)
    N[:2,2]=N[2,:2]=V*sensor*fy;N[2,2]=V*fy**2
    return M,N,Q/h,kap/h

def full():
    H=10;count=200;rows=[]
    cfgs=[(name,np.array([[0.,np.sqrt(s)],[0.,a]]),np.array([0.,1.]),np.diag([.5,1.]),.5) for name,a,s in CASES]
    cfgs.append(('original',np.array([[.5,1.],[0.,.75]]),np.array([.25,1.]),np.eye(2),1.))
    for ci,(name,A,B,W,V) in enumerate(cfgs):
        seeds=[(20261021^(((ci+1)*0x27D4EB2D)&0xffffffff)^(((r+1)*0x165667B1)&0xffffffff)) for r in range(count)]
        for init in ['stationary','zero']:
            rng=RNG(seeds);P=solve_discrete_lyapunov(A,W+np.outer(B,B));L=np.linalg.cholesky(P)
            g0,g1=rng.normal(),rng.normal();x=np.column_stack([L[0,0]*g0,L[1,0]*g0+L[1,1]*g1])
            if init=='zero':x*=0
            total=NS[-1]+H+1;ys=np.empty((count,total+1));us=np.empty_like(ys)
            for t in range(total+1):
                ys[:,t]=x[:,0]+np.sqrt(V)*rng.normal();us[:,t]=rng.normal()
                n0,n1=rng.normal(),rng.normal();nw=np.column_stack([np.sqrt(W[0,0])*n0,np.sqrt(W[1,1])*n1])
                x=x@A.T+us[:,t,None]*B+nw
            for n in NS:
                feats=np.stack([ys[:,1:n+1],us[:,:n]]+[us[:,1+j:n+1+j] for j in range(H)],axis=2)
                targets=np.stack([ys[:,2+j:n+2+j] for j in range(H)],axis=2)
                gram=np.einsum('bni,bnj->bij',feats,feats,optimize=True)
                cross=np.einsum('bni,bnj->bij',feats,targets,optimize=True)
                for dh,method in [(1,'observation_only'),(2,'previous_input')]:
                    idx=[0]+list(range(2,H+2)) if dh==1 else list(range(H+2))
                    gr=gram[:,idx,:][:,:,idx];cr=cross[:,idx,:]
                    G=np.linalg.solve(gr,cr).transpose(0,2,1);Gu=G[:,:,dh:];Gz=G[:,:,:dh]
                    F=-np.linalg.solve(np.eye(H)+Gu.transpose(0,2,1)@Gu,Gu.transpose(0,2,1)@Gz)
                    for rep in range(count):
                        vv=[cost(*full_blocks(A,B,W,V,F[rep],h)) for h in [1,2]]
                        rows.append(dict(case=name,initialization=init,N=n,rep=rep,seed=seeds[rep],method=method,F=F[rep].tolist(),h1=vv[0],h2=vv[1]))
    return rows

def summarize(rows,keys):
    groups={}
    for row in rows:
        key=tuple(row[k] for k in keys);groups.setdefault(key,[]).append(row)
    out=[]
    for key,rr in groups.items():
        good=[r for r in rr if r['h1']['stable'] and r['h2']['stable']]
        gap=np.array([r['h2']['J']-r['h1']['J'] for r in good])
        out.append(dict(zip(keys,key))|dict(total=len(rr),both_stable=len(good),h2_wins=int(np.sum(gap<0)),mean_delta=float(gap.mean()) if len(gap) else None,standard_error=float(gap.std(ddof=1)/np.sqrt(len(gap))) if len(gap)>1 else None))
    return out

if __name__=='__main__':
    c=controlled();f=full()
    (HERE/'step7_controlled_rerun.json').write_text(json.dumps(c,separators=(',',':')))
    (HERE/'step7_full_predictor_rerun.json').write_text(json.dumps(f,separators=(',',':')))
    sm=dict(provenance='Deterministic rerun of the recorded seeds and protocol.',controlled=summarize(c,['case','mode','N','method']),full=summarize(f,['case','initialization','N','method']))
    (HERE/'step7_rerun_summary.json').write_text(json.dumps(sm,indent=2))
    print(json.dumps(dict(controlled=[r for r in sm['controlled'] if r['mode']=='trajectory' and r['method']=='observation_only' and r['N']==8192],full=[r for r in sm['full'] if r['initialization']=='zero' and r['N']==8192]),indent=2))
