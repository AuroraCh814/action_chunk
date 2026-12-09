"""Independent Wick covariance audit with direct scalar stationary covariances."""
from pathlib import Path
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import json,sys,functools
import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from independent_expansion import geometry,evaluate
from audit_expansion import CONFIGS
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
BASE=ROOT/'baseline' if (ROOT/'baseline').exists() else ROOT.parent
sys.path.insert(0,str(ROOT/'statistics'));import moment_covariance as mc
import predict_history_gap as pred
sys.path.insert(0,str(ROOT/'theory'));import paired_expansion as pe

class DirectLaw:
    def __init__(self,cfg):
        self.A,self.B,self.C,self.W,self.V=(np.asarray(cfg[k]) for k in ['A','B','C','W','V'])
        self.P=solve_discrete_lyapunov(self.A,self.W+self.B@self.B.T)
    @functools.lru_cache(None)
    def scalar(self,a,b,lag):
        if lag<0:return self.scalar(b,a,-lag)
        if a==b=='u':return float(lag==0)
        if a==b=='y':return float((self.C@self.P@np.linalg.matrix_power(self.A.T,lag)@self.C.T).item())+(self.V.item() if lag==0 else 0.)
        if a=='y' and b=='u':return 0.
        return float((self.C@np.linalg.matrix_power(self.A,lag-1)@self.B).item()) if lag>=1 else 0.
    def gamma(self,items,k):
        return np.array([[self.scalar(a,b,k+j-i) for b,j in items] for a,i in items])

def wick(G,ii,jj):
    return G[ii[:,None],ii[None,:]]*G[jj[:,None],jj[None,:]]+G[ii[:,None],jj[None,:]]*G[jj[:,None],ii[None,:]]

def main():
    pops=json.loads((BASE/'mpc_step12g/population/population_constants.json').read_text())
    saved=np.load(ROOT/'statistics/population_moment_covariances.npz')
    pairs=json.loads((ROOT/'statistics/population_pair_predictions.json').read_text())
    checks=[];fail=[];mx=dict(full_tiny_covariance=0.,large_covariance_entries=0.,paired_linear_covariance=0.,tail_gamma=0.,quadratic_mean=0.)
    for cfg in CONFIGS:
        law=DirectLaw(cfg);name=cfg['name'];selectors={}
        common=mc.geometry(cfg,8)
        for p in [6,8]:
            mom=mc.geometry(cfg,p);pop=pops[f'{name}_p{p}'];g=pe.geometry(pop);ig=geometry(cfg,p,pop);d=len(g['Phi'])
            for k in [0,1,mom['base'],mom['base']+7,60]:
                direct=law.gamma(mom['items'],k)
                production=mc.law.raw_cov(cfg,mom['items'],k)
                err=float(np.max(abs(direct-production)));mx['tail_gamma']=max(mx['tail_gamma'],err)
                if err>1e-10:fail.append(dict(plant=name,p=p,kind='gamma',lag=k,error=err))
            for N in [3,12,25]:
                V=N*wick(law.gamma(mom['items'],0),mom['ii'],mom['jj'])
                for k in range(1,N):
                    C=wick(law.gamma(mom['items'],k),mom['ii'],mom['jj']);V+=(N-k)*(C+C.T)
                V/=N*N;err=float(np.max(abs(V-mc.covariance(mom,N))))
                mx['full_tiny_covariance']=max(mx['full_tiny_covariance'],err)
                checks.append(dict(plant=name,p=p,kind='full_tiny_covariance',N=N,error=err))
                if err>1e-9:fail.append(checks[-1])
            # 48 independent coordinates: exact lag sum through250. Remaining
            # terms decay as spectral radius(A)^(2k), below double precision.
            inds=np.unique(np.linspace(0,len(mom['ii'])-1,48,dtype=int));ii,jj=mom['ii'][inds],mom['jj'][inds]
            C0=wick(law.gamma(mom['items'],0),ii,jj);sum0=C0.copy();sum1=np.zeros_like(C0)
            for k in range(1,251):
                C=wick(law.gamma(mom['items'],k),ii,jj);sum0+=C+C.T;sum1+=k*(C+C.T)
            for B in pred.BUDGETS:
                N=B+4-p;V=sum0/N-sum1/(N*N)
                target=saved[f'{name}_p{p}_B{B}'][np.ix_(inds,inds)]
                err=float(np.max(abs(V-target)));mx['large_covariance_entries']=max(mx['large_covariance_entries'],err)
                if err>1e-10:fail.append(dict(plant=name,p=p,B=B,kind='large_covariance_entries',error=err))
            # Independent physical geometry contracts the entire stored finite
            # covariance, checking every second-order term before release.
            V=saved[f'{name}_p{p}_B{pred.BUDGETS[0]}'];vals,vec=np.linalg.eigh((V+V.T)/2)
            L=vec*np.sqrt(np.maximum(vals,0.));parts={k:0. for k in pred.PARTS}
            for j in range(len(vals)):
                if not np.any(L[:,j]):continue
                D=np.zeros((mom['n'],mom['n']));D[mom['ii'],mom['jj']]=L[:,j];D[mom['jj'],mom['ii']]=L[:,j]
                out=evaluate(ig,D[:d,:d],D[d:,:d]-g['G0']@D[:d,:d])
                for k in parts:parts[k]+=out[k]
            records=json.loads((ROOT/'statistics/population_means.json').read_text())
            original=next(x for x in records if x['plant']==name and x['p']==p and x['B']==pred.BUDGETS[0])
            for k in parts:
                err=abs(parts[k]-original['quadratic_mean_components'][k]);mx['quadratic_mean']=max(mx['quadratic_mean'],err)
                if err>1e-10:fail.append(dict(plant=name,p=p,kind='quadratic_mean',term=k,error=err))
            M=pred.score_selector(g);embedding=np.zeros((35,35));ids=[common['items'].index(x) for x in mom['items']];embedding[np.ix_(ids,ids)]=M;selectors[p]=embedding
        M,Nmat=selectors[6],selectors[8]
        for B in [12,*pred.BUDGETS]:
            n1,n2=B-2,B-4;end=B+2;val=0.
            for k in range(-min(n2-1,250),min(n1-1,250)+1):
                # Explicit window-pair count; no geometric-tail machinery.
                count=sum(7<=t+k<=end for t in range(5,end+1)) if B==12 else max(0,min(end,end-k)-max(5,7-k)+1)
                G=law.gamma(common['items'],k)
                val+=count*2*float(np.trace(M@G@Nmat@G.T))
            val/=n1*n2
            got=mc.linear_average_cross(common,M,Nmat,B,6,8)
            err=abs(got-val);mx['paired_linear_covariance']=max(mx['paired_linear_covariance'],err)
            if err>1e-10:fail.append(dict(plant=name,B=B,kind='paired_covariance',error=err))
    out=dict(full_tiny_covariance_checks=12,large_budget_submatrices=20,selected_coordinates=48,
             independent_quadratic_mean_contractions=4,paired_linear_covariance_checks=12,
             maximum_discrepancies=mx,failures=fail,ready_for_held_out_release=not fail,
             numerical_scope='Finite heads fully checked; independent250-lag sums agree to stated tolerances. This audit is numerical, not interval arithmetic.')
    (HERE/'population_moment_checks.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out),flush=True)
    if fail:raise AssertionError(fail[:3])

if __name__=='__main__':main()
