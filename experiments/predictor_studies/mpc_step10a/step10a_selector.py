"""Input-output confidence sets and verified continuous-box cost comparison.

Selector functions accept observed sufficient statistics and a fitted plan only.
The structural family is z+=a*z+u+w, y+=c*z+e, 0<a<1,c>0.
No simulator, true plant, population predictor, or true cost is imported here.
"""
import numpy as np
from scipy.stats import t, chi2
from scipy.linalg import solve_discrete_lyapunov

def down(x): return np.nextafter(np.asarray(x,dtype=float),-np.inf)
def up(x): return np.nextafter(np.asarray(x,dtype=float),np.inf)

def rounded_sum_bounds(lo,hi,axis):
    # A sum of k floating-point inputs uses at most k-1 rounded additions.
    # gamma_(k-1) bounds either sequential or pairwise summation. The second
    # division also encloses roundoff in the computed sum of absolute values.
    k=lo.shape[axis];eps=2.**-53;g=float(up((k-1)*eps/down(1-(k-1)*eps)))
    el=up(g*up(np.sum(abs(lo),axis=axis)/down(1-g)))
    eh=up(g*up(np.sum(abs(hi),axis=axis)/down(1-g)))
    return down(np.sum(lo,axis=axis)-el),up(np.sum(hi,axis=axis)+eh)

class I:
    """Closed intervals with outward rounding at each elementary operation."""
    def __init__(self,lo,hi=None):
        self.lo=np.asarray(lo,dtype=float);self.hi=np.asarray(lo if hi is None else hi,dtype=float)
        if np.any(self.lo>self.hi):raise ValueError('empty interval')
    @staticmethod
    def cast(x):return x if isinstance(x,I) else I(x)
    def __add__(self,b):
        b=I.cast(b);return I(down(self.lo+b.lo),up(self.hi+b.hi))
    __radd__=__add__
    def __neg__(self):return I(-self.hi,-self.lo)
    def __sub__(self,b):return self+-I.cast(b)
    def __rsub__(self,b):return I.cast(b)+-self
    def __mul__(self,b):
        b=I.cast(b);v=np.stack(np.broadcast_arrays(self.lo*b.lo,self.lo*b.hi,self.hi*b.lo,self.hi*b.hi))
        return I(down(np.min(v,axis=0)),up(np.max(v,axis=0)))
    __rmul__=__mul__
    def __truediv__(self,b):
        b=I.cast(b)
        if np.any((b.lo<=0)&(b.hi>=0)):raise ValueError('division through zero')
        return self*I(down(1/b.hi),up(1/b.lo))
    def __matmul__(self,b):
        b=I.cast(b);assert self.lo.ndim==b.lo.ndim==2
        product=I(self.lo[:,:,None],self.hi[:,:,None])*I(b.lo[None,:,:],b.hi[None,:,:])
        lo,hi=rounded_sum_bounds(product.lo,product.hi,1)
        return I(lo,hi)
    def __getitem__(self,k):return I(self.lo[k],self.hi[k])
    @property
    def T(self):return I(self.lo.T,self.hi.T)
    @property
    def mid(self):return self.lo+(self.hi-self.lo)/2
    def reshape(self,*args):return I(self.lo.reshape(*args),self.hi.reshape(*args))
    def sum(self):
        return I(*rounded_sum_bounds(self.lo.ravel(),self.hi.ravel(),0))
    def bounds(self):return [float(self.lo),float(self.hi)]

def intersect(a,b):
    lo=np.maximum(a.lo,b.lo);hi=np.minimum(a.hi,b.hi)
    if np.any(lo>hi):raise ArithmeticError('inconsistent verified bounds')
    return I(lo,hi)

def kron(a,b):
    aa=I(a.lo[:,None,:,None],a.hi[:,None,:,None]);bb=I(b.lo[None,:,None,:],b.hi[None,:,None,:])
    return (aa*bb).reshape(a.lo.shape[0]*b.lo.shape[0],a.lo.shape[1]*b.lo.shape[1])

def pd3(a):
    """Sylvester criterion, evaluated with outward rounding."""
    d2=a[0,0]*a[1,1]-a[0,1]*a[1,0]
    d3=a[0,0]*(a[1,1]*a[2,2]-a[1,2]*a[2,1])-a[0,1]*(a[1,0]*a[2,2]-a[1,2]*a[2,0])+a[0,2]*(a[1,0]*a[2,1]-a[1,1]*a[2,0])
    return bool(a.lo[0,0]>0 and d2.lo>0 and d3.lo>0)

def confidence_box(scatter,n,delta=.05):
    """Columns are [u_t,y_(t+2),y_(t+3)]; scatter is their raw X.T@X.

    Two Student-t intervals use delta/4 each. Three chi-square variance
    intervals use delta/6 each. Independence between these five intervals
    is neither assumed nor needed.
    """
    S=np.asarray(scatter,dtype=float);nu=n-1
    if n<=2 or S.shape!=(3,3) or S[0,0]<=0:raise ValueError('invalid sufficient statistics')
    bc=S[0,1:]/S[0,0];res=np.diag(S)[1:]-S[0,1:]**2/S[0,0]
    if np.any(res<=0):return dict(available=False,reason='nonpositive residual variance')
    tc=t.ppf(1-delta/8,nu);hw=tc*np.sqrt(res/nu/S[0,0])
    # Quantiles are numerical special-function evaluations; the statistical
    # theorem uses their exact mathematical definitions.
    c=I(down(bc[0]-hw[0]),up(bc[0]+hw[0]));d=I(down(bc[1]-hw[1]),up(bc[1]+hw[1]))
    def var_ci(v):
        ss=float(v@S@v)
        return I(down(ss/chi2.ppf(1-delta/12,n)),up(ss/chi2.ppf(delta/12,n)))
    g0=var_ci(np.array([0.,1.,0.]));vp=var_ci(np.array([0.,1.,1.]));vm=var_ci(np.array([0.,1.,-1.]));g1=(vp-vm)/4
    if c.lo<=0:return dict(available=False,reason='input-output scale includes zero',base=[c.bounds(),d.bounds(),g0.bounds(),g1.bounds()])
    a=d/c
    if a.lo<=0 or a.hi>=1:return dict(available=False,reason='persistence interval not inside (0,1)',base=[c.bounds(),d.bounds(),g0.bounds(),g1.bounds()])
    return dict(available=True,box=[a.bounds(),c.bounds(),g0.bounds(),g1.bounds()],base=[c.bounds(),d.bounds(),g0.bounds(),g1.bounds()],n=n,delta=delta)

def lifted(a,c,F,h):
    """State is [c*z_t,y_t,u_(t-1)]. Unit process/observation noises."""
    a,c=I.cast(a),I.cast(c);Al=np.zeros((3,3));Ah=Al.copy();Al[0,0]=a.lo;Ah[0,0]=a.hi;Al[1,0]=Ah[1,0]=1
    A=I(Al,Ah);B=I(np.array([[float(c.lo)],[0.],[1.]]),np.array([[float(c.hi)],[0.],[1.]]))
    M=I(np.eye(3));Ns=[I(np.zeros((3,3))),I(np.zeros((3,3)))];Q=I(np.zeros((3,3)));ks=[I(0.),I(0.)];O=I([[0.,1.,0.]])
    noises=[I(np.diag([1.,0.,0.])),I(np.diag([0.,1.,0.]))]
    for j in range(h):
        K=I([[0.,F[j,0],0. if F.shape[1]==1 else F[j,1]]]);D=O@M
        Q=Q+D.T@D+K.T@K
        for k in range(2):ks[k]=ks[k]+(O@Ns[k]@O.T)[0,0]
        M=A@M+B@K
        Ns=[A@N@A.T+nn for N,nn in zip(Ns,noises)]
    return M,Ns,Q/h,[x/h for x in ks]

def unit_cost_enclosures(a,c,F,h):
    M,Ns,Q,ks=lifted(a,c,F,h);M0=M.mid
    try:
        if max(abs(np.linalg.eigvals(M0)))>=1:return None
        P=solve_discrete_lyapunov(M0.T,np.eye(3));P=(P+P.T)/2
        if not pd3(I(P)):return None
        H=I(P)-M.T@I(P)@M
        for j in range(3):
            off=I(0.)
            for k in range(3):
                if j!=k:off=off+max(abs(H.lo[j,k]),abs(H.hi[j,k]))
            if H.lo[j,j]<=off.hi:return None
        A=I(np.eye(9))-kron(M,M);R=np.linalg.inv(A.mid);E=I(np.eye(9))-I(R)@A
        Eabs=np.maximum(abs(E.lo),abs(E.hi));rows=(I(Eabs)@I(np.ones((9,1)))).hi[:,0];con=float(max(rows))
        if con>=1:return None
        vals=[]
        for N,kap in zip(Ns,ks):
            b=N.reshape(9,1);x0=np.linalg.solve(A.mid,b.mid);res=I(R)@(b-A@I(x0));rr=np.maximum(abs(res.lo),abs(res.hi))
            radius=float(up(max(rr[:,0])/down(1-con)));rad=np.full((9,1),radius)
            for _ in range(3):rad=np.minimum(rad,(I(rr)+I(Eabs)@I(rad)).hi)
            X=I(down(x0-rad),up(x0+rad)).reshape(3,3)
            cost=(Q*X.T).sum()+kap
            vals.append(I(max(0.,float(cost.lo)),max(0.,float(cost.hi))))
        return vals
    except (np.linalg.LinAlgError,ValueError,FloatingPointError):return None

def leaf_enclosure(box,F):
    a,c,g0,g1=[I(*x) for x in box]
    one,two=unit_cost_enclosures(a,c,F,1),unit_cost_enclosures(a,c,F,2)
    if one is None or two is None:return dict(gate=False,gap=[-np.inf,np.inf],costs=None)
    sigma=g1*(I(1.)/a-a)-c*c
    r=g0-g1/a
    if sigma.hi<0 or r.hi<0:return dict(gate=True,empty=True,gap=None,costs=None)
    sigma=I(max(0.,float(sigma.lo)),sigma.hi);r=I(max(0.,float(r.lo)),r.hi)
    dc=[two[j]-one[j] for j in range(2)]
    gap=intersect(dc[0]*sigma+dc[1]*r,dc[1]*g0+((I(1.)-a*a)*dc[0]-dc[1])*g1/a-dc[0]*c*c)
    costs=[]
    for u in [one,two]:
        z=intersect(u[0]*sigma+u[1]*r,u[1]*g0+((I(1.)-a*a)*u[0]-u[1])*g1/a-u[0]*c*c)
        costs.append(I(max(0.,float(z.lo)),max(0.,float(z.hi))))
    gap=intersect(gap,costs[1]-costs[0])
    return dict(gate=True,empty=False,gap=gap.bounds(),costs=[x.bounds() for x in costs])

def select(F,scatter,n,delta=.05,max_leaves=16):
    """0=undetermined, 1=shorter, 2=longer; all candidates stay fixed."""
    conf=confidence_box(scatter,n,delta)
    if not conf['available']:return dict(choice=0,gate=False,confidence=conf,reason=conf['reason'],evaluations=0)
    boxes=[np.array(conf['box'])];vals=[leaf_enclosure(boxes[0],F)];evaluations=1
    while True:
        active=[v for v in vals if not v.get('empty',False)]
        gate=bool(active) and all(v['gate'] for v in active)
        lo=min([v['gap'][0] for v in active],default=-np.inf);hi=max([v['gap'][1] for v in active],default=np.inf)
        choice=2 if gate and hi<0 else (1 if gate and lo>0 else 0)
        if choice or len(boxes)>=max_leaves or not active:break
        # Refine the least informative nonempty leaf in a/c only. The noise
        # moments remain jointly covered by their original confidence box.
        scores=[-np.inf if v.get('empty',False) else (np.inf if not v['gate'] else v['gap'][1]-v['gap'][0]) for v in vals]
        j=int(np.argmax(scores));b=boxes.pop(j);vals.pop(j)
        widths=(b[:2,1]-b[:2,0])/np.maximum(abs(b[:2].mean(axis=1)),1e-12);axis=int(np.argmax(widths));mid=float(b[axis].mean())
        left,right=b.copy(),b.copy();left[axis,1]=mid;right[axis,0]=mid
        for bb in [left,right]:boxes.append(bb);vals.append(leaf_enclosure(bb,F));evaluations+=1
    costs=None
    if gate:costs=[[min(v['costs'][j][0] for v in active),max(v['costs'][j][1] for v in active)] for j in range(2)]
    return dict(choice=choice,gate=gate,confidence=conf,gap=[lo,hi],costs=costs,evaluations=evaluations,leaves=len(boxes),reason='certified' if choice else 'undetermined')

def point_costs(a,c,g0,g1,F):
    sigma=g1*(1/a-a)-c*c;r=g0-g1/a
    out=[]
    for h in [1,2]:
        M,Ns,Q,ks=lifted(a,c,F,h);M=M.mid;rho=float(max(abs(np.linalg.eigvals(M))))
        if rho>=1:out.append(dict(stable=False,rho=rho,J=None));continue
        N=sigma*Ns[0].mid+r*Ns[1].mid;kap=sigma*ks[0].mid+r*ks[1].mid
        X=solve_discrete_lyapunov(M,N);out.append(dict(stable=True,rho=rho,J=float(np.trace(Q.mid@X)+kap)))
    return out

def point_choice(F,S,n):
    c=S[0,1]/S[0,0];d=S[0,2]/S[0,0]
    if c<=0:return 0
    a=d/c;g0=S[1,1]/n;g1=S[1,2]/n
    if not 0<a<1 or g1*(1/a-a)-c*c<0 or g0-g1/a<0:return 0
    v=point_costs(a,c,g0,g1,F)
    if not all(x['stable'] for x in v):return 0
    return 2 if v[1]['J']<v[0]['J'] else 1
