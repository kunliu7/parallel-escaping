from pathlib import Path
from functools import lru_cache
import json
import numpy as np
from scipy.stats import t
DATA=Path(__file__).resolve().parents[2]/"data/gross8"
class Coordinates:
    def __init__(self,sectors):
        self.basis={}
        for tag in (int(v)>>16 for v in sectors.flat):
            remainder,coeff=self.reduce(tag)
            if remainder:
                self.basis[remainder.bit_length()-1]=(remainder,1<<len(self.basis))
        self.rank=len(self.basis)
    def reduce(self,tag):
        coeff=0
        for i in sorted(self.basis,reverse=True):
            if tag>>i&1:
                value,bit=self.basis[i];tag^=value;coeff^=bit
        return tag,coeff
    def remap(self,tag):
        rem,coeff=self.reduce(tag&((1<<31)-1))
        # Time checks first, then the residual first-round vetoes.
        free=[i for i in range(31) if i not in self.basis]
        rem=sum(((rem>>b)&1)<<j for j,b in enumerate(free))
        return (tag>>31)|(rem<<144),coeff

def hadamard(vec):
    out=np.ascontiguousarray(vec,dtype=np.float64).copy()
    width=1
    while width<len(out):
        grid=out.reshape(-1,2*width)
        left=grid[:,:width].copy()
        grid[:,:width]+=grid[:,width:]
        grid[:,width:]=left-grid[:,width:]
        width*=2
    return out

def convolve(prob,risk,coords,sectors):
    u=1-risk[0]-risk[1];v=risk[1]-risk[0]
    n=1<<coords.rank
    enc=np.array([[coords.reduce(int(s)>>16)[1] for s in row] for row in sectors])
    def factor(j,weights):
        return hadamard(np.bincount(enc[j],weights=weights,minlength=n))
    mass=hadamard(np.prod([factor(j,prob) for j in range(8)],axis=0))/n
    assert abs(mass.sum()-1)<2e-13 and mass.min()>-2e-15
    mass=np.maximum(mass,0)
    payload=np.empty((n,33))
    payload[:,0]=mass
    for lane in range(8):
        scores=[]
        for t,weights in enumerate((u,v)):
            prod=np.ones(n)
            for j in range(8):
                x=(sectors[j]>>lane)&1;z=(sectors[j]>>(8+lane))&1
                sign=1.-2.*(z^(x if t else 0))
                prod*=factor(j,prob*sign*(weights if j==lane else 1))
            scores.append(hadamard(prod)/n)
        for x in (0,1):
            for z in (0,1):
                loss=.5*(mass-(-1)**z*(scores[0]+(-1)**x*scores[1]))
                assert loss.min()>-2e-15 and (loss-mass).max()<2e-15
                payload[:,1+4*lane+x+2*z]=np.clip(loss,0,mass)
    return payload
@lru_cache(maxsize=1)
def maps():
    src=np.load(DATA/'sectors.npy');basis=Coordinates(src);n=1<<basis.rank
    atlas=np.zeros((8,n),dtype=np.uint8);shift=np.zeros((8,17),dtype=np.uint8)
    freq=np.arange(n,dtype=np.uint32)
    table=np.zeros(n,dtype=np.uint8)
    for j in range(1,n):table[j]=table[j>>1]^(j&1)
    for k in range(8):
        for bit in range(6):
            tag=int(src[k,1<<bit]);index=basis.reduce(tag>>16)[1]
            atlas[k]|=table[freq&index]<<bit
            for j in range(8):
                x=(tag>>j)&1;z=tag>>(8+j)&1
                shift[k,2*j+1]|=z<<bit
                shift[k,2*j+2]|=(z^x)<<bit
    return atlas,shift

def features(law):
    p,r,*_=law
    return np.array([hadamard(p),hadamard(p*(1-r[0]-r[1])),hadamard(p*(r[1]-r[0]))])

class FourierResponse:
    def __init__(self,keys=None,W=None):
        self.maps,self.shift=maps();n=self.maps.shape[1]
        self.B=np.ones((17,n))/n
        if keys is None:return # ideal, identity Gross escape
        emit=np.zeros(n)
        emit[keys]=W[:,0];self.B[0]=hadamard(emit)/n
        for j in range(8):
            mat=W[:,1+j*4:5+j*4]
            for u,sign in enumerate(([1,1,-1,-1],[1,-1,-1,1])):
                emit[keys]=mat@sign;self.B[1+2*j+u]=hadamard(emit)/n

    def tags(self,k,component):
        return self.maps[k]^self.shift[k,component]

    def row(self,k,component):
        return 1+(component-1)%2 if component and (component-1)//2==k else 0

    def initial(self,options,ids):
        state=self.B.copy()
        for k,i in enumerate(ids):
            for c in range(17):state[c]*=options[i,self.row(k,c),self.tags(k,c)]
        return state

    def quantities(self,state,heralds):
        value=state.sum(axis=1);a=value[0]
        q=.5*(a-value[1:].reshape(8,2).sum(axis=1))
        return dict(accept=float(a),fresh=float(a*np.prod(heralds)),loss=float(q.mean()/a),lanes=(q/a).tolist())

    def evaluate(self,laws):
        return self.quantities(self.initial(np.array(list(map(features,laws))),list(range(8))),[v[2] for v in laws])

def compose(law,K,proj,checks):
    p,r,h,missing,_=law
    delta=np.bitwise_xor.outer(np.arange(64),np.arange(64))
    mass=p[:,None,None]*K[proj[:,None],delta]
    mean=mass.sum(axis=(0,2))
    bad=np.zeros((2,64))
    for k in range(2):
        for l in range(4):
            e=r[k^(l&1)]
            bad[k]+=(1-e if l&2 else e)@mass[:,:,l]
    keep=mean.sum()
    risk=np.divide(bad,mean[None,:],out=np.ones((2,64))*.5,where=mean[None,:]>0)
    assert not missing.any() and keep<=1+1e-12 and np.all((risk>=-1e-13)&(risk<=1+1e-13))
    return mean/keep,np.clip(risk,0,1),h*keep,np.zeros((2,64),bool),checks
def estimate(v, influence):
    n=len(influence)
    half=t.ppf(.975,n-1)*np.std(influence,axis=0,ddof=1)/np.sqrt(n)
    return dict(estimate=np.asarray(v).tolist(),ci95=np.array([v-half,v+half]).T.tolist())

def ratio(a,b):
    a=np.asarray(a);b=np.asarray(b)
    if a.ndim>b.ndim: b=b[:,None]
    v=a.mean(axis=0)/b.mean(axis=0)
    return v,(a-b*v)/b.mean(axis=0)

def basic(x):
    x=np.array(x);return estimate(x.mean(axis=0),x-x.mean(axis=0))


def source(cohort):
    counts = [json.loads((DATA / "sources" / f"{cohort:02}_{ax}.json").read_text()) for ax in ("minus","plus")]
    hist = np.array([r["hist"] for r in counts])
    totals = hist.sum(axis=2)
    p = totals.sum(axis=0)/totals.sum()
    risks = np.divide(hist[:,:,1], totals, out=np.full(totals.shape,.5), where=totals>0)
    herald = sum(r["passed"] for r in counts)/sum(r["shots"] for r in counts)
    return p, risks, herald, (totals == 0) & (p > 0), []


def endpoint(cohort, keys, weights, shots):
    law = source(cohort)
    verified = []
    for j in range(8):
        with np.load(DATA/f"verifier{j}.npz") as fixed:
            verified.append(compose(law, fixed["K"], fixed["proj"], []))
    return FourierResponse(keys, weights/shots).evaluate(verified)
