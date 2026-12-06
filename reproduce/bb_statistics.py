from pathlib import Path
import json
import numpy as np
from scipy.stats import t
ROOT=Path(__file__).resolve().parents[1]/"data/bb"
def resource_inputs():
    prev=ROOT/"checkpoints.json"
    checks=json.loads(prev.read_text())
    return (json.loads((ROOT/"live_wires.json").read_text()),
            checks["prefix7"]/checks["shots"],checks["prefix8"]/checks["shots"])

def metrics(a,c,h,au,early):
    k=au["k"];C=h**k
    def mean(x):return np.mean(x,axis=0)
    def weighted(x):return mean(C[:,None]*x)
    s=weighted(a);ctrl=weighted(c)
    u,joint,uncal,*lanes=s;v,cjoint,craw,*cl=ctrl
    eps=np.mean(lanes)/u;baseline=np.mean(cl)/v
    result=dict(herald_single=mean(h),herald_all=mean(C),discard_cult=1-mean(C),accept=u,discard=1-u,
                conditional=u/mean(C),discard_escape=1-u/mean(C),control_accept=v,control_conditional=v/mean(C),
                mean_ppm=eps*1e6,control_ppm=baseline*1e6,delta_ppm=(eps-baseline)*1e6,
                raw_mean_ppm=uncal/u*1e6,raw_control_ppm=craw/v*1e6,joint_ppm=joint/u*1e6,
                worst_ppm=max(lanes)/u*1e6,expected_states=k*u)
    for j,(s1,s0) in enumerate(zip(lanes,cl)):
        result[f"lane{j}_ppm"]=s1/u*1e6
        result[f"lane{j}_delta_ppm"]=(s1/u-s0/v)*1e6
    # Fixed, executable reservations. No early stop within a source attempt;
    # release resources immediately after the source-herald decision.
    width=au["receiver_qubits"];setup=au["initial_setup_ticks"]
    ticks=au["ticks"];cult=39
    prefix=15*k*cult+(width-7*k)*(setup+early)
    cost=prefix+mean(C)*(ticks-setup-early)*width
    result["qubit_ticks_per_T"]=cost/(k*u)
    live,p25,p32=resource_inputs()
    code=au["name"]+"_"+str(au["rounds"])+"_"+''.join(map(str,au["order"]))
    layers=live[code]
    pre=setup+early
    early_source=15*k*(25+7*p25**k+7*p32**k)
    active=early_source+p32**k*sum(w-7*k for w in layers[:pre])+mean(C)*sum(layers[pre:])
    result["active_qubit_ticks_per_T"]=active/(k*u)
    result["peak_reserved"]=15*k+width-7*k
    return result

def row(a,c,h,au,early):
    full=metrics(a,c,h,au,early)
    n=len(h)
    minus=[metrics(np.delete(a,i,0),np.delete(c,i,0),np.delete(h,i),au,early) for i in range(n)]
    se={key:np.std([m[key] for m in minus],ddof=0)*np.sqrt(n-1) for key in full}
    ci=t.ppf(.975,n-1);u=t.ppf(.95,n-1)
    return dict(values=full,se=se,intervals={k:[v-ci*se[k],v+ci*se[k]] for k,v in full.items()},
                upper95={k:v+u*se[k] for k,v in full.items()},shards=n)
