"""Complete correlated Stim error signatures."""
import numpy as np
import stim

def dem_rows(dem):
    for inst in dem.flattened():
        if inst.type!="error":continue
        s=l=0
        for target in inst.targets_copy():
            if target.is_relative_detector_id():s^=1<<target.val
            elif target.is_logical_observable_id():l^=1<<target.val
            else:raise ValueError("Expected complete correlated mechanism")
        yield s,l,inst.args_copy()[0]
def single_events(c):
    probe=stim.Circuit()
    base=.99999
    deg={'M':1,'MX':1,'Z_ERROR':1,'X_ERROR':1,'DEPOLARIZE1':3,'DEPOLARIZE2':15}
    for op in c:
        if op.name in deg and op.gate_args_copy():
            n=deg[op.name];w=15//n
            prob=n/(n+1)*(-np.expm1(w*(n+1)/2*np.log(base)))
            probe.append(op.name,op.targets_copy(),prob)
        else:probe.append(op)
    for s,l,p in dem_rows(probe.detector_error_model()):
        w=np.log1p(-2*p)/np.log(base)
        assert abs(w-round(w))<1e-5
        yield s,l,round(w)
