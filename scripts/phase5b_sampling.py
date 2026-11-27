"""Diagnostic sampling checks on bounded fields; keep topology gate explicit."""
import numpy as np
from topology_analysis.scale_topology import scale_score

def sampling_checks(fields):
    fields=np.asarray(fields)
    if fields.ndim!=3 or len(fields)!=25 or not np.isfinite(fields).all() or fields.min()<-1e-12 or fields.max()>1+1e-12:
        raise ValueError('need 25 bounded concentration fields')
    times=np.linspace(0,1,25); thresholds=np.linspace(.1,.9,33)
    primary=[]; coarse_threshold=[]; coarse_observation=[]; four_connectivity=[]
    for i,c in enumerate(fields):
        score,curve=scale_score(c,thresholds,grid=256,sigma=1/28); primary.append(score)
        if i%2==0:
            coarse_threshold.append(float(np.trapezoid([r[3] for r in curve[::2]],thresholds[::2])/.8))
            coarse_observation.append(scale_score(c,thresholds[::2],grid=512,sigma=1/28)[0])
            four_connectivity.append(scale_score(c,thresholds[::2],grid=256,sigma=1/28,connectivity=1)[0])
    p=float(np.trapezoid(primary,times)); t=float(np.trapezoid(primary[::2],times[::2])); h=float(np.trapezoid(coarse_threshold,times[::2])); o=float(np.trapezoid(coarse_observation,times[::2])); f=float(np.trapezoid(four_connectivity,times[::2])); errors={'time_sampling':abs(p-t),'threshold_sampling':abs(t-h),'observation_grid':abs(h-o)}
    return dict(primary_25_33=p,primary_13_33=t,primary_13_17=h,observation512_13_17=o,four_connected_13_17=f,connectivity_difference=abs(h-f),errors=errors,passed={k:v<=.025 for k,v in errors.items()})
