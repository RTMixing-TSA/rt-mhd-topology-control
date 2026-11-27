"""Phase 5 exploratory resolution gate; not a production optimization run."""
import argparse,io,json,platform,sys
from dataclasses import asdict
from pathlib import Path
from hashlib import sha256
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
import numpy as np
import scipy
from solver_interface.mhd_solver import MHDConfig,MHDSolver
from optimization.controlled_study import energy_matched,topology_score
from topology_analysis.scale_topology import scale_score,observation_field
from topology_analysis.mixing_metrics import compute_mixing_metrics

GRIDS=(64,128,256)
SEEDS=(42,43)  # already used in Phase 4: development only, not independent confirmation
NAMES=('no_field','static','ramp_hold_decay')
THRESHOLDS=np.linspace(.1,.9,33)
SIGMA=1/28
# Provisional engineering tolerances, not established physical uncertainty limits.
GATES={'field_rms':.03,'width_normalized':.02,'topology_grid':.05,
       'time_sampling':.025,'threshold_sampling':.025,'observation_grid':.025}

def digest(p): return sha256(p.read_bytes()).hexdigest()

def config(n,seed,name):
    sch=energy_matched(name,.04,1) if name!='no_field' else None
    return MHDConfig(resolution=(n,n+1),atwood_number=.1,seed=seed,
                     b_field_strength=sch.peak if sch else 0,
                     b_field_schedule=sch.kind if sch else 'static',time_steps=40)

def trajectory(n,seed,name,raw):
    p=raw/f'{name}_{seed}_{n}.npz'
    t=np.linspace(0,1,25)
    cfg=config(n,seed,name)
    if not p.exists():
        f=MHDSolver(cfg).run_simulation(t)
        with p.open('xb') as handle:
            np.savez_compressed(handle,times=t,fields=np.stack([f[float(x)] for x in t]))
    content=p.read_bytes()
    with np.load(io.BytesIO(content),allow_pickle=False) as d: times=d['times']; fields=d['fields']
    raw_hash=sha256(content).hexdigest()
    if not np.array_equal(times,t) or fields.shape!=(25,n+1,n) or not np.isfinite(fields).all() or fields.min()<-1e-12 or fields.max()>1+1e-12:
        raise ValueError('invalid raw trajectory '+str(p))
    # Independently verify the exact initialized field in each raw trajectory.
    if not np.array_equal(fields[0],MHDSolver(cfg).rho): raise ValueError('initial field mismatch '+str(p))
    return raw_hash,t,fields,cfg

def analyze(job):
    n,seed,name,raw=job
    raw_hash,t,fields,cfg=trajectory(n,seed,name,raw)
    samples=[]
    for i,c in enumerate(fields):
        score,curve=scale_score(c,THRESHOLDS,grid=256,sigma=SIGMA)
        row={'time':float(t[i]),'primary':score,'curve':curve,
             'width_normalized':compute_mixing_metrics(c,periodic_x=True)['mixing_width']/3}
        if i%2==0:
            row['threshold_17']=float(np.trapezoid([a[3] for a in curve[::2]],THRESHOLDS[::2])/.8)
            row['native_unfiltered']=topology_score(c,THRESHOLDS[::2])[0]
            row['unfiltered_common']=scale_score(c,THRESHOLDS[::2],grid=256,sigma=0)[0]
            row['double_scale']=scale_score(c,THRESHOLDS[::2],grid=256,sigma=2*SIGMA)[0]
            if n>=128: row['obs_512']=scale_score(c,THRESHOLDS[::2],grid=512,sigma=SIGMA)[0]
        samples.append(row)
    def mean(k):
        rows=[x for x in samples if k in x]
        return float(np.trapezoid([x[k] for x in rows],[x['time'] for x in rows])) if rows else None
    mean13=float(np.trapezoid([x['primary'] for x in samples[::2]],t[::2]))
    return {'name':name,'seed':seed,'grid':n,'config':asdict(cfg),'raw_sha256':raw_hash,'samples':samples,
            'primary':mean('primary'),'time_13':mean13,'threshold_17_time_13':mean('threshold_17'),
            'native_unfiltered':mean('native_unfiltered'),'unfiltered_common':mean('unfiltered_common'),
            'double_scale':mean('double_scale'),'obs_512':mean('obs_512'),
            'width_final':samples[-1]['width_normalized']}

def compare(rows,raw):
    # Fail closed if a raw trajectory has been replaced since its analysis.
    for r in rows:
        p=raw/f"{r['name']}_{r['seed']}_{r['grid']}.npz"
        if digest(p)!=r['raw_sha256']:
            raise ValueError('raw trajectory changed during analysis: '+str(p))
    indexed={(r['grid'],r['seed'],r['name']):r for r in rows}; result=[]
    for seed in SEEDS:
        for name in NAMES:
            for a,b in zip(GRIDS[:-1],GRIDS[1:]):
                if (a,seed,name) not in indexed or (b,seed,name) not in indexed: continue
                x,y=indexed[a,seed,name],indexed[b,seed,name]
                with np.load(raw/f'{name}_{seed}_{a}.npz') as aa,np.load(raw/f'{name}_{seed}_{b}.npz') as bb:
                    diff=aa['fields']-bb['fields'][:,::b//a,::b//a]
                rms=np.sqrt(np.mean(diff**2,axis=(1,2)))
                errors={'field_rms':float(max(rms)), 'width_normalized':abs(x['width_final']-y['width_final']),
                        'topology_grid':abs(x['primary']-y['primary']),
                        'time_sampling':abs(y['primary']-y['time_13']),
                        'threshold_sampling':abs(y['time_13']-y['threshold_17_time_13']),
                        'observation_grid':abs(y['obs_512']-y['threshold_17_time_13']) if y['obs_512'] is not None else None}
                result.append({'seed':seed,'name':name,'coarse':a,'fine':b,'errors':errors,
                               'final_field_rms':float(rms[-1]),'passed':{k:v is not None and v<=GATES[k] for k,v in errors.items()}})
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--raw',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--workers',type=int,default=2)
    args=p.parse_args(); raw=args.raw.resolve(); out=args.output.resolve()
    if out.exists() or any(out.is_relative_to(ROOT/f) or raw.is_relative_to(ROOT/f) for f in ('manuscript','figures','validation/phase2','validation/phase3','validation/phase4')): p.error('refusing existing/legacy output')
    raw.mkdir(parents=True,exist_ok=True); out.parent.mkdir(parents=True,exist_ok=True)
    jobs=[(n,s,k,raw) for n in GRIDS for s in SEEDS for k in NAMES]
    with ProcessPoolExecutor(max_workers=args.workers) as pool: rows=list(pool.map(analyze,jobs))
    comparisons=compare(rows,raw)
    report={'status':'development_resolution_diagnostic_not_production','production_gate':'closed',
            'gate_tolerances':GATES,'sigma':SIGMA,'thresholds':THRESHOLDS.tolist(),'observation_grid':256,
            'notes':'raw input files if present are reused; initial state checked and raw digests verified before comparison; rerun with empty raw directory for independent regeneration',
            'environment':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__},
            'source_sha256':{f:digest(ROOT/f) for f in ('solver_interface/mhd_solver.py','topology_analysis/scale_topology.py','topology_analysis/digital.py','topology_analysis/mixing_metrics.py','optimization/controlled_study.py','scripts/validate_scale_topology.py')},
            'rows':rows,'comparisons':comparisons}
    with out.open('x') as f: json.dump(report,f,indent=2,allow_nan=False); f.write('\n')
    print('Saved',out)

if __name__=='__main__': main()
