"""Training-only scale-aware search. No confirmatory evaluation or publication gate."""
from __future__ import annotations
import argparse, json, hashlib, platform, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
import numpy as np
import scipy
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from optimization.scale_study import SearchDesign, TRAIN_SEEDS, OPTIMIZER_SEEDS, sample_metrics, aggregate, differential_search
from optimization.controlled_study import Schedule, FACTORS, energy_matched
from solver_interface.mhd_solver import MHDConfig, MHDSolver

SOURCE_DIRS=('solver_interface','topology_analysis','optimization','scripts')
def hashes():
    return {str(p.relative_to(ROOT)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for folder in SOURCE_DIRS for p in sorted((ROOT/folder).glob('*.py'))}
def write(path, data):
    with path.open('x',encoding='utf-8') as f: json.dump(data,f,indent=2,allow_nan=False); f.write('\n')
def schedule_id(s): return hashlib.sha256(json.dumps(asdict(s),sort_keys=True,separators=(',',':')).encode()).hexdigest()
def config(d,s,seed):
    if seed not in d.seeds: raise ValueError('seed outside training design')
    return MHDConfig(resolution=(d.grid,d.grid+1),atwood_number=.1,seed=seed,b_field_strength=s.peak,b_field_schedule=s.kind,
                     custom_schedule_nodes=s.nodes if s.kind=='custom' else None,time_steps=40,t_end=1.,reynolds_number=1200.,peclet_number=1200.,magnetic_prandtl=1.)
def simulate(job):
    d,s,seed,root=job; start=time.monotonic(); cfg=config(d,s,seed)
    path=Path(root)/'trajectories'/schedule_id(s)/str(seed); path.mkdir(parents=True,exist_ok=False)
    times=np.linspace(0,1,d.samples)
    try:
        sol=MHDSolver(cfg); states=sol.run_simulation(save_times=times)
        fields=np.stack([states[float(t)] for t in times]); records=[sample_metrics(c,t,d) for t,c in zip(times,fields)]
        raw=path/'fields.npz'
        with raw.open('xb') as f: np.savez_compressed(f,times=times,fields=fields)
        row={'path':str(path.relative_to(root)).replace('\\','/'),'seed':seed,'config':asdict(cfg),'schedule':asdict(s),
             'raw_sha256':hashlib.sha256(raw.read_bytes()).hexdigest(),'samples':records,'seconds':time.monotonic()-start}
        write(path/'record.json',row); return s,seed,row
    except Exception as e:
        write(path/'failure.json',{'error':repr(e),'config':asdict(cfg)}); raise

class Evaluator:
    def __init__(self,d,out,pool): self.d=d; self.out=out; self.pool=pool; self.cache={}; self.rows={}; self.hits=0
    def __call__(self,schedules):
        d=self.d; ref=Schedule('static'); unique=list(dict.fromkeys([ref,*schedules])); jobs=[]
        for s in unique:
            for seed in d.seeds:
                if (s,seed) not in self.cache: jobs.append((d,s,seed,self.out))
                else: self.hits+=1
        for s,seed,row in self.pool.map(simulate,jobs): self.cache[s,seed]=row
        refs={seed:self.cache[ref,seed] for seed in d.seeds}
        for s in unique:
            if s not in self.rows: self.rows[s]=aggregate(s,{seed:self.cache[s,seed] for seed in d.seeds},refs,d)
        return {s:self.rows[s] for s in schedules}

def run(d,out,workers,optimizer_seeds):
    if workers<1 or not optimizer_seeds or len(set(optimizer_seeds))!=len(optimizer_seeds) or any(s not in OPTIMIZER_SEEDS for s in optimizer_seeds): raise ValueError('invalid execution settings')
    out.mkdir(parents=True,exist_ok=False); start=time.monotonic(); source=hashes()
    try: revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    except (OSError,subprocess.CalledProcessError): revision=None
    write(out/'manifest.json',{'status':'development_only','confirmation_gate':'closed','design':asdict(d),'optimizer_seeds':optimizer_seeds,'workers':workers,
         'environment':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__},'local_git_head':revision,'source_sha256':source})
    with ProcessPoolExecutor(max_workers=workers) as pool:
        ev=Evaluator(d,out,pool); base={'no_field':Schedule('static'),**{k:energy_matched(k,d.budget,1.) for k in FACTORS}}
        baseline=ev(list(base.values())); searches=[]
        for seed in optimizer_seeds:
            for arm in ('classical','topology_aware'):
                with (out/f'{arm}_{seed}.jsonl').open('x',encoding='utf-8') as f:
                    def log(r):
                        f.write(json.dumps(r,allow_nan=False)+'\n'); f.flush()
                    searches.append(differential_search(d,arm,seed,ev,log))
        result={'status':'development_only','confirmation_gate':'closed','baselines':{k:baseline[v] for k,v in base.items()},'searches':searches,
                'unique_trajectories':len(ev.cache),'cache_hits':ev.hits,'seconds':time.monotonic()-start,'trajectory_seconds':[r['seconds'] for r in ev.cache.values()]}
    if hashes()!=source: raise RuntimeError('source changed during run')
    write(out/'result.json',result)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--output',type=Path,required=True); p.add_argument('--profile',choices=('pilot','training'),default='pilot'); p.add_argument('--workers',type=int,default=2); p.add_argument('--nodes',type=int,choices=(3,5,7),default=5); p.add_argument('--weight',type=float,default=1.); a=p.parse_args()
    out=a.output.resolve()
    if out.is_relative_to(ROOT) and not out.is_relative_to(ROOT/'runs'): p.error('use runs/ or external directory')
    d=SearchDesign(grid=64,seeds=(42,43),nodes=a.nodes,population=5,generations=1,topology_weight=a.weight) if a.profile=='pilot' else SearchDesign(nodes=a.nodes,topology_weight=a.weight)
    run(d,out,a.workers,(2026,) if a.profile=='pilot' else OPTIMIZER_SEEDS)
if __name__=='__main__': main()
