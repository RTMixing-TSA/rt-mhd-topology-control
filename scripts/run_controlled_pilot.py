"""Run diagnostic Phase 4 pilot only; never overwrite legacy or archived outputs."""
import argparse, json, platform, sys
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
import numpy as np
import scipy
import pandas as pd
from optimization.controlled_study import ControlledStudy, StudyDesign, pareto_indices


def run(design,*,nodes=3,generations=1,popsize=2,random_seed=2026):
    study=ControlledStudy(design)
    arms=[study.optimize(a,nodes=nodes,generations=generations,popsize=popsize,random_seed=random_seed)
          for a in ('classical','topology_aware')]
    eligible=[{'arm':arm['arm'],'evaluation':i,'classical_score':r['classical_score'],
               'topology_score':r['topology_score'],'field_cost':design.budget}
              for arm in arms for i,r in enumerate(arm['history']) if r['status']=='evaluated' and r['feasible']]
    ids=pareto_indices([[r['classical_score'],r['topology_score'],r['field_cost']] for r in eligible]) if eligible else []
    for arm in arms:
        for split in ('train','holdout'):
            arm[split+'_comparisons']=study.comparisons(arm['best_feasible'],split) if arm['best_feasible'] else []
    paths=['optimization/controlled_study.py','scripts/run_controlled_pilot.py','solver_interface/mhd_solver.py',
           'topology_analysis/betti_compute.py','topology_analysis/digital.py','topology_analysis/mixing_metrics.py','topology_analysis/masking.py']
    return {'status':'diagnostic_pilot_not_production','design':asdict(design),
            'environment':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'pandas':pd.__version__,'platform':platform.platform()},
            'source_sha256':{p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
            'equal_search_evaluation_counts':arms[0]['nfev']==arms[1]['nfev'],
            'arms':arms,'training_candidate_pareto':[eligible[i] for i in ids],
            'unique_trajectories_including_references':len(study.cache)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True); p.add_argument('--grid',type=int,default=32)
    p.add_argument('--generations',type=int,default=1); p.add_argument('--nodes',type=int,default=3)
    p.add_argument('--popsize',type=int,default=2); p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--threshold-count',type=int,default=9); p.add_argument('--samples',type=int,default=7)
    p.add_argument('--atwoods',type=float,nargs='+',default=[.1])
    p.add_argument('--train-seeds',type=int,nargs='+',default=[42,43])
    p.add_argument('--holdout-seeds',type=int,nargs='+',default=[44,45])
    p.add_argument('--budget',type=float,default=.04); p.add_argument('--peak-cap',type=float,default=.75)
    p.add_argument('--topology-weight',type=float,default=1.)
    p.add_argument('--duration',type=float,default=1.)
    p.add_argument('--min-final-width-fraction',type=float,default=.5)
    p.add_argument('--max-final-width-fraction',type=float,default=1.1)
    p.add_argument('--max-width-normalized',type=float,default=.8)
    p.add_argument('--max-absolute-mixedness',type=float,default=.6)
    a=p.parse_args(); out=a.output.resolve()
    if any(out.is_relative_to(ROOT/f) for f in ('manuscript','figures','validation/phase2','validation/phase3')) or out.exists():
        p.error('refusing to overwrite existing/legacy output')
    d=replace(StudyDesign(),grid=(a.grid,a.grid+1),samples=a.samples,thresholds=tuple(map(float,np.linspace(.1,.9,a.threshold_count))),
              atwoods=tuple(a.atwoods),train_seeds=tuple(a.train_seeds),holdout_seeds=tuple(a.holdout_seeds),
              budget=a.budget,peak_cap=a.peak_cap,topology_weight=a.topology_weight,duration=a.duration,
              min_final_width_fraction=a.min_final_width_fraction,max_final_width_fraction=a.max_final_width_fraction,
              max_width_normalized=a.max_width_normalized,max_absolute_mixedness=a.max_absolute_mixedness)
    r=run(d,nodes=a.nodes,generations=a.generations,popsize=a.popsize,random_seed=a.seed)
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f: json.dump(r,f,indent=2,allow_nan=False); f.write('\n')
    print('Saved diagnostic pilot:',out)

if __name__=='__main__': main()
