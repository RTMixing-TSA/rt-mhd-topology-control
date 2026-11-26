"""Coarse numerical-stability screen over all 60 planned parameter combinations.
Not a convergence study or production result; preserves legacy results.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import itertools
import json
from pathlib import Path
import platform
import sys
import time
import numpy as np
import scipy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from solver_interface.mhd_solver import MHDSolver, MHDConfig


def screen(job):
    a,protocol,b,n,seed=job
    cfg=MHDConfig(resolution=(n,n+1),atwood_number=a,b_field_schedule=protocol,b_field_strength=b,seed=seed)
    s=MHDSolver(cfg); start=time.perf_counter(); rows=[]
    for t in (.3,.6,.9,1.):
        c=s.generate_density_field(t); d=s.get_state_diagnostics()
        if not np.isfinite(c).all() or not all(np.isfinite(x) for x in d.values()):
            raise FloatingPointError('nonfinite output')
        rows.append(dict(time=t,min_c=float(c.min()),max_c=float(c.max()),**d))
    return dict(config=asdict(cfg),rows=rows,seconds=time.perf_counter()-start)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--grid',type=int,default=32); p.add_argument('--workers',type=int,default=2); p.add_argument('--seed',type=int,default=42)
    args=p.parse_args()
    if args.grid<32 or args.workers<1: p.error('grid must be >=32 and workers positive')
    root=Path(__file__).resolve().parents[1]
    args.output=args.output.resolve()
    if any(args.output.is_relative_to(root/d) for d in ("figures","manuscript")): p.error("do not write validation into legacy result directories")
    if args.output.exists(): p.error("output already exists")
    jobs=list(itertools.product((.1,.25,.5),('static','delayed','pulse','ramp_hold_decay'),(0.,.25,.5,.75,1.),(args.grid,),(args.seed,)))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    results=[]; failures=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(screen,j):j for j in jobs}
        for f in as_completed(futures):
            try: results.append(f.result())
            except Exception as e: failures.append(dict(job=futures[f],error=repr(e)))
            print(f'{len(results)+len(failures)}/{len(jobs)} completed',flush=True)
    results.sort(key=lambda r:(r['config']['atwood_number'],r['config']['b_field_schedule'],r['config']['b_field_strength']))
    with args.output.open('x') as f:
        json.dump(dict(environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__),jobs=len(jobs),results=results,failures=failures),f,indent=2,allow_nan=False)
        f.write('\n')
    return int(bool(failures))

if __name__=='__main__':
    raise SystemExit(main())
