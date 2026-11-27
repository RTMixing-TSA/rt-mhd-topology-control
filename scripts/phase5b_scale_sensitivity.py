"""Fixed observation-scale sensitivity on authenticated Phase 5 trajectories.
All scales use identical 13 times and 17 thresholds. No scale selection.
"""
from pathlib import Path
import sys,argparse,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from scripts.phase5b_verify import load_phase5,write_json,digest
from topology_analysis.scale_topology import scale_score
SCALES=(0.,1/56,1/28,float(np.sqrt(2/1200)),2/28)
THRESHOLDS=np.linspace(.1,.9,17)

def one(job):
    raw,seed,case=job
    row,fields=load_phase5(raw,ROOT/'validation/phase5/resolution_screen.json',256,seed,case)
    times=np.linspace(0,1,25)[::2]; scores=[]
    for sigma in SCALES:
        samples=[scale_score(c,THRESHOLDS,grid=256,sigma=sigma)[0] for c in fields[::2]]
        scores.append(dict(sigma=sigma,score=float(np.trapezoid(samples,times)),samples=samples))
    return dict(seed=seed,case=case,raw_sha256=row['raw_sha256'],scores=scores)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--raw',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--workers',type=int,default=2); a=p.parse_args()
    out=a.output.resolve()
    if out.exists() or (out.is_relative_to(ROOT) and not out.is_relative_to(ROOT/'runs')): p.error('use new output in runs/ or outside checkout')
    jobs=[(a.raw.resolve(),seed,case) for seed in (42,43) for case in ('no_field','static','ramp_hold_decay')]
    with ProcessPoolExecutor(max_workers=a.workers) as pool: rows=list(pool.map(one,jobs))
    out.parent.mkdir(parents=True,exist_ok=True)
    write_json(out,dict(status='development_only',scales=SCALES,thresholds=THRESHOLDS.tolist(),times=np.linspace(0,1,25)[::2].tolist(),source_sha256={f:digest((ROOT/f).read_bytes()) for f in ('scripts/phase5b_scale_sensitivity.py','scripts/phase5b_verify.py','topology_analysis/scale_topology.py','topology_analysis/digital.py')},rows=rows))
if __name__=='__main__': main()
