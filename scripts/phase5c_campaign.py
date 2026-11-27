"""Run one matched optimizer-seed pair at a time, on training seeds only.
This intentionally has no confirmation mode. Keep all outputs on a large local disk.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from optimization.scale_study import SearchDesign, OPTIMIZER_SEEDS
from scripts.phase5c_search import run

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--optimizer-seed',type=int,choices=OPTIMIZER_SEEDS,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--nodes',type=int,choices=(3,5,7),default=5)
    p.add_argument('--weight',type=float,default=1.)
    a=p.parse_args(); out=a.output.resolve()
    if a.workers<1 or (out.is_relative_to(ROOT) and not out.is_relative_to(ROOT/'runs')): p.error('use positive workers and runs/ or an external directory')
    run(SearchDesign(nodes=a.nodes,topology_weight=a.weight),out,a.workers,(a.optimizer_seed,))
if __name__=='__main__': main()
