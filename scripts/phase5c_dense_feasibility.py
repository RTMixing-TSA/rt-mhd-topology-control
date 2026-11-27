"""Check the mixing envelope at all 49 sampled times of frozen trajectories.
Do not substitute a 25-sample check for the dense one. No confirmation mode.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from scripts.phase5c_refine import verified_fields
from scripts.phase5c_search import write


def widths(fields):
    c=np.asarray(fields,dtype=float)
    if c.ndim!=3 or len(c)!=49 or min(c.shape[1:])<3 or not np.isfinite(c).all() or c.min()<-1e-12 or c.max()>1+1e-12:
        raise ValueError('require 49 bounded scalar fields')
    profile=c.mean(axis=2)
    w=np.trapezoid(4*profile*(1-profile),dx=1/(c.shape[1]-1),axis=1)
    m=np.trapezoid((4*c*(1-c)).mean(axis=2),dx=1/(c.shape[1]-1),axis=1)
    return w,m

def dense_check(fields,reference):
    w,m=widths(fields); wr,_=widths(reference)
    v={'width_peak':float(max(0,w.max()-.8)),'absolute_mixedness_peak':float(max(0,m.max()-.6)),
       'final_width_low':float(max(0,.5*wr[-1]-w[-1])),'final_width_high':float(max(0,w[-1]-1.1*wr[-1]))}
    return {'width_normalized':w.tolist(),'absolute_mixedness':m.tolist(),'reference_final_width':float(wr[-1]),
            'violations':v,'feasible':sum(v.values())<=1e-12}

def run(refinement,out):
    manifest=json.loads((refinement/'manifest.json').read_text()); r=json.loads((refinement/'result.json').read_text())
    if not manifest['full_diagnostics'] or r['confirmation_gate']!='closed': raise ValueError('need development refinement with 49 samples')
    n=r['grids'][-1]; rows=r['results'][str(n)]; sub=refinement/str(n)
    refs={x['seed']:verified_fields(sub,x,n,49) for x in rows['no_field']['cases']}
    result={}
    for name,arm in rows.items():
        result[name]=[{'seed':x['seed'],**dense_check(verified_fields(sub,x,n,49),refs[x['seed']])} for x in arm['cases']]
    write(out,{'status':'development_only','confirmation_gate':'closed','grid':n,'cases':result})

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--refinement',type=Path,required=True); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    out=a.output.resolve()
    if out.is_relative_to(ROOT) and not out.is_relative_to(ROOT/'runs'): p.error('use runs/ or external output path')
    run(a.refinement.resolve(),out)
if __name__=='__main__': main()
