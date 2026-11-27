"""Physical-budget checks of a named frozen refinement trajectory (development only).
Runs at the stored physical settings and exact sample times, with no optimization.
"""
from __future__ import annotations
import argparse, hashlib, json, sys, time
from pathlib import Path
from dataclasses import asdict
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from scripts.validate_nonlinear import AuditedSolver,snapshot
from scripts.phase5c_search import hashes,write
from scripts.phase5c_refine import verified_fields
from optimization.scale_study import TRAIN_SEEDS
from solver_interface.mhd_solver import MHDConfig

BUDGET_NAMES=('advective_mass','diffusive_mass','gross_advective_mass','viscous_work','resistive_work','scalar_potential_work')

def budget_rows(s,times):
    records=[]; fields=[]
    for t in times:
        s.advance(float(t)); r=snapshot(s); r.update(zip(BUDGET_NAMES,s.budget.tolist()))
        r0=records[0] if records else r
        r['mass_residual']=r['mass']-r0['mass']-r['advective_mass']-r['diffusive_mass']
        r['energy_residual']=sum(r[k]-r0[k] for k in ('kinetic','induced_magnetic','potential'))-sum(r[k] for k in ('viscous_work','resistive_work','scalar_potential_work'))
        fields.append(s.rho.copy()); records.append(r)
    return records,np.stack(fields)

def run(refinement,name,seed,n,out):
    if seed not in TRAIN_SEEDS: raise ValueError('reserved seed or nontraining case')
    manifest=json.loads((refinement/'manifest.json').read_text()); result=json.loads((refinement/'result.json').read_text())
    if result['confirmation_gate']!='closed' or manifest['confirmation_gate']!='closed': raise ValueError('development only')
    source=hashes()
    if any(source.get(k)!=v for k,v in manifest['source_sha256'].items()): raise ValueError('source mismatch')
    row=next(r for r in result['results'][str(n)][name]['cases'] if r['seed']==seed)
    sub=refinement/str(n); rec=json.loads((sub/row['trajectory']/'record.json').read_text()); cfg=MHDConfig(**rec['config'])
    if cfg.seed!=seed or tuple(cfg.resolution)!=(n,n+1): raise ValueError('configuration mismatch')
    count=len(rec['samples']); t=np.linspace(0,1,count); expected=verified_fields(sub,row,n,count)
    out.mkdir(parents=True,exist_ok=False); start=time.monotonic()
    rows,fields=budget_rows(AuditedSolver(cfg),t)
    rms=np.sqrt(np.mean((expected-fields)**2,axis=(1,2)))
    if not np.isfinite(fields).all() or fields.min()<-1e-12 or fields.max()>1+1e-12: raise ValueError('scalar bounds failed')
    if hashes()!=source: raise RuntimeError('source changed')
    with (out/'fields.npz').open('xb') as f: np.savez_compressed(f,fields=fields,times=t)
    ke_me=rows[-1]['kinetic']+rows[-1]['induced_magnetic']
    report={'status':'development_only','confirmation_gate':'closed','name':name,'seed':seed,'grid':n,'config':asdict(cfg),
            'raw_sha256':hashlib.sha256((out/'fields.npz').read_bytes()).hexdigest(),'reference_raw_sha256':row['raw_sha256'],'source_sha256':source,
            'rows':rows,'max_trajectory_rms_difference':float(max(rms)),'max_mass_residual':max(abs(r['mass_residual']) for r in rows),
            'max_magnetic_divergence':max(r['magnetic_div'] for r in rows),'max_wall_strip_departure':max(r['wall_strip_departure'] for r in rows),
            'final_energy_residual_fraction':abs(rows[-1]['energy_residual'])/ke_me if ke_me>0 else None,'seconds':time.monotonic()-start}
    write(out/'report.json',report); return report

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--refinement',type=Path,required=True); p.add_argument('--name',required=True); p.add_argument('--seed',type=int,required=True); p.add_argument('--grid',type=int,required=True); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    out=a.output.resolve()
    if out.is_relative_to(ROOT) and not out.is_relative_to(ROOT/'runs'): p.error('use runs/ or external output directory')
    run(a.refinement.resolve(),a.name,a.seed,a.grid,out)
if __name__=='__main__': main()
