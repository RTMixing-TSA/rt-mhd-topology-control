"""Cross-check a frozen custom schedule with the exploratory driven spectral reference."""
from __future__ import annotations
import argparse, hashlib, json, sys, time
from pathlib import Path
from dataclasses import asdict
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from scripts.spectral_driven import DrivenSpectralReference
from scripts.spectral_reference import ReferenceConfig
from solver_interface.mhd_solver import MHDSolver,MHDConfig
from scripts.phase5c_refine import verified_fields
from scripts.phase5c_search import hashes,write
from optimization.scale_study import TRAIN_SEEDS

def run(refinement,name,seed,n,steps,out):
    if seed not in TRAIN_SEEDS: raise ValueError('training only')
    manifest=json.loads((refinement/'manifest.json').read_text()); result=json.loads((refinement/'result.json').read_text())
    source=hashes()
    if manifest['confirmation_gate']!='closed' or result['confirmation_gate']!='closed' or any(source.get(k)!=v for k,v in manifest['source_sha256'].items()): raise ValueError('source or status mismatch')
    row=next(r for r in result['results'][str(n)][name]['cases'] if r['seed']==seed)
    sub=refinement/str(n); rec=json.loads((sub/row['trajectory']/'record.json').read_text()); cfg=MHDConfig(**rec['config']); count=len(rec['samples'])
    if cfg.seed!=seed or tuple(cfg.resolution)!=(n,n+1) or cfg.b_field_schedule!='custom' or not cfg.custom_schedule_nodes or cfg.t_end!=1.: raise ValueError('only matched continuous custom schedules over [0,1]')
    finite=verified_fields(sub,row,n,count); reference=ReferenceConfig(n=n,atwood=cfg.atwood_number,gravity=cfg.gravity,reynolds=cfg.reynolds_number,peclet=cfg.peclet_number,pm=cfg.magnetic_prandtl)
    out.mkdir(parents=True,exist_ok=False); start=time.monotonic()
    f=DrivenSpectralReference(reference,cfg.custom_schedule_nodes).run(MHDSolver(cfg).rho,steps=steps,samples=count)
    if f.shape!=finite.shape or not np.isfinite(f).all() or hashes()!=source: raise ValueError('invalid reference fields or source changed')
    with (out/'fields.npz').open('xb') as file: np.savez_compressed(file,fields=f,times=np.linspace(0,1,count))
    rms=np.sqrt(np.mean((f-finite)**2,axis=(1,2)))
    report={'status':'development_only','confirmation_gate':'closed','name':name,'seed':seed,'grid':n,'steps':steps,'config':asdict(cfg),
            'source_sha256':source,'raw_sha256':hashlib.sha256((out/'fields.npz').read_bytes()).hexdigest(),'finite_raw_sha256':row['raw_sha256'],
            'min_c':float(f.min()),'max_c':float(f.max()),'field_rms_by_time':rms.tolist(),'final_field_rms':float(rms[-1]),'max_field_rms':float(max(rms)),
            'topology_status':'not_evaluated','seconds':time.monotonic()-start}
    write(out/'report.json',report); return report

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--refinement',type=Path,required=True); p.add_argument('--name',required=True); p.add_argument('--seed',type=int,required=True); p.add_argument('--grid',type=int,required=True); p.add_argument('--steps',type=int,default=960); p.add_argument('--output',type=Path,required=True); a=p.parse_args(); out=a.output.resolve()
    if out.is_relative_to(ROOT) and not out.is_relative_to(ROOT/'runs'): p.error('use runs/ or external output directory')
    run(a.refinement.resolve(),a.name,a.seed,a.grid,a.steps,out)
if __name__=='__main__': main()
