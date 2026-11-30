"""Phase 6E-A: stage-integrated physical budgets on frozen development cases."""
from __future__ import annotations
import argparse
from dataclasses import asdict, replace
import io
import os
from pathlib import Path
import sys
import tempfile
import time

# Match the frozen single-thread numerical environment before importing NumPy.
if __name__ == '__main__':
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
                'NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        os.environ[key] = '1'
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from refinement import phase6a as a, phase6c as c, phase6d as da, phase6db as db
from scripts import phase5d_production as prod
from scripts.phase5c_search import config
from scripts.phase5c_finalist_audit import BUDGET_NAMES
from scripts.validate_nonlinear import AuditedSolver, snapshot
from optimization.scale_study import sample_metrics
from optimization.controlled_study import summarize
import numpy as np

SEED = 45
GRIDS = (256,512)
LABELS = db.LABELS
PARENT256 = '621a56d88bb37ecab2d10233008491397479aa50494361ee69eeb12d09cdfcca'
PARENTDB = 'd23a30c4df3c49b2a32705fbdb2e01d86f6ab7920bc9c021f8988f2fb70069f4'


def runner_hash():
    return prod.digest(Path(__file__).read_bytes().replace(b'\r\n',b'\n'))


def load_inputs(base):
    p,q,z,d,ss = da.load_inputs(base)
    f = prod.read_checked(base/'refinement-256.json')
    temporal = prod.read_checked(base/'temporal-512-v1'/f'seed-{SEED}'/'result.json')
    c.req(c.sha(z)==db.PARENT512 and c.sha(f)==PARENT256,'wrong frozen refinements')
    c.req(c.sha(temporal)==PARENTDB,'wrong temporal result')
    ident = temporal['identity']
    c.req(ident['seed']==SEED and ident['confirmation_gate']=='closed' and ident['status']=='development_only' and ident['parent512']==db.PARENT512 and temporal['all_replay_pass'],'temporal provenance mismatch')
    c.req(ident['runner']==db.runner_hash(),'temporal source changed')
    for label in LABELS:
        c.req(a.same(temporal['cases'][label]['original'],z['results'][label]['cases'][SEED-42]),'temporal parent case mismatch')
    return p,f,z,d,ss,temporal


def integrate(d,s,seed,expected):
    c.req(seed==SEED,'only frozen development seed 45 allowed')
    cfg=config(d,s,seed)
    times=np.linspace(0,1,d.samples)
    solver=AuditedSolver(cfg)
    rows=[]; fields=[]; start=last=time.monotonic()
    for i,t in enumerate(times):
        solver.advance(float(t))
        r=snapshot(solver); r.update(zip(BUDGET_NAMES,solver.budget.tolist()))
        r0=rows[0] if rows else r
        r['mass_residual']=r['mass']-r0['mass']-r['advective_mass']-r['diffusive_mass']
        r['energy_residual']=sum(r[k]-r0[k] for k in ('kinetic','induced_magnetic','potential'))-sum(r[k] for k in ('viscous_work','resistive_work','scalar_potential_work'))
        rows.append(r); fields.append(solver.rho.copy())
        if time.monotonic()-last>=30:
            print(f'  {i+1}/{len(times)} observations; t={t:.4f}',flush=True); last=time.monotonic()
    fields=np.stack(fields)
    samples=[sample_metrics(x,t,d) for x,t in zip(fields,times)]
    summary=summarize(samples,d.physical_design(),expected['reference_final_width_normalized'])
    try: da.close(summary,{k:expected[k] for k in summary}); summary_match=True
    except ValueError: summary_match=False
    b=io.BytesIO(); np.savez_compressed(b,fields=fields,times=times); raw=b.getvalue()
    return {'config':asdict(cfg),'rows':rows,'summary':summary,'summary_match':summary_match,
            'steps':solver.steps,'min_dt':solver.min_dt,'max_dt':solver.max_dt,
            'raw_sha256':prod.digest(raw),'seconds':time.monotonic()-start},raw


def metrics(rows):
    c.req(len(rows)>1,'missing budget rows')
    first,last=rows[0],rows[-1]
    for r in rows:
        c.req(all(np.isfinite(v) for v in r.values()),'nonfinite physical budget')
        mass=r['mass']-first['mass']-r['advective_mass']-r['diffusive_mass']
        energy=sum(r[k]-first[k] for k in ('kinetic','induced_magnetic','potential'))-sum(r[k] for k in ('viscous_work','resistive_work','scalar_potential_work'))
        c.req(abs(mass-r['mass_residual'])<=1e-12 and abs(energy-r['energy_residual'])<=1e-12,'budget arithmetic differs')
    final_dynamic=last['kinetic']+last['induced_magnetic']
    peak_dynamic=max(r['kinetic']+r['induced_magnetic'] for r in rows)
    peak_defect=max(abs(r['energy_residual']) for r in rows)
    return {'max_mass_residual':max(abs(r['mass_residual']) for r in rows),
            'final_energy_residual':last['energy_residual'],
            'max_abs_energy_residual':peak_defect,
            'final_energy_residual_fraction':abs(last['energy_residual'])/final_dynamic if final_dynamic>0 else None,
            'max_defect_over_peak_dynamic_energy':peak_defect/peak_dynamic if peak_dynamic>0 else None,
            'final_dynamic_energy':final_dynamic,'peak_dynamic_energy':peak_dynamic,
            'max_velocity_divergence':max(r['velocity_div'] for r in rows),
            'max_magnetic_divergence':max(r['magnetic_div'] for r in rows),
            'max_wall_normal_velocity':max(r['wall_v'] for r in rows),
            'max_wall_strip_departure':max(r['wall_strip_departure'] for r in rows),
            'max_wall_adjacent_departure':max(r['wall_adjacent_departure'] for r in rows),
            'min_concentration':min(r['min_c'] for r in rows),'max_concentration':max(r['max_c'] for r in rows),
            'final_advective_mass':last['advective_mass'],'final_diffusive_mass':last['diffusive_mass'],
            'gross_advective_mass':last['gross_advective_mass']}


def verify_case(path,d,s,expected,label):
    r=prod.read_checked(path/'record.json')
    c.req(r['label']==label and r['seed']==SEED and a.same(r['config'],asdict(config(d,s,SEED))) and r['reference_raw_sha256']==expected['raw_sha256'],'checkpoint identity mismatch')
    fields=a.verified_fields(path,{'trajectory':'.','raw_sha256':r['raw_sha256']},d.grid,d.samples)
    c.req(len(r['rows'])==d.samples and np.allclose([x['time'] for x in r['rows']],np.linspace(0,1,d.samples),rtol=0,atol=1e-12),'wrong budget sample times')
    c.req(a.same(r['metrics'],metrics(r['rows'])),'checkpoint budget mismatch')
    return r,fields


def run(base):
    p,f,z,d,ss,temporal=load_inputs(base)
    env,head=c.host(p)
    oldroot=base/f'seed-{SEED}'
    manifest=next(m for m in z['manifests'] if m['seed']==SEED)
    # The checked summary and exact raw arrays for these three cases suffice.
    old={label:a.verified_fields(oldroot,z['results'][label]['cases'][SEED-42],512,d.samples) for label in LABELS}
    out=base/'physical-512-v1'/f'seed-{SEED}'
    ident={'status':'development_only','confirmation_gate':'closed','seed':SEED,'grids':GRIDS,'labels':LABELS,'parent256':PARENT256,'parent512':db.PARENT512,'parent6db':PARENTDB,'original_manifest':c.sha(manifest),'runner':runner_hash(),'git_head':head,'environment':a.numerical_env(env),'samples':d.samples}
    with prod.run_lock(out):
        mp=out/'manifest.json'
        if mp.exists(): c.req(a.same(prod.read_checked(mp),ident),'resume identity mismatch')
        else:
            c.req(all(x.name=='.run.lock' for x in out.iterdir()),'unexpected output files')
            prod.write_checked(mp,ident)
        records={}; resources=prod.Resources(out,1.5,10)
        for n,parent in ((256,f),(512,z)):
            dd=replace(d,grid=n)
            for label in LABELS:
                expected=parent['results'][label]['cases'][SEED-42]
                c.req(expected['seed']==SEED,'wrong parent seed')
                path=out/f'{n}--{label}'
                if not path.exists():
                    reason=resources.check()
                    if reason: raise RuntimeError(reason)
                    print(f'Start {n} {label}, seed {SEED}',flush=True)
                    r,raw=integrate(dd,ss[label],SEED,expected)
                    r.update(label=label,seed=SEED,reference_raw_sha256=expected['raw_sha256'],metrics=metrics(r['rows']))
                    stage=Path(tempfile.mkdtemp(prefix='.pending-',dir=out))
                    prod.atomic_bytes(stage/'fields.npz',raw); prod.write_checked(stage/'record.json',r); stage.rename(path)
                r,fields=verify_case(path,dd,ss[label],expected,label)
                # Keep adverse findings; no automatic scientific pass declaration.
                r['replay_fields']=db.differences(fields,old[label]) if n==512 else None
                records[f'{n}--{label}']=r
                print(f'{len(records)}/6 complete; {n} {label}; summary replay={r["summary_match"]}; final energy defect fraction={r["metrics"]["final_energy_residual_fraction"]}; {r["seconds"]:.1f}s',flush=True)
        comparisons={}
        for label in LABELS:
            lo=records[f'256--{label}']['metrics']; hi=records[f'512--{label}']['metrics']
            comparisons[label]={k:{'256':lo[k],'512':hi[k]} for k in ('final_energy_residual','max_abs_energy_residual','final_energy_residual_fraction','max_defect_over_peak_dynamic_energy','max_mass_residual','max_wall_strip_departure')}
        result={'identity':ident,'cases':records,'comparisons':comparisons,'resources':resources.report()}
        c.req(runner_hash()==ident['runner'] and p['source']==a.normalized_source() and z['selection']['runner']==c.source() and prod.git('rev-parse','HEAD')==head and not prod.git('status','--porcelain'),'source changed during run')
        target=out/'result.json'
        if target.exists():
            previous=prod.read_checked(target)
            c.req(a.same({k:v for k,v in previous.items() if k!='resources'},{k:v for k,v in result.items() if k!='resources'}),'existing result differs')
        else: prod.write_checked(target,result)
        print(f'COMPLETE: {target}; six budget records; confirmation closed',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base',type=Path,default=ROOT/'runs/phase6')
    args=ap.parse_args(); run(args.base.resolve())

if __name__=='__main__': main()
