"""Phase 6D-B: frozen matched temporal refinement, development only."""
from __future__ import annotations
import argparse, io, sys, tempfile, time
from dataclasses import asdict, replace
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from refinement import phase6d as dcheck, phase6c as c, phase6a as a
from scripts import phase5d_production as prod
from scripts.phase5c_search import config
from solver_interface.mhd_solver import MHDSolver
from optimization.scale_study import sample_metrics
from optimization.controlled_study import summarize
import numpy as np

SEEDS=(42,45,46)
LABELS=('no_field','classical_2028_7','topology_aware_2028_5')
MODES=('dense','half')
PARENT512='0e89887f53561d8d0a91e7fe4d165b7310545429b2ef168afeb8418ae386ec7f'
PARENT6DA='c013ac48cab3f57326a7dcbda8d25fa962a1c9291d23f77ce9d61ff4054b8aa4'
PHASE6DA_RUNNER='c61df7247b8e46a7e8e85a3d9955d805b3390c2246366eab0023d709079d92c8'
TOL=1e-12

def runner_hash():
    return prod.digest(Path(__file__).read_bytes().replace(b'\r\n',b'\n'))

def settings(d,s,seed,mode):
    c.req(seed in SEEDS and mode in MODES,'unknown development case')
    cfg=config(d,s,seed)
    c.req(cfg.cfl==.2 and cfg.time_steps==40,'unexpected original timestep controls')
    return cfg if mode=='dense' else replace(cfg,cfl=cfg.cfl/2,time_steps=cfg.time_steps*2)

def integrate(d,s,seed,mode):
    cfg=settings(d,s,seed,mode); times=np.linspace(0,1,49)
    solver=MHDSolver(cfg)
    fields=[]; diagnostics=[]; start=time.monotonic(); last=start
    for i,t in enumerate(times):
        fields.append(solver.generate_density_field(float(t)))
        diagnostics.append(solver.get_state_diagnostics())
        if time.monotonic()-last>=30:
            print(f'  {mode}: {i+1}/49 observations, t={t:.4f}',flush=True); last=time.monotonic()
    fields=np.stack(fields)
    samples=[sample_metrics(f,t,d) for f,t in zip(fields,times)]
    b=io.BytesIO(); np.savez_compressed(b,times=times,fields=fields); raw=b.getvalue()
    return {'config':asdict(cfg),'samples':samples,'state_diagnostics':diagnostics,'raw_sha256':prod.digest(raw),'seconds':time.monotonic()-start},raw

def verify_case(path,d,s,seed,mode):
    r=prod.read_checked(path/'record.json')
    c.req(a.same(r['config'],asdict(settings(d,s,seed,mode))) and r['seed']==seed and r['mode']==mode,'case identity mismatch')
    fields=a.verified_fields(path,{'trajectory':'.','raw_sha256':r['raw_sha256']},d.grid,49)
    c.req(len(r['samples'])==49 and len(r['state_diagnostics'])==49 and np.array_equal([x['time'] for x in r['samples']],np.linspace(0,1,49)),'invalid saved observations')
    return r,fields

def differences(x,y):
    c.req(x.shape==y.shape,'field comparison shape mismatch')
    delta=x-y
    return {'max_abs':float(np.max(np.abs(delta))),'max_rms':float(np.max(np.sqrt(np.mean(delta**2,axis=(1,2)))))}

def summarize_cases(records,fields,original,d):
    refs={m:records['no_field',m]['samples'][-1]['width_normalized'] for m in MODES}
    out={}
    for label in LABELS:
        r={}
        for mode in MODES:
            samples=records[label,mode]['samples']
            r[mode]={'summary25':summarize(samples[::2],d.physical_design(),refs[mode]),'summary49':summarize(samples,d.physical_design(),refs[mode]),'raw_sha256':records[label,mode]['raw_sha256'],'seconds':records[label,mode]['seconds'],'max_divergence':max(x['max_divergence'] for x in records[label,mode]['state_diagnostics']),'max_magnetic_divergence':max(x['max_magnetic_divergence'] for x in records[label,mode]['state_diagnostics']),'topology_curve49':[x['topology_deviation'] for x in samples]}
        old,oldfields=original[label]; r['original']=old
        r['replay_fields']=differences(fields[label,'dense'][::2],oldfields)
        # Preserve discrepancies rather than aborting or tuning the primary metric.
        summary=r['dense']['summary25']; oldsummary={k:old[k] for k in summary}
        try: dcheck.close(summary,oldsummary); match=True
        except ValueError: match=False
        r['replay_summary_match']=match
        r['replay_pass']=match and r['replay_fields']['max_abs']<=1e-8
        r['timestep_fields']=differences(fields[label,'dense'],fields[label,'half'])
        out[label]=r
    contrasts={}
    cl,ta=LABELS[1:]; x,y=out[cl],out[ta]
    def score(z,m,n):return z[m][f'summary{n}']['topology_score']
    for name,m,n,k,j in [('sampling','dense',25,'dense',49),('timestep25','dense',25,'half',25),('timestep49','dense',49,'half',49),('combined','dense',25,'half',49)]:
        contrasts[name]=c.contrast(score(x,m,n),score(x,k,j),score(y,m,n),score(y,k,j))
    return {'cases':out,'contrasts':contrasts,'all_replay_pass':all(v['replay_pass'] for v in out.values())}

def run(base,seed):
    c.req(seed in SEEDS,'unknown or reserved seed')
    p,q,z,d,ss=dcheck.load_inputs(base)
    c.req(c.sha(z)==PARENT512,'unexpected 512 dataset')
    c.req(prod.digest(Path(dcheck.__file__).read_bytes().replace(b'\r\n',b'\n'))==PHASE6DA_RUNNER,'Phase 6D-A source differs')
    env,head=c.host(p)
    c.req(a.same(a.numerical_env(env),p['training_env']),'environment mismatch')
    oldroot=base/f'seed-{seed}'; manifest=next(m for m in z['manifests'] if m['seed']==seed)
    c.read_batch(p,oldroot,manifest,c.seed_jobs(p,q,seed))
    original={}
    for l in LABELS:
        r=z['results'][l]['cases'][seed-42]
        original[l]=(r,a.verified_fields(oldroot,r,512,25))
    out=base/'temporal-512-v1'/f'seed-{seed}'
    ident={'status':'development_only','confirmation_gate':'closed','parent512':PARENT512,'phase6da_documented_result':PARENT6DA,'phase6da_runner':PHASE6DA_RUNNER,'seed':seed,'labels':LABELS,'modes':MODES,'runner':runner_hash(),'git_head':head,'environment':a.numerical_env(env),'original_manifest':c.sha(manifest),'samples':49}
    with prod.run_lock(out):
        manifest_path=out/'manifest.json'
        if manifest_path.exists(): c.req(a.same(prod.read_checked(manifest_path),ident),'resume identity mismatch')
        else:
            c.req(all(x.name=='.run.lock' for x in out.iterdir()),'unexpected output files')
            prod.write_checked(manifest_path,ident)
        records={}; fields={}; resources=prod.Resources(out,1.5,10)
        for mode in MODES:
            for l in LABELS:
                path=out/f'{l}--{mode}'
                if not path.exists():
                    reason=resources.check()
                    if reason: raise RuntimeError(reason)
                    print(f'Start seed {seed}: {l} {mode}',flush=True)
                    row,raw=integrate(d,ss[l],seed,mode)
                    row.update(label=l,seed=seed,mode=mode)
                    stage=Path(tempfile.mkdtemp(prefix='.pending-',dir=out))
                    prod.atomic_bytes(stage/'fields.npz',raw); prod.write_checked(stage/'record.json',row); stage.rename(path)
                r,f=verify_case(path,d,ss[l],seed,mode)
                c.req(r['label']==l,'checkpoint label mismatch')
                records[l,mode]=r; fields[l,mode]=f
                print(f'{len(records)}/6 verified: {l} {mode} ({r["seconds"]:.1f}s)',flush=True)
        result={'identity':ident,**summarize_cases(records,fields,original,d)}
        c.req(runner_hash()==ident['runner'] and p['source']==a.normalized_source() and q['runner']==c.source() and prod.git('rev-parse','HEAD')==head,'source changed during run')
        path=out/'result.json'
        if path.exists(): c.req(a.same(prod.read_checked(path),result),'existing result differs')
        else: prod.write_checked(path,result)
        print(f'COMPLETE: {path}; replay_pass={result["all_replay_pass"]}; confirmation closed',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--seed',type=int,choices=SEEDS,required=True); ap.add_argument('--base',type=Path,default=ROOT/'runs/phase6'); x=ap.parse_args(); run(x.base.resolve(),x.seed)

if __name__=='__main__': main()
