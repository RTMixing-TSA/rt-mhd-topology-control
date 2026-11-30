"""Development-only cross-discretization verification on frozen seed 45."""
from __future__ import annotations
import argparse, io, os, sys, tempfile, time
from dataclasses import replace, asdict
from pathlib import Path
if __name__=='__main__':
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        os.environ[key]='1'
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
import numpy as np
from refinement import phase6a as a, phase6c as c, phase6d as da, phase6db as db
from scripts import phase5d_production as prod
from scripts.phase5c_search import config
from scripts.spectral_reference import ReferenceConfig
from scripts.spectral_driven import DrivenSpectralReference
from optimization.scale_study import sample_metrics
from optimization.controlled_study import summarize

SEED=45
LABELS=db.LABELS
MODES=((128,480),(256,960),(256,1920))
PARENT_EA='a14bf5806b984c4e7fd2ea9df5eea5b4be0e089de04515e66479557075689433'

def load_inputs(base):
    p,q,z,d,ss=da.load_inputs(base)
    ea=prod.read_checked(base/'physical-512-v1'/'seed-45'/'result.json')
    c.req(c.sha(z)==db.PARENT512 and c.sha(ea)==PARENT_EA,'wrong frozen inputs')
    c.req(ea['identity']['parent512']==c.sha(z) and ea['identity']['seed']==SEED and ea['identity']['confirmation_gate']=='closed','physical parent mismatch')
    for label in LABELS:
        original=z['results'][label]['cases'][SEED-42]
        r=ea['cases']['512--'+label]
        c.req(original['seed']==SEED and r['reference_raw_sha256']==original['raw_sha256'] and r['summary_match'] and r['replay_fields']=={'max_abs':0.,'max_rms':0.},'physical replay mismatch')
        da.close(r['summary'],{k:original[k] for k in r['summary']})
    return p,q,z,d,ss

def restrict(f,n):
    m=f.shape[-1]; c.req(m%n==0 and f.shape[-2]==m+1,'non-nested fields')
    return f[...,::m//n,::m//n]

def settings(d,s,n):
    cfg=config(replace(d,grid=n),s,SEED)
    c.req(cfg.t_end==1 and (s.kind=='custom' or (s.kind=='static' and s.peak==0)),'unsupported schedule')
    nodes=list(s.nodes) if s.kind=='custom' else [0.]*5
    return ReferenceConfig(n=n,atwood=cfg.atwood_number,gravity=cfg.gravity,reynolds=cfg.reynolds_number,peclet=cfg.peclet_number,pm=cfg.magnetic_prandtl),nodes

def integrate(d,s,n,steps,initial):
    cfg,nodes=settings(d,s,n); solver=DrivenSpectralReference(cfg,nodes)
    c.req(steps>0 and steps%(d.samples-1)==0 and steps%(len(nodes)-1)==0,'unaligned steps')
    h=solver.initial(initial); fields=[solver.concentration(h)]; last=time.monotonic()
    for i in range(steps):
        h=solver.step_at(h,i/steps,1/steps)
        if (i+1)%(steps//(d.samples-1))==0:
            c.req(np.isfinite(h).all(),'nonfinite spectral state')
            fields.append(solver.concentration(h))
            if time.monotonic()-last>=30:
                print(f'  {len(fields)}/{d.samples} observations',flush=True); last=time.monotonic()
    return np.stack(fields)

def diagnose(f,d):
    c.req(np.isfinite(f).all(),'nonfinite fields')
    clipped=np.clip(f,0,1); diff=f-clipped
    bounded=bool(f.min()>=-1e-12 and f.max()<=1+1e-12)
    samples=[sample_metrics(x,t,d) for x,t in zip(f if bounded else clipped,np.linspace(0,1,d.samples))]
    return {'min_c':float(f.min()),'max_c':float(f.max()),'bounds_pass':bounded,
            'diagnostic_input':'raw' if bounded else 'clipped_copy_exploratory',
            'max_clip_abs':float(np.max(abs(diff))), 'max_clip_rms':float(np.max(np.sqrt(np.mean(diff**2,axis=(1,2))))),
            'max_outside_fraction':float(np.max(np.mean((f< -1e-12)|(f>1+1e-12),axis=(1,2)))),
            'samples':samples}

def raw_error(x,y):
    c.req(x.shape==y.shape,'field shapes differ')
    rms=np.sqrt(np.mean((x-y)**2,axis=(1,2)))
    return {'rms_by_time':rms.tolist(),'max_rms':float(rms.max()),'final_rms':float(rms[-1]),'max_abs':float(np.max(abs(x-y)))}

def key(n,steps,label): return f'{n}-{steps}--{label}'

def collect(records,fields,old,original,d,modes):
    cases={}; comparisons={}; contrasts={}
    for n,steps in modes:
        ref=records[key(n,steps,LABELS[0])]['diagnostics']['samples'][-1]['width_normalized']
        for label in LABELS:
            k=key(n,steps,label); r=records[k]; sm=summarize(r['diagnostics']['samples'],d.physical_design(),ref)
            cases[k]={**r,'summary':sm,'production_summary':original[label], 'production_fields':raw_error(fields[k],restrict(old[label],n))}
        cl,ta=(cases[key(n,steps,l)] for l in LABELS[1:]); contrasts[f'{n}-{steps}']={'spectral_diagnostic_contrast':cl['summary']['topology_score']-ta['summary']['topology_score'],'production_contrast':original[LABELS[1]]['topology_score']-original[LABELS[2]]['topology_score'],'exploratory_only':not all(cases[key(n,steps,l)]['diagnostics']['bounds_pass'] for l in LABELS)}
    for (n,s),(m,t) in zip(modes,modes[1:]):
        for l in LABELS:
            k,j=key(n,s,l),key(m,t,l)
            comparisons[k+'__'+j]={'kind':'spatial_and_timestep' if n!=m else 'timestep','fields':raw_error(fields[k],restrict(fields[j],n)), 'topology_difference':abs(cases[k]['summary']['topology_score']-cases[j]['summary']['topology_score'])}
    return {'cases':cases,'comparisons':comparisons,'contrasts':contrasts}

def campaign(out,ident,d,ss,old,original,modes=MODES):
    with prod.run_lock(out):
        manifest=out/'manifest.json'
        if manifest.exists(): c.req(a.same(prod.read_checked(manifest),ident),'resume identity mismatch')
        else:
            c.req(all(x.name=='.run.lock' for x in out.iterdir()),'unexpected output files')
            prod.write_checked(manifest,ident)
        records={}; fields={}; resources=prod.Resources(out,1.5,10)
        for n,steps in modes:
            for label in LABELS:
                k=key(n,steps,label); path=out/k
                if not path.exists():
                    reason=resources.check()
                    if reason: raise RuntimeError(reason)
                    print('Start',k,flush=True); start=time.monotonic()
                    f=integrate(d,ss[label],n,steps,restrict(old[label][0],n))
                    b=io.BytesIO(); np.savez_compressed(b,fields=f,times=np.linspace(0,1,d.samples)); raw=b.getvalue()
                    r={'label':label,'seed':SEED,'grid':n,'steps':steps,'config':asdict(settings(d,ss[label],n)[0]),'nodes':settings(d,ss[label],n)[1],'raw_sha256':prod.digest(raw),'reference_raw_sha256':original[label]['raw_sha256'],'diagnostics':diagnose(f,d),'seconds':time.monotonic()-start}
                    stage=Path(tempfile.mkdtemp(prefix='.pending-',dir=out)); prod.atomic_bytes(stage/'fields.npz',raw); prod.write_checked(stage/'record.json',r); stage.rename(path)
                r=prod.read_checked(path/'record.json'); raw=(path/'fields.npz').read_bytes()
                c.req(prod.digest(raw)==r['raw_sha256'],'raw hash mismatch')
                c.req(r['label']==label and r['seed']==SEED and r['grid']==n and r['steps']==steps and r['reference_raw_sha256']==original[label]['raw_sha256'] and a.same(r['config'],asdict(settings(d,ss[label],n)[0])) and r['nodes']==settings(d,ss[label],n)[1],'checkpoint identity mismatch')
                with np.load(io.BytesIO(raw),allow_pickle=False) as data:
                    f=data['fields']; c.req(f.shape==(d.samples,n+1,n) and np.array_equal(data['times'],np.linspace(0,1,d.samples)),'invalid spectral fields')
                da.close(diagnose(f,d),r['diagnostics']); records[k]=r; fields[k]=f
                print(f'{len(records)}/{len(modes)*len(LABELS)} complete; {k}; bounds={r["diagnostics"]["bounds_pass"]}; {r["seconds"]:.1f}s',flush=True)
        result={'identity':ident,**collect(records,fields,old,original,d,modes)}
        return result

def source():
    return prod.digest(Path(__file__).read_bytes().replace(b'\r\n',b'\n'))

def run(base):
    p,q,z,d,ss=load_inputs(base); env,head=c.host(p)
    original={l:z['results'][l]['cases'][SEED-42] for l in LABELS}
    old={l:a.verified_fields(base/'seed-45',original[l],512,d.samples) for l in LABELS}
    ident={'status':'development_only','confirmation_gate':'closed','seed':SEED,'labels':LABELS,'modes':MODES,'parent512':c.sha(z),'parent6ea':PARENT_EA,'runner':source(),'git_head':head,'environment':a.numerical_env(env)}
    out=base/'spectral-v1'/'seed-45'
    # Separate collection lock keeps final write and source check serialized.
    with prod.run_lock(out.parent):
        result=campaign(out,ident,d,ss,old,original,MODES)
        c.req(source()==ident['runner'] and p['source']==a.normalized_source() and q['runner']==c.source() and prod.git('rev-parse','HEAD')==head and not prod.git('status','--porcelain'),'source changed during run')
        target=out/'result.json'
        if target.exists(): c.req(a.same(prod.read_checked(target),result),'existing result differs')
        else: prod.write_checked(target,result)
        print(f'COMPLETE: {target}; nine spectral records; confirmation closed',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--base',type=Path,default=ROOT/'runs/phase6'); run(ap.parse_args().base.resolve())
if __name__=='__main__': main()
