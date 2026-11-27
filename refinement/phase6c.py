"""512 development refinement; immutable parent plan, seed-sized batches, no holdout."""
from __future__ import annotations
import argparse
from dataclasses import replace
from pathlib import Path
import sys, time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from refinement import phase6a as a
from scripts import phase5d_production as prod
import numpy as np

PARENT='4ac30ed56c215c2acd7e92d70af2cfeca8d6c855'
TIE=1e-12

def req(x,msg): a.require(x,msg)
def sha(x): return a.digest(a.canonical(x))
def source(): return a.digest(Path(__file__).read_bytes().replace(b'\r\n',b'\n'))
def pathkey(s,seed): return prod.trajectory_path(s,seed).as_posix()

def select(p,f):
    req(f['status']=='development_only' and f['confirmation_gate']=='closed' and f['plan_sha256']==sha(p),'256 result does not match plan')
    req(f['trajectories']==520 and set(f['results'])==set(p['entries']),'incomplete 256 collection')
    labels=list(a.baseline_schedules(a.design(p)))
    for k,v in f['results'].items():
        req(a.same(v['schedule'],p['entries'][k]['schedule']) and [c['seed'] for c in v['cases']]==list(a.TRAIN_SEEDS),'256 schedule/seed mismatch')
        req(np.isfinite(v['topology_score']) and abs(v['topology_score']-np.mean([c['topology_score'] for c in v['cases']]))<=TIE,'256 score mismatch')
    for arm in a.ARMS:
        objective=arm+'_score'
        for o in a.OPTIMIZER_SEEDS:
            labels.append(f'{arm}_{o}_0')
            # Apply the same two ranking rules within every optimizer run.
            candidates=[k for k,v in f['results'].items() if k.startswith(f'{arm}_{o}_') and v['feasible']]
            req(candidates,'no feasible alternate in optimizer run')
            req(all(np.isfinite(f['results'][k][objective]) for k in candidates),'nonfinite optimization objective')
            for metric in ('topology_score',objective):
                labels.append(min(candidates,key=lambda k:(round(f['results'][k][metric],12),k)))
    labels=sorted(set(labels))
    return {'version':2,'status':'development_only','confirmation_gate':'closed','parent_plan':sha(p),'fine256':sha(f),'runner':source(),'labels':labels,'seeds':list(a.TRAIN_SEEDS),'selection':'five references; original rank-zero winners per arm/optimizer; lowest feasible 256 topology score and original arm objective per arm/optimizer (12-decimal tie, lexical label); no contrast-based exclusions'}

def checked_inputs(plan,fine,selection):
    p=a.load_plan(plan); f=prod.read_checked(fine); q=prod.read_checked(selection)
    req(a.same(q,select(p,f)),'selection differs from fixed rule or source')
    return p,f,q

def contrast(x,y,u,v):
    r=a.contrast_screen(x,y,u,v)
    r['positive_contrast_exceeds_observed_sensitivity']=r['fine_contrast']-r['observed_sensitivity_sum']>TIE
    r['screen_passed']=r['topology_grid_screen'] and r['positive_contrast_exceeds_observed_sensitivity']
    return r

def host(p):
    req(not prod.git('status','--porcelain'),'commit new runner; clean tree required')
    # Exact old scientific code is checked by load_plan; also require the known base commit.
    req(prod.git('merge-base',PARENT,'HEAD')==PARENT,'not based on Phase 6A commit')
    env=prod.environment(); req(a.numerical_env(env)==p['training_env'],'numerical environment differs')
    return env,prod.git('rev-parse','HEAD')

def equivalent_old_environment(old,now):
    # pip freeze embeds current HEAD for the editable Git checkout. Normalize
    # only that one known repository entry, not arbitrary dependency versions.
    prefix='-e git+https://github.com/RTMixing-TSA/rt-mhd-topology-control.git@'
    suffix='#egg=rt_mhd_topology_control'
    def norm(e):
        e=dict(e); e['packages']=[prefix+'<verified-source>'+suffix if x.startswith(prefix) and x.endswith(suffix) and len(x[len(prefix):-len(suffix)])==40 else x for x in e['packages']]; return e
    return a.same(norm(old),norm(now))

def bench_rows(p,root,env=None,partial=False):
    d,jobs=a.jobs_for(p,512,1,0,True); m=prod.read_json(root/'manifest.json')
    expected={'plan_sha256':sha(p),'grid':512,'shards':1,'index':0,'benchmark':True,'jobs':6,'git_head':PARENT}
    req(all(m.get(k)==v for k,v in expected.items()) and a.numerical_env(m['environment'])==p['training_env'],'old benchmark identity mismatch')
    if env is not None: req(equivalent_old_environment(m['environment'],env),'local benchmark environment changed')
    if (root/'complete.json').exists(): return a.read_run(p,root,512,1,0,True)
    req(partial,'reference benchmark must be complete')
    store=prod.Store(root,d,'all'); rows={}
    for _,s,seed,_ in jobs:
        row=store.load(s,seed,require_raw=True)
        if row is not None: a.verified_fields(root,{'trajectory':row['path'],'raw_sha256':row['raw_sha256']},512,d.samples); rows[row['path']]=row
    actual={x.parent.relative_to(root).as_posix() for x in (root/'trajectories').glob('*/[0-9]*/record.json')}
    req(actual==set(rows),'unexpected partial benchmark records')
    return rows

def compare_pair(p,refdir,ref,root,row):
    def field(path,r): return a.verified_fields(path,{'trajectory':r['path'],'raw_sha256':r['raw_sha256']},512,a.design(p).samples)
    fd=float(np.max(np.abs(field(refdir,ref)-field(root,row))))
    sd=0.; equal=True
    for x,y in zip(ref['samples'],row['samples']):
        req(set(x)==set(y),'diagnostic keys differ')
        equal=equal and a.same(x['winding_curve'],y['winding_curve'])
        for k,v in x.items():
            if isinstance(v,(int,float)) and not isinstance(v,bool):
                req(np.isfinite(v) and np.isfinite(y[k]),'nonfinite diagnostic')
                sd=max(sd,abs(v-y[k]))
    req(fd<=1e-8 and sd<=1e-8 and equal,'512 numerical calibration failed')
    return {'field':fd,'scalar':sd,'winding_equal':equal}

class TimedResources(prod.Resources):
    def __init__(self,out,ram,disk,hours):
        super().__init__(out,ram,disk); self.deadline=time.monotonic()+hours*3600 if hours else None
    def check(self):
        return super().check() or ('admission time limit reached' if self.deadline and time.monotonic()>=self.deadline else None)

def checkpoint_run(p,out,identity,jobs,workers,resume,ram,disk,hours=0,reuse=None):
    req(workers>=1 and ram>=1.5 and disk>=10 and hours>=0,'invalid resource settings')
    d=jobs[0][0]; store=prod.Store(out,d,'all'); start=time.monotonic(); reuse=reuse or {}
    with prod.run_lock(out):
        m=out/'manifest.json'
        if m.exists(): req(resume and a.same(prod.read_json(m),identity),'resume identity mismatch')
        else:
            req(not resume and all(x.name=='.run.lock' for x in out.iterdir()),'use new output or resume')
            prod.atomic_json(m,identity)
        req(not (out/'complete.json').exists(),'already complete')
        pending=[]; copied=0
        for j in jobs:
            _,s,seed,_=j; key=pathkey(s,seed)
            if store.load(s,seed,require_raw=True) is not None: continue
            if key in reuse:
                loc,row=reuse[key]; store.commit(s,seed,row,(loc/key/'fields.npz').read_bytes()); copied+=1
            else: pending.append(j)
        print(f'{len(jobs)} total; {copied} reused this session; {len(pending)} new',flush=True)
        resources=TimedResources(out,ram,disk,hours); tag=str(time.time_ns())
        prod.atomic_json(out/'sessions'/f'{tag}-start.json',{'workers':workers,'pending':len(pending),'reused':copied,'admission_hours':hours})
        try:
            with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),initializer=prod.init_worker) as pool:
                prod.dispatch(pool,pending,workers,resources,lambda j,r,b:store.commit(j[1],j[2],r,b),'grid 512')
            rows=read_batch(p,out,identity,jobs,False)
        except BaseException as e:
            prod.atomic_json(out/'sessions'/f'{tag}-end.json',{'status':'paused_or_failed','error':repr(e),'seconds':time.monotonic()-start,**resources.report()}); raise
        req(source()==identity['runner'] and p['source']==a.normalized_source() and prod.git('rev-parse','HEAD')==identity['git_head'],'source changed during run')
        prod.atomic_json(out/'sessions'/f'{tag}-end.json',{'status':'complete','seconds':time.monotonic()-start,**resources.report()})
        prod.atomic_json(out/'complete.json',{'manifest_sha256':sha(identity),'records_sha256':sha(rows),'trajectories':len(rows),'new':len(pending),'reused_this_session':copied,'seconds_this_session':time.monotonic()-start,**resources.report()})
        print(f'COMPLETE {out}: {len(rows)} trajectories. Confirmation closed.',flush=True)

def read_batch(p,out,identity,jobs,complete=True):
    req(a.same(prod.read_json(out/'manifest.json'),identity),'batch identity mismatch')
    d=jobs[0][0]; store=prod.Store(out,d,'all'); rows={}
    for _,s,seed,_ in jobs:
        row=store.load(s,seed,require_raw=True); req(row is not None,'missing trajectory')
        a.verified_fields(out,{'trajectory':row['path'],'raw_sha256':row['raw_sha256']},512,d.samples); rows[row['path']]=row
    req({x.parent.relative_to(out).as_posix() for x in (out/'trajectories').glob('*/[0-9]*/record.json')}==set(rows),'unexpected batch records')
    if complete:
        c=prod.read_json(out/'complete.json'); req(c['manifest_sha256']==sha(identity) and c['records_sha256']==sha(rows) and c['trajectories']==len(rows),'completion mismatch')
    return rows

def calibration_jobs(p): return [j for j in a.jobs_for(p,512,1,0,True)[1] if j[2]==42]

def calibrate(p,local,reference,out,workers,resume,ram,disk):
    env,head=host(p); ref=bench_rows(p,reference); old=bench_rows(p,local,env,True)
    # Compare ALL existing local cases; at least the fixed seed-42 block is required.
    for k,row in old.items(): compare_pair(p,reference,ref[k],local,row)
    jobs=calibration_jobs(p)
    ident={'kind':'calibration','plan':sha(p),'runner':source(),'git_head':head,'environment':env,'reference':sha(prod.read_json(reference/'complete.json')),'old_manifest':sha(prod.read_json(local/'manifest.json')),'old_rows':sha(old)}
    checkpoint_run(p,out,ident,jobs,workers,resume,ram,disk,reuse={k:(local,r) for k,r in old.items()})
    for k,row in read_batch(p,out,ident,jobs).items(): compare_pair(p,reference,ref[k],out,row)
    print('512 CALIBRATION PASSED; fixed seed 42 block and all available old benchmark cases agree.',flush=True)

def calibration(p,local,reference,short,env,head):
    ref=bench_rows(p,reference); old=bench_rows(p,local,env,True); report={}; reuse={}
    for k,row in old.items(): report[k]=compare_pair(p,reference,ref[k],local,row); reuse[k]=(local,row)
    refid=sha(prod.read_json(reference/'complete.json'))
    if short is not None:
        m=prod.read_json(short/'manifest.json'); expected={'kind':'calibration','plan':sha(p),'runner':source(),'git_head':head,'environment':env,'reference':refid,'old_manifest':sha(prod.read_json(local/'manifest.json')),'old_rows':sha(old)}
        for k,row in read_batch(p,short,expected,calibration_jobs(p)).items(): report[k]=compare_pair(p,reference,ref[k],short,row); reuse[k]=(short,row)
    req({pathkey(j[1],j[2]) for j in calibration_jobs(p)}<=set(report),'need complete seed-42 calibration block')
    return {'reference':refid,'cases':report,'local_old_manifest':sha(prod.read_json(local/'manifest.json')),'local_old_rows':sha(old),'short_completion':sha(prod.read_json(short/'complete.json')) if short else None},reuse

def seed_jobs(p,q,seed):
    req(seed in a.TRAIN_SEEDS,'reserved or unknown seed')
    d=replace(a.design(p),grid=512); ss=a.schedules(p)
    return [(d,s,seed,True) for s in sorted({ss[k] for k in q['labels']},key=a.schedule_id)]

def run(p,q,seed,local,reference,short,out,workers,resume,ram,disk,hours):
    env,head=host(p); cal,reuse=calibration(p,local,reference,short,env,head)
    ident={'kind':'production','plan':sha(p),'selection':sha(q),'seed':seed,'runner':source(),'git_head':head,'environment':env,'calibration':cal}
    checkpoint_run(p,out,ident,seed_jobs(p,q,seed),workers,resume,ram,disk,hours,reuse)

def collect(p,f,q,paths,coarse_paths,out):
    req(len(paths)==8 and len(coarse_paths)==3,'require eight seed batches and three original 256 shards')
    rows={}; loc={}; refs=set(); heads=set(); seeds=set(); manifests=[]
    for path in paths:
        m=prod.read_json(path/'manifest.json'); seed=m['seed']; req(seed not in seeds,'duplicate seed batch'); seeds.add(seed)
        req(m['kind']=='production' and m['plan']==sha(p) and m['selection']==sha(q) and m['runner']==source() and a.numerical_env(m['environment'])==p['training_env'],'batch provenance mismatch')
        cal=m['calibration']; req({pathkey(j[1],j[2]) for j in calibration_jobs(p)}<=set(cal['cases']) and all(0<=r['field']<=1e-8 and 0<=r['scalar']<=1e-8 and r['winding_equal'] is True for r in cal['cases'].values()),'invalid calibration report')
        refs.add(cal['reference']); heads.add(m['git_head']); manifests.append(m)
        b=read_batch(p,path,m,seed_jobs(p,q,seed)); req(not set(b)&set(rows),'duplicate trajectory'); rows.update(b); loc.update({k:path for k in b})
    req(seeds==set(a.TRAIN_SEEDS) and len(refs)==len(heads)==1,'inconsistent campaign')
    coarse={}; coarse_loc={}; seen=set()
    for path in coarse_paths:
        m=prod.read_json(path/'manifest.json'); i=m['index']; req(i not in seen,'duplicate 256 shard'); seen.add(i)
        req(any(a.same(m,x) for x in f['manifests']),'256 manifest differs from frozen collection')
        b=a.read_run(p,path,256,3,i,False); req(not set(b)&set(coarse),'duplicate 256 trajectory'); coarse.update(b); coarse_loc.update({k:path for k in b})
    req(len(coarse)==520 and seen=={0,1,2},'incomplete 256 data')
    d=replace(a.design(p),grid=512); ss=a.schedules(p); rr={seed:rows[pathkey(ss['no_field'],seed)] for seed in d.seeds}
    dc=replace(d,grid=256); cr={seed:coarse[pathkey(ss['no_field'],seed)] for seed in d.seeds}
    for k in q['labels']:
        recomputed=a.aggregate(ss[k],{seed:coarse[pathkey(ss[k],seed)] for seed in d.seeds},cr,dc)
        # Verify original scientific summaries independent of stored result.
        def equal(x,y):
            if isinstance(x,dict): return set(x)==set(y) and all(equal(v,y[k]) for k,v in x.items())
            if isinstance(x,(list,tuple)): return len(x)==len(y) and all(equal(v,w) for v,w in zip(x,y))
            if isinstance(x,float): return np.isfinite(y) and abs(x-y)<=TIE
            return x==y
        req(equal(recomputed,f['results'][k]),'256 aggregate differs from raw records')
    result={k:a.aggregate(ss[k],{seed:rows[pathkey(ss[k],seed)] for seed in d.seeds},rr,d) for k in q['labels']}
    grids={}; contrasts={}
    for k,v in result.items():
        grids[k]=[]
        for x,y in zip(f['results'][k]['cases'],v['cases']):
            key=y['trajectory']; req(x['seed']==y['seed'] and x['trajectory']==key and coarse[key]['raw_sha256']==x['raw_sha256'],'256/512 case mismatch')
            grids[k].append({'seed':x['seed'],**a.grid_comparison(a.verified_fields(coarse_loc[key],x,256,d.samples),a.verified_fields(loc[key],y,512,d.samples),x,y)})
    for k in result:
        if not k.startswith('topology_aware_'): continue
        for l in result:
            if not (l.startswith('classical_') or l in ('static','pulse','delayed','ramp_hold_decay')): continue
            contrasts[l+'__vs__'+k]=[{'seed':x['seed'],**contrast(x['topology_score'],y['topology_score'],u['topology_score'],v['topology_score'])} for x,y,u,v in zip(f['results'][l]['cases'],result[l]['cases'],f['results'][k]['cases'],result[k]['cases'])]
    prod.write_checked(out,{'status':'development_only','confirmation_gate':'closed','selection':q,'manifests':manifests,'trajectories':len(rows),'results':result,'grid_comparisons':grids,'contrasts':contrasts,'tie_guard':TIE})

def main():
    ap=argparse.ArgumentParser(description=__doc__); sub=ap.add_subparsers(dest='cmd',required=True)
    for name in ('select','calibrate','run','collect'):
        c=sub.add_parser(name); c.add_argument('--plan',type=Path,required=True); c.add_argument('--output',type=Path,required=True)
        if name!='calibrate': c.add_argument('--fine256',type=Path,required=True)
        if name in ('run','collect'): c.add_argument('--selection',type=Path,required=True)
        if name in ('run','calibrate'):
            c.add_argument('--local-benchmark',type=Path,required=True); c.add_argument('--reference-benchmark',type=Path,required=True); c.add_argument('--workers',type=int,default=1); c.add_argument('--resume',action='store_true'); c.add_argument('--min-ram-gib',type=float,default=1.5); c.add_argument('--min-disk-gib',type=float,default=10)
        if name=='run': c.add_argument('--seed',type=int,required=True); c.add_argument('--short-calibration',type=Path); c.add_argument('--admission-hours',type=float,default=0)
        if name=='collect': c.add_argument('--outputs',type=Path,nargs='+',required=True); c.add_argument('--coarse-outputs',type=Path,nargs='+',required=True)
    x=ap.parse_args(); out=prod.validate_output(x.output)
    try:
        if x.cmd=='select':
            p=a.load_plan(x.plan); f=prod.read_checked(x.fine256); q=select(p,f); prod.write_checked(out,q); print(q['labels']); print(f'{len(seed_jobs(p,q,42))*8} unique 512 jobs; confirmation closed')
        elif x.cmd=='calibrate': calibrate(a.load_plan(x.plan),x.local_benchmark,x.reference_benchmark,out,x.workers,x.resume,x.min_ram_gib,x.min_disk_gib)
        else:
            p,f,q=checked_inputs(x.plan,x.fine256,x.selection)
            if x.cmd=='run': run(p,q,x.seed,x.local_benchmark,x.reference_benchmark,x.short_calibration,out,x.workers,x.resume,x.min_ram_gib,x.min_disk_gib,x.admission_hours)
            else: collect(p,f,q,x.outputs,x.coarse_outputs,out)
    except prod.Paused as e: print(f'STOPPED: {e}; checkpoints preserved',file=sys.stderr); return 2
    return 0

if __name__=='__main__': raise SystemExit(main())
