"""Phase 7A: fixed 40-seed follow-up, separate from completed Phase 6G.
Reuse the validated solver, field checks and diagnostic functions; never optimize.
"""
from __future__ import annotations
import argparse, shutil, sys, tempfile, time
from dataclasses import asdict, replace
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from refinement import phase6g_confirmation as g
from refinement import phase6g_preflight as pre
from scripts import phase5d_production as prod
from refinement import phase6a as a
from refinement import phase6d as diag
from optimization.scale_study import SearchDesign
from scripts.phase5c_refine import grid_comparison
import numpy as np

PROTOCOL=ROOT/'configs/phase7a_protocol.json'
SEEDS=tuple(range(140,180))
ALLOCATION={'ryzen2':tuple(range(140,162)), 'intel':tuple(range(162,180))}
ROLES=tuple(ALLOCATION)
TIMES=g.TIMES
TOL=g.TOL
PARENT_RESULT='c56259f0a2573cf4ecd699666892a74fc9b49d4dd613d9ba6a8d0ac1cd701f7d'
PARENT_FROZEN='5766344c6523c49333c9ebbe79b5878bf4a5f0007e3de56ce2bdc3544ff17624'
PARENT_AUTH='b56051d289bdb6b6c84e5dbe333f36ac43a2d6d38fb28048475d3fb01caa2ed1'
sha=g.sha
require=g.require
metrics=g.metrics
integrate=g.integrate
alternate=g.alternate
summaries=g.summaries
temporal=g.temporal
case_path=g.case_path

def runner_hash(): return g.normhash(Path(__file__))

def load_frozen():
    parent,pf=g.load_frozen()
    f=prod.read_checked(PROTOCOL)
    expected={'status':'fixed_followup_after_phase6g','parent_frozen_sha256':PARENT_FROZEN,
              'parent_authorization_sha256':PARENT_AUTH,'parent_result_sha256':PARENT_RESULT,
              'runner_sha256':runner_hash(),'seeds':list(SEEDS),
              'allocation':{k:list(v) for k,v in ALLOCATION.items()},
              'labels':['no_field',*parent['primary_pair']], 'grids':[256,512],
              'count':240,'half_timestep_jobs':0,'bootstrap_resamples':100000,
              'bootstrap_rng_seed':7102026,'quantiles':[.025,.975],
              'inference':'new 40 only: both lower bounds >0 and all primary numerical/envelope screens pass; pooled 80 descriptive only; no interim looks or adaptive extension'}
    require(sha(pf)==PARENT_FROZEN and f==expected,'follow-up protocol mismatch')
    p={**parent,'schedules':{l:parent['schedules'][l] for l in f['labels']},'seeds':list(SEEDS),
       'half_timestep':{**parent['half_timestep'],'seeds':[]}}
    return p,f

def load_authorized():
    parent,pf,u,env,head=g.load_authorized()
    require(sha(u)==PARENT_AUTH and sha(pf)==PARENT_FROZEN,'parent authorization mismatch')
    p,f=load_frozen()
    for path in (PROTOCOL,Path(__file__)):
        prod.git('ls-files','--error-unmatch',str(path.relative_to(ROOT)).replace('\\','/'))
    return p,f,u,env,head

def jobs(p,role):
    require(role in ROLES,'invalid compute role')
    return [(s,l,n,'nominal') for s in ALLOCATION[role] for n in (256,512) for l in ['no_field',*p['primary_pair']]]

def cfg_for(p,job):
    seed,label,grid,mode=job
    require(seed in SEEDS and label in p['schedules'] and grid in (256,512) and mode=='nominal','not a frozen follow-up job')
    # Original configuration factory; only seed differs, no optimizer access.
    return replace(g.cfg_for(p,(100,label,grid,mode)),seed=seed)

def audit(roots):
    r=pre.scan(roots)
    hits=sorted(set(r['explicit_seeds_seen']) & set(SEEDS))
    require(not hits,f'new seeds already present in scan: {hits}')
    require(not r['read_errors'] and not r['archives_not_inspected'],f'unclear scan: {r["read_errors"]}; archives: {r["archives_not_inspected"]}')
    return r

def initial_scan(root,role,ident):
    r=audit([ROOT/'runs'])
    n=len(ALLOCATION[role])*3
    raw=49*8*n*(256*257+512*513)/prod.GIB
    free=shutil.disk_usage(root).free/prod.GIB
    require(free>=1.25*raw+10,f'need {1.25*raw+10:.2f} GiB free, found {free:.2f}')
    return {'identity_sha256':sha(ident),'scan':r,'free_gib':free,'recommended_free_gib':1.25*raw+10,'team_attests_seeds_140_179_unused':True}

def validate_scan(report,ident):
    require(report['identity_sha256']==sha(ident) and report['team_attests_seeds_140_179_unused'] is True and report['free_gib']>=report['recommended_free_gib'] and not (set(report['scan']['explicit_seeds_seen']) & set(SEEDS)) and not report['scan']['read_errors'] and not report['scan']['archives_not_inspected'],'invalid preflight')

def read_case(root,p,job,replay=False):
    path=case_path(root,job); r=prod.read_checked(path/'record.json')
    require(r['job']==list(job) and a.same(r['config'],asdict(cfg_for(p,job))), 'checkpoint case/config mismatch')
    require(r['raw_bytes']==(path/'fields.npz').stat().st_size,'raw length mismatch')
    fields=a.verified_fields(path,{'trajectory':'.','raw_sha256':r['raw_sha256']},job[2],49)
    require(fields.dtype==np.float64,'unexpected field precision')
    require(len(r['samples'])==len(r['state_diagnostics'])==49 and np.array_equal([x['time'] for x in r['samples']],TIMES),'invalid observations')
    require(all(set(v)=={'kinetic_energy','magnetic_energy','enstrophy','max_divergence','max_magnetic_divergence','active_b_field'} for v in r['state_diagnostics']),'invalid state diagnostics')
    prod.canonical(r) # rejects nonfinite diagnostic values
    if replay: diag.close(metrics(fields,SearchDesign(grid=job[2],samples=49)),r['samples'])
    return r,fields


def publish(root,p,job):
    path=case_path(root,job); path.parent.mkdir(parents=True,exist_ok=True)
    require(not path.exists(),'refusing to overwrite case')
    row,raw=integrate(cfg_for(p,job),SearchDesign(grid=job[2],samples=49))
    row.update(job=list(job),raw_bytes=len(raw),raw_sha256=prod.digest(raw))
    stage=Path(tempfile.mkdtemp(prefix='.pending-',dir=path.parent))
    prod.atomic_bytes(stage/'fields.npz',raw); prod.write_checked(stage/'record.json',row)
    require(not path.exists(),'refusing to overwrite case'); stage.rename(path)


def identity(p,f,u,env,head,role):
    return {'role':role,'status':'phase7a_followup','frozen_sha256':sha(f),'authorization_sha256':sha(u),
            'runner_sha256':runner_hash(),'git_head':head,'environment':env,'jobs':[list(j) for j in jobs(p,role)],
            'team_attests_seeds_140_179_unused':True}

def expected_records(root,p,role):
    expected={case_path(root,j)/'record.json' for j in jobs(p,role)}
    actual=set((root/'cases').glob('seed-*/*/*/record.json'))
    require(actual==expected,'missing or unexpected completed cases')
    return expected


def execute(role,root,attest=False):
    require(attest,"confirm seeds 140–179 unused with --attest-unused")
    p,f,u,env,head=load_authorized(); root=prod.validate_output(root)
    require(role in ROLES and root.name==role and root.parent.name=='phase7a','use dedicated phase7a/role directory')
    ident=identity(p,f,u,env,head,role); todo=jobs(p,role)
    with prod.run_lock(root):
        m=root/'manifest.json'
        if m.exists(): require(a.same(prod.read_checked(m),ident),'resume identity mismatch')
        else:
            require(all(x.name in ('.run.lock','preflight.json') for x in root.iterdir()),'unexpected output contents')
            scan=root/'preflight.json'
            if not scan.exists(): prod.write_checked(scan,initial_scan(root,role,ident))
            prod.write_checked(m,ident)
        scan_report=prod.read_checked(root/'preflight.json')
        validate_scan(scan_report,ident)
        records={}; resources=prod.Resources(root,1.5,10)
        for i,j in enumerate(todo,1):
            path=case_path(root,j)
            if not path.exists():
                reason=resources.check()
                if reason: raise prod.Paused(reason)
                print(f'{i}/{len(todo)} start {j}',flush=True)
                try: publish(root,p,j)
                except BaseException as e:
                    prod.write_checked(root/'failures'/f'{time.time_ns()}.json',{'job':list(j),'error':repr(e)})
                    raise
            r,fields=read_case(root,p,j)
            del fields
            records[path.relative_to(root).as_posix()]=sha(r)
            print(f'{i}/{len(todo)} checkpoint verified',flush=True)
        expected_records(root,p,role)
        require(load_frozen()==(p,f) and prod.read_checked(g.AUTH)==u and runner_hash()==ident['runner_sha256'] and prod.git('rev-parse','HEAD')==head and not prod.git('status','--porcelain'),'source changed during execution')
        complete={'manifest_sha256':sha(ident),'record_hashes':records,'count':len(records),'preflight_sha256':sha(scan_report)}
        dest=root/'complete.json'
        if dest.exists(): require(prod.read_checked(dest)==complete,'completion mismatch')
        else: prod.write_checked(dest,complete)
        print(f'COMPLETE {role}: {len(records)} cases. No interim inference.',flush=True)


def verify_shard(root,p,f,u,role):
    m=prod.read_checked(root/'manifest.json'); done=prod.read_checked(root/'complete.json')
    require(m==identity(p,f,u,m['environment'],m['git_head'],role),'shard identity mismatch')
    require(a.numerical_env(m['environment'])==p['environment'],'shard environment mismatch')
    require(done['manifest_sha256']==sha(m) and done['count']==len(jobs(p,role)),'shard completion mismatch')
    scan=prod.read_checked(root/'preflight.json')
    validate_scan(scan,m)
    require(done['preflight_sha256']==sha(scan),'preflight checksum mismatch')
    expected_records(root,p,role)
    hashes={}
    for j in jobs(p,role):
        path=case_path(root,j); r=prod.read_checked(path/'record.json')
        require(r['job']==list(j) and a.same(r['config'],asdict(cfg_for(p,j))),'invalid case identity')
        hashes[path.relative_to(root).as_posix()]=sha(r)
    require(hashes==done['record_hashes'],'record coverage/hash mismatch')
    return m


def analyze_seed(root,p,seed):
    labels=list(p['schedules']); out={}
    refs={}
    for grid,mode in ((256,'nominal'),(512,'nominal'),(512,'half')):
        if mode=='half' and seed not in p['half_timestep']['seeds']: continue
        r,fields=read_case(root,p,(seed,'no_field',grid,mode)); del fields
        refs[grid,mode]=r['samples'][-1]['width_normalized']
    for label in labels:
        row={}; fs={}
        for grid in (256,512):
            r,fields=read_case(root,p,(seed,label,grid,'nominal'),replay=True)
            d=SearchDesign(grid=grid,samples=49); key=str(grid)
            row[key]={'summary':summaries(r,refs[grid,'nominal'],d),'raw_sha256':r['raw_sha256'],
                      'state_max':{k:max(v[k] for v in r['state_diagnostics']) for k in ('max_divergence','max_magnetic_divergence')}}
            fs[grid]=fields
        s=row['256']['summary']['25']; t=row['512']['summary']['25']
        row['grid']=grid_comparison(fs[256][::2],fs[512][::2],s,t)
        row['alternate']={'primary':t['topology_score'],'time49':row['512']['summary']['49']['topology_score'],**alternate(fs[512],p)}
        row['diagnostic_pass']={k:abs(row['alternate'][k]-t['topology_score'])<=.025 for k in ('time49','threshold65','observation512')}
        if seed in p['half_timestep']['seeds'] and label in p['half_timestep']['labels']:
            r,fields=read_case(root,p,(seed,label,512,'half'),replay=True)
            h=summaries(r,refs[512,'half'],SearchDesign(grid=512,samples=49))
            row['half']={'summary':h,'raw_sha256':r['raw_sha256'],'comparison25':temporal(fs[512][::2],fields[::2],t,h['25']),
                         'comparison49':temporal(fs[512],fields,row['512']['summary']['49'],h['49'])}
            del fields
        del fs
        out[label]=row
    return out


def interval(v,idx):
    v=np.asarray(v,dtype=float)
    require(np.all(np.isfinite(v)),'nonfinite contrast')
    return {'mean':float(v.mean()),'interval':np.quantile(v[idx].mean(axis=1),[.025,.975],method='linear').tolist(),
            'wins':int(np.sum(v>TOL)),'ties':int(np.sum(np.abs(v)<=TOL)),'losses':int(np.sum(v< -TOL)), 'paired_values':v.tolist()}

def contrasts(p,rows,seeds):
    C,T=p['primary_pair']
    def v(s,l,n): return rows[s][l][str(n)]['summary']['25']['topology_score']
    d=np.array([v(s,C,512)-v(s,T,512) for s in seeds]); S=np.array([abs(v(s,C,512)-v(s,C,256))+abs(v(s,T,512)-v(s,T,256)) for s in seeds])
    return d,S

def infer(p,rows,parent):
    require(set(rows)==set(SEEDS) and all(set(r)==set(p['schedules']) for r in rows.values()),'requires all 40 new seeds and all three schedules')
    d,S=contrasts(p,rows,SEEDS)
    old={int(k):v for k,v in parent['rows'].items()}
    require(set(old)==set(range(100,140)),'parent seed coverage')
    od,oS=contrasts(p,old,range(100,140))
    for k,x in [('raw',od),('sensitivity_adjusted',od-oS)]:
        require(np.allclose(x,parent['inference']['primary'][k]['paired_values'],rtol=0,atol=1e-12),'parent contrast mismatch')
    def estimates(d,S):
        idx=np.random.Generator(np.random.PCG64(7102026)).integers(0,len(d),size=(100000,len(d)))
        return {'raw':interval(d,idx),'sensitivity_adjusted':interval(d-S,idx),'observed_sensitivity':S.tolist()}
    new=estimates(d,S); pooled=estimates(np.r_[od,d],np.r_[oS,S]); screens={}
    for l in p['schedules']:
        screens[l]={'grid_failures':[s for s in SEEDS if not all(rows[s][l]['grid']['passed'].values())],
                    'diagnostic_failures':[s for s in SEEDS if not all(rows[s][l]['diagnostic_pass'].values())],
                    'envelope_failures':[s for s in SEEDS if any(rows[s][l][n]['summary'][k]['violation']>TOL for n in ('256','512') for k in ('25','49'))]}
    C,T=p['primary_pair']; idx=np.random.Generator(np.random.PCG64(7102026)).integers(0,40,size=(100000,40))
    scales={k:interval([rows[s][C]['alternate'][k]-rows[s][T]['alternate'][k] for s in SEEDS],idx) for k in rows[SEEDS[0]][C]['alternate']}
    numerical=not any(v for x in screens.values() for v in x.values())
    stats=all(new[k]['interval'][0]>0 for k in ('raw','sensitivity_adjusted'))
    return {'new_40_primary':new,'pooled_80_descriptive_only':pooled,'original_40_primary':parent['inference']['primary'],
            'new_statistical_pass':stats,'new_numerical_and_envelope_pass':numerical,'new_replication_pass':stats and numerical,
            'screens':screens,'exploratory_scale_contrasts':scales,
            'schedule_means_new':{l:float(np.mean([rows[s][l]['512']['summary']['25']['topology_score'] for s in SEEDS])) for l in p['schedules']},
            'pooled_intervals_not_sequentially_adjusted':True}

def load_parent(path):
    parent=prod.read_checked(path)
    require(sha(parent)==PARENT_RESULT,'original Phase 6G result checksum mismatch')
    return parent

def collect(base,out,parent_path):
    parent=load_parent(parent_path)
    p,f,u,env,head=load_authorized(); out=prod.validate_output(out); require(out.name=="analysis" and out.parent.name=="phase7a","use phase7a/analysis output")
    manifests={role:verify_shard(base/role,p,f,u,role) for role in ROLES}
    require(not any(out== (base/r).resolve() or out.is_relative_to((base/r).resolve()) for r in ROLES),'analysis output must be separate from raw shards')
    require(len({m['git_head'] for m in manifests.values()})==1 and next(iter(manifests.values()))['git_head']==head,'collection source commit mismatch')
    ident={'frozen_sha256':sha(f),'authorization_sha256':sha(u),'runner_sha256':runner_hash(),'git_head':head,'environment':env,'parent_result_sha256':PARENT_RESULT,'shards':{k:sha(v) for k,v in manifests.items()},'completions':{k:sha(prod.read_checked(base/k/'complete.json')) for k in ROLES}}
    with prod.run_lock(out):
        m=out/'manifest.json'
        if m.exists(): require(prod.read_checked(m)==ident,'collection resume identity mismatch')
        else:
            require(all(x.name=='.run.lock' for x in out.iterdir()),'unexpected collection output')
            prod.write_checked(m,ident)
        rows={}
        for role in ROLES:
            for seed in ALLOCATION[role]:
                path=out/f'seed-{seed}.json'
                # Replay each case on initial collection; on resume verify source bytes
                # against recorded hashes before accepting a previously computed seed.
                if path.exists():
                    cached=prod.read_checked(path); require(cached['identity']==ident and cached['seed']==seed,'analysis checkpoint mismatch')
                    for j in jobs(p,role):
                        if j[0]==seed: read_case(base/role,p,j)
                    rows[seed]=cached['rows']
                else:
                    rows[seed]=analyze_seed(base/role,p,seed)
                    prod.write_checked(path,{'identity':ident,'seed':seed,'rows':rows[seed]})
                print(f'Collected seed {len(rows)}/40',flush=True)
        result={'identity':ident,'rows':rows,'inference':infer(p,rows,parent)}
        require(load_frozen()==(p,f) and prod.read_checked(g.AUTH)==u and runner_hash()==ident['runner_sha256'] and prod.git('rev-parse','HEAD')==head and not prod.git('status','--porcelain'),'source changed during collection')
        dest=out/'result.json'
        if dest.exists(): require(a.same(prod.read_checked(dest),result),'existing analysis differs')
        else: prod.write_checked(dest,result)
        print(f'COMPLETE {dest}',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__); sub=parser.add_subparsers(dest='cmd',required=True)
    sub.add_parser('validate')
    a=sub.add_parser('audit'); a.add_argument('--root',type=Path,action='append',required=True)
    r=sub.add_parser('run'); r.add_argument('--role',choices=ROLES,required=True); r.add_argument('--output',type=Path,required=True); r.add_argument('--attest-unused',action='store_true')
    c=sub.add_parser('collect'); c.add_argument('--base',type=Path,required=True); c.add_argument('--output',type=Path,required=True); c.add_argument('--parent-result',type=Path,required=True)
    x=parser.parse_args()
    if x.cmd=='validate':
        p,f=load_frozen(); print(f'Phase 7A {sha(f)}; jobs {sum(len(jobs(p,r)) for r in ROLES)}; no simulations executed')
    elif x.cmd=='audit':
        r=audit([p.resolve() for p in x.root]); print(f'Audit clear: {r["counts"]}; explicit seeds {r["explicit_seeds_seen"]}')
    elif x.cmd=='run': execute(x.role,x.output,x.attest_unused)
    else: collect(x.base,x.output,x.parent_result)

if __name__=='__main__': main()
