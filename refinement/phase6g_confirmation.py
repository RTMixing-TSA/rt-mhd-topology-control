"""Phase 6G confirmation runner; no optimizer access. Authorization required."""
from __future__ import annotations
import argparse
import io
import sys
import tempfile
import time
from dataclasses import asdict, replace
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# Import preflight before numerical libraries (sets all thread limits).
from refinement import phase6g_preflight as pre
from scripts import phase5d_production as prod
from refinement import phase6a as a
from refinement import phase6d as diag
from optimization.controlled_study import Schedule, summarize
from optimization.scale_study import SearchDesign, sample_metrics
from solver_interface.mhd_solver import MHDConfig, MHDSolver
from scripts.phase5c_refine import grid_comparison
from topology_analysis.scale_topology import scale_score
import numpy as np

FROZEN = ROOT/'configs/phase6g_frozen_protocol.json'
# This stage is deliberately not an authorization. A later reviewed, committed
# authorization must pin this exact frozen protocol and runner.
AUTH = ROOT/'configs/phase6g_execution_authorization.json'
ROLES = ('ryzen2', 'intel')
TIMES = np.linspace(0, 1, 49)
TOL = 1e-12


def sha(x): return prod.digest(prod.canonical(x))
def require(ok, msg): a.require(ok, msg)
def runner_hash(): return prod.digest(Path(__file__).read_bytes().replace(b'\r\n', b'\n'))
def normhash(path): return prod.digest(path.read_bytes().replace(b'\r\n', b'\n'))


def load_frozen():
    p = pre.validate_draft()
    f = prod.read_checked(FROZEN)
    require(f['draft_sha256']==pre.DRAFT_SHA and f['runner_sha256']==runner_hash(), 'frozen protocol/runner mismatch')
    require(f['status']=='frozen_pending_execution_authorization', 'incorrect protocol status')
    require(f['auxiliary_source']=={str(Path(m.__file__).relative_to(ROOT)).replace('\\','/'):normhash(Path(m.__file__)) for m in (pre,diag)}, 'auxiliary source mismatch')
    for role, data in f['preflight'].items():
        r = data['payload']
        require(sha(r)==data['sha256'] and r['role']==role and r['draft_sha256']==pre.DRAFT_SHA, 'preflight identity mismatch')
        require(r['clean_tree'] and r['environment_match'] and r['environment']==p['environment'] and r['storage_recommended_met'], 'preflight not clear')
        require(not any(r['scan'][k] for k in ('candidate_seed_hits','read_errors','archives_not_inspected')), 'preflight scan not clear')
        require(r['storage']==pre.storage(p,role), 'allocation mismatch')
    require(set(f['preflight'])==set(pre.ALLOCATION) and len({r['payload']['git_head'] for r in f['preflight'].values()})==1, 'preflight coverage/commit mismatch')
    return p,f


def load_authorized():
    p,f = load_frozen()
    require(AUTH.is_file(), 'confirmation CLOSED: reviewed authorization missing')
    u = prod.read_checked(AUTH)
    require(u=={'status':'execution_authorized','frozen_sha256':sha(f),'runner_sha256':runner_hash(),
                'draft_sha256':pre.DRAFT_SHA,'team_attests_seeds_100_139_unused':True}, 'invalid execution authorization')
    require(not prod.git('status','--porcelain'), 'commit all source before executing')
    # Both committed files must be tracked, not merely present on disk.
    for path in (FROZEN,AUTH):
        prod.git('ls-files','--error-unmatch',str(path.relative_to(ROOT)).replace('\\','/'))
    env = prod.environment()
    require(a.numerical_env(env)==p['environment'], 'numerical environment mismatch')
    return p,f,u,env,prod.git('rev-parse','HEAD')


def jobs(p,role):
    require(role in ROLES,'only compute roles allowed')
    labels=p['references']+p['primary_pair']+p['original_winners']['classical']+p['original_winners']['topology_aware']
    return [(seed,label,grid,mode) for seed in pre.ALLOCATION[role]
            for grid,mode in ((256,'nominal'),(512,'nominal'),(512,'half'))
            for label in labels if mode=='nominal' or (seed in p['half_timestep']['seeds'] and label in p['half_timestep']['labels'])]


def cfg_for(p,job):
    seed,label,grid,mode=job
    require(seed in pre.SEEDS and label in p['schedules'] and grid in p['grids'] and mode in ('nominal','half'), 'not a frozen confirmation case')
    require(mode!='half' or (grid==512 and seed in p['half_timestep']['seeds'] and label in p['half_timestep']['labels']), 'unplanned half step')
    v=p['schedules'][label]; s=Schedule(v['kind'],v['amplitude'],tuple(v['nodes']))
    # Same fields and defaults as phase5c_search.config. No training guard bypass.
    return MHDConfig(resolution=(grid,grid+1),atwood_number=.1,seed=seed,b_field_strength=s.peak,
                     b_field_schedule=s.kind,custom_schedule_nodes=s.nodes if s.kind=='custom' else None,
                     time_steps=80 if mode=='half' else 40,cfl=.1 if mode=='half' else .2,
                     t_end=1.,reynolds_number=1200.,peclet_number=1200.,magnetic_prandtl=1.)


def metrics(fields,d):
    return [sample_metrics(c,t,d) for c,t in zip(fields,TIMES)]


def integrate(cfg,d):
    """Shared integration helper; tests call it only with a development seed."""
    solver=MHDSolver(cfg); fields=[]; states=[]; start=last=time.monotonic()
    for i,t in enumerate(TIMES):
        fields.append(solver.generate_density_field(float(t)))
        states.append(solver.get_state_diagnostics())
        if time.monotonic()-last>=60:
            print(f'  observation {i+1}/49',flush=True); last=time.monotonic()
    fields=np.stack(fields)
    samples=metrics(fields,d)
    buf=io.BytesIO(); np.savez_compressed(buf,times=TIMES,fields=fields)
    return {'config':asdict(cfg),'samples':samples,'state_diagnostics':states,'seconds':time.monotonic()-start},buf.getvalue()


def case_path(root,job):
    seed,label,grid,mode=job
    return root/'cases'/f'seed-{seed}'/f'{grid}-{mode}'/label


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
    return {'role':role,'status':'independent_confirmation','frozen_sha256':sha(f),'authorization_sha256':sha(u),
            'runner_sha256':runner_hash(),'git_head':head,'environment':env,'jobs':[list(j) for j in jobs(p,role)]}


def expected_records(root,p,role):
    expected={case_path(root,j)/'record.json' for j in jobs(p,role)}
    actual=set((root/'cases').glob('seed-*/*/*/record.json'))
    require(actual==expected,'missing or unexpected completed cases')
    return expected


def execute(role,root):
    p,f,u,env,head=load_authorized(); root=prod.validate_output(root)
    require(role in ROLES and root.name==role,'use dedicated role directory')
    ident=identity(p,f,u,env,head,role); todo=jobs(p,role)
    with prod.run_lock(root):
        m=root/'manifest.json'
        if m.exists(): require(a.same(prod.read_checked(m),ident),'resume identity mismatch')
        else:
            require(all(x.name=='.run.lock' for x in root.iterdir()),'unexpected output contents')
            prod.write_checked(m,ident)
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
        require(load_frozen()==(p,f) and prod.read_checked(AUTH)==u and runner_hash()==ident['runner_sha256'] and prod.git('rev-parse','HEAD')==head and not prod.git('status','--porcelain'),'source changed during execution')
        complete={'manifest_sha256':sha(ident),'record_hashes':records,'count':len(records)}
        dest=root/'complete.json'
        if dest.exists(): require(prod.read_checked(dest)==complete,'completion mismatch')
        else: prod.write_checked(dest,complete)
        print(f'COMPLETE {role}: {len(records)} cases. No interim inference.',flush=True)


def verify_shard(root,p,f,u,role):
    m=prod.read_checked(root/'manifest.json'); done=prod.read_checked(root/'complete.json')
    require(m==identity(p,f,u,m['environment'],m['git_head'],role),'shard identity mismatch')
    require(a.numerical_env(m['environment'])==p['environment'],'shard environment mismatch')
    require(done['manifest_sha256']==sha(m) and done['count']==len(jobs(p,role)),'shard completion mismatch')
    expected_records(root,p,role)
    hashes={}
    for j in jobs(p,role):
        path=case_path(root,j); r=prod.read_checked(path/'record.json')
        require(r['job']==list(j) and a.same(r['config'],asdict(cfg_for(p,j))),'invalid case identity')
        hashes[path.relative_to(root).as_posix()]=sha(r)
    require(hashes==done['record_hashes'],'record coverage/hash mismatch')
    return m


def alternate(fields,p):
    out={}
    for name,(grid,sigma,conn,n) in p['alternate_diagnostics'].items():
        if name=='primary': continue
        vals=[scale_score(c,np.linspace(.1,.9,n),grid=grid,sigma=sigma,connectivity=conn)[0] for c in fields[::2]]
        out[name]=float(np.trapezoid(vals,TIMES[::2]))
    return out


def summaries(r,ref,d):
    return {str(n):summarize(r['samples'][::step],d.physical_design(),ref) for n,step in ((25,2),(49,1))}


def temporal(x,y,s,t):
    rms=np.sqrt(np.mean((x-y)**2,axis=(1,2)))
    w=abs(s['final_width_normalized']-t['final_width_normalized']); q=abs(s['topology_score']-t['topology_score'])
    return {'max_field_rms':float(max(rms)),'max_abs':float(np.max(np.abs(x-y))),'width_difference':w,'topology_difference':q,
            'passed':bool(max(rms)<=.03 and w<=.02 and q<=.025)}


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


def infer(p,rows):
    require(set(rows)==set(pre.SEEDS),'inference requires every frozen seed')
    labels=set(p['schedules']); require(all(set(v)==labels for v in rows.values()),'incomplete label coverage')
    def val(seed,label,grid='512',n='25'): return rows[seed][label][grid]['summary'][n]['topology_score']
    seeds=pre.SEEDS; C,T=p['primary_pair']
    def diff(c,t,grid='512'): return np.array([val(s,c,grid)-val(s,t,grid) for s in seeds])
    delta=diff(C,T); sens=np.array([abs(val(s,C)-val(s,C,'256'))+abs(val(s,T)-val(s,T,'256')) for s in seeds])
    idx=np.random.Generator(np.random.PCG64(6102026)).integers(0,len(seeds),size=(100000,len(seeds)))
    def interval(v,quantiles):
        return {'mean':float(np.mean(v)),'interval':np.quantile(v[idx].mean(axis=1),quantiles,method='linear').tolist(),
                'wins':int(np.sum(v>TOL)),'ties':int(np.sum(np.abs(v)<=TOL)),'losses':int(np.sum(v< -TOL)),'paired_values':v.tolist()}
    main={'raw':interval(delta,[.025,.975]),'sensitivity_adjusted':interval(delta-sens,[.025,.975]),'observed_sensitivity':sens.tolist()}
    secondary={l:interval(diff(l,T),[.005,.995]) for l in ('static','delayed','pulse','ramp_hold_decay')}
    original=np.mean([diff(c,t) for c,t in zip(p['original_winners']['classical'],p['original_winners']['topology_aware'])],axis=0)
    secondary['mean_of_three_original_winner_paired_contrasts']=interval(original,[.005,.995])
    screens={}
    for l in sorted(labels):
        rr=[rows[s][l] for s in seeds]
        screens[l]={'grid_failures':[s for s,r in zip(seeds,rr) if not all(r['grid']['passed'].values())],
                    'diagnostic_failures':[s for s,r in zip(seeds,rr) if not all(r['diagnostic_pass'].values())],
                    'envelope_failures':[s for s,r in zip(seeds,rr) if any(r[g]['summary'][n]['violation']>TOL for g in ('256','512') for n in ('25','49'))],
                    'half_failures':[s for s,r in zip(seeds,rr) if 'half' in r and (not r['half']['comparison25']['passed'] or not r['half']['comparison49']['passed'] or any(v['violation']>TOL for v in r['half']['summary'].values()))]}
    scales={k:interval(np.array([rows[s][C]['alternate'][k]-rows[s][T]['alternate'][k] for s in seeds]),[.025,.975]) for k in rows[seeds[0]][C]['alternate']}
    means={l:float(np.mean([val(s,l) for s in seeds])) for l in sorted(labels)}
    return {'primary':main,'secondary':secondary,'exploratory_scale_contrasts':scales,'schedule_means':means,'screens':screens,
            'statistical_primary_pass':all(main[k]['interval'][0]>0 for k in ('raw','sensitivity_adjusted')),
            'primary_numerical_and_envelope_pass':not any(screens[l][k] for l in (C,T,'no_field') for k in ('grid_failures','diagnostic_failures','envelope_failures','half_failures'))}


def collect(base,out):
    p,f,u,env,head=load_authorized(); out=prod.validate_output(out)
    manifests={role:verify_shard(base/role,p,f,u,role) for role in ROLES}
    require(not any(out== (base/r).resolve() or out.is_relative_to((base/r).resolve()) for r in ROLES),'analysis output must be separate from raw shards')
    require(len({m['git_head'] for m in manifests.values()})==1 and next(iter(manifests.values()))['git_head']==head,'collection source commit mismatch')
    ident={'frozen_sha256':sha(f),'authorization_sha256':sha(u),'runner_sha256':runner_hash(),'git_head':head,'environment':env,'shards':{k:sha(v) for k,v in manifests.items()},'completions':{k:sha(prod.read_checked(base/k/'complete.json')) for k in ROLES}}
    with prod.run_lock(out):
        m=out/'manifest.json'
        if m.exists(): require(prod.read_checked(m)==ident,'collection resume identity mismatch')
        else:
            require(all(x.name=='.run.lock' for x in out.iterdir()),'unexpected collection output')
            prod.write_checked(m,ident)
        rows={}
        for role in ROLES:
            for seed in pre.ALLOCATION[role]:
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
        result={'identity':ident,'rows':rows,'inference':infer(p,rows)}
        require(load_frozen()==(p,f) and prod.read_checked(AUTH)==u and runner_hash()==ident['runner_sha256'] and prod.git('rev-parse','HEAD')==head and not prod.git('status','--porcelain'),'source changed during collection')
        dest=out/'result.json'
        if dest.exists(): require(a.same(prod.read_checked(dest),result),'existing analysis differs')
        else: prod.write_checked(dest,result)
        print(f'COMPLETE {dest}',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__); sub=parser.add_subparsers(dest='cmd',required=True)
    sub.add_parser('validate')
    r=sub.add_parser('run'); r.add_argument('--role',choices=ROLES,required=True); r.add_argument('--output',type=Path,required=True)
    c=sub.add_parser('collect'); c.add_argument('--base',type=Path,required=True); c.add_argument('--output',type=Path,required=True)
    x=parser.parse_args()
    if x.cmd=='validate':
        p,f=load_frozen(); print(f'Frozen protocol {sha(f)}; jobs {sum(len(jobs(p,r)) for r in ROLES)}; no simulations executed')
    elif x.cmd=='run': execute(x.role,x.output)
    else: collect(x.base,x.output)

if __name__=='__main__': main()
