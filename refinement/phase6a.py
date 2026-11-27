"""Training-only, restartable distributed refinement of frozen Phase 5D schedules.
Stage 6A: benchmark 256/512; stage 6B: evaluate ALL 256 candidates. No holdout,
no automatic selection or 512 production. Run as a script from the repo.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
import sys
import time
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# Must precede NumPy and SciPy imports, including spawned subprocesses.
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
            'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
from optimization.scale_study import SearchDesign, TRAIN_SEEDS, OPTIMIZER_SEEDS, aggregate
from scripts.phase5c_search import config, hashes, schedule_id
from scripts.phase5d_production import (Store, Resources, Paused, dispatch, init_worker,
    atomic_json, canonical, digest, environment, read_checked, write_checked, run_lock,
    read_json, schedule_from, baseline_schedules, trajectory_path, validate_output, git)
from scripts.phase5c_refine import grid_comparison, verified_fields
from scripts.phase5b_contrast import contrast_screen

VERSION = 1
ARMS = ('classical', 'topology_aware')

def require(test, msg):
    if not test:
        raise ValueError(msg)


def normalized_source():
    # Normalize ONLY CRLF, not arbitrary whitespace or encoding. Preserve the
    # old training raw-byte hashes separately. Include this runner itself.
    return {k: digest((ROOT/k).read_bytes().replace(b'\r\n', b'\n'))
            for k in sorted([*hashes(), 'refinement/phase6a.py'])}


def match_training_source(saved):
    require(set(saved) == set(hashes()), 'training source file set differs')
    for k, v in saved.items():
        b = (ROOT/k).read_bytes().replace(b'\r\n', b'\n')
        require(v in (digest(b), digest(b.replace(b'\n', b'\r\n'))), f'training source differs: {k}')


def numerical_env(e):
    return {k: e[k] for k in ('python', 'numpy', 'scipy', 'thread_environment')}


def design(p):
    return SearchDesign(**{**p['design'], 'seeds': tuple(p['design']['seeds'])})


def checked_zip(z, name):
    e = json.loads(z.read(name))
    require(e['sha256'] == digest(canonical(e['payload'])), f'bad checksum: {name}')
    return e['payload']


def same(a, b):
    return canonical(a) == canonical(b)


def make_plan(archive):
    """Freeze all 60 shortlist labels + 5 baseline labels, not just winners."""
    entries = {}; provenance = {}; source = None; env = None; base = SearchDesign()
    with ZipFile(archive) as z:
        names = z.namelist()
        require(len(names) == len(set(names)), 'duplicate archive members')
        for opt in OPTIMIZER_SEEDS:
            prefix = f'train-{opt}/'
            mb, rb = [z.read(prefix+n) for n in ('manifest.json','result.json')]
            m, r = json.loads(mb), json.loads(rb)
            require(m['optimizer_seeds'] == [opt] and same(m['design'], asdict(base)), 'unexpected training design')
            require(all(x['status']=='development_only' and x['confirmation_gate']=='closed' for x in (m,r)), 'not closed development')
            require(m['retention']==r['retention']=='all', 'full training raw retention required')
            match_training_source(m['source_sha256'])
            if source is None:
                source, env = m['source_sha256'], numerical_env(m['environment'])
            require(source==m['source_sha256'] and env==numerical_env(m['environment']), 'training environments/sources differ')
            provenance[str(opt)] = {'manifest_sha256': digest(mb), 'result_sha256': digest(rb), 'git_head': m['local_git_head']}
            require(len(r['searches'])==2 and {x['arm'] for x in r['searches']}==set(ARMS), 'missing arm')
            require(set(r['baselines'])==set(baseline_schedules(base)), 'wrong baselines')
            refs={}
            def record(s, seed):
                path = trajectory_path(s,seed).as_posix()
                row=checked_zip(z,prefix+path+'/record.json')
                require(row['path']==path and row['seed']==seed and same(row['schedule'],asdict(s))
                        and same(row['config'],asdict(config(base,s,seed))) and row['initial_raw_retained']
                        and np.array_equal([v['time'] for v in row['samples']],np.linspace(0,1,base.samples)), 'training record identity mismatch')
                return row
            for seed in TRAIN_SEEDS:
                refs[seed]=record(baseline_schedules(base)['no_field'],seed)
            def add(label, row, expected=None):
                s=schedule_from(row)
                require(expected is None or s==expected, 'baseline identity mismatch')
                require(s.peak<=base.peak_cap+1e-12 and (label=='no_field' or abs(s.cost(1)-base.budget)<=1e-12), 'invalid schedule cost/peak')
                cases={seed:record(s,seed) for seed in TRAIN_SEEDS}
                recalculated=aggregate(s,cases,refs,base)
                # Cross-version/OS reductions can differ in final bits; compare
                # scientific scalars with tight tolerance, identities exactly.
                def compare(a,b):
                    if isinstance(a,dict):
                        return all(k in b and compare(v,b[k]) for k,v in a.items())
                    if isinstance(a,(list,tuple)):
                        return isinstance(b,(list,tuple)) and len(a)==len(b) and all(compare(x,y) for x,y in zip(a,b))
                    if isinstance(a,float):
                        return isinstance(b,(int,float)) and np.isfinite(b) and abs(a-b)<=1e-12
                    return a==b
                require(compare(recalculated,row), f'training aggregate mismatch {label}')
                item={'schedule':asdict(s),'coarse':{k:row[k] for k in recalculated},'coarse_run':opt}
                if label in entries:
                    require(same(entries[label]['coarse'],item['coarse']), f'baseline differs {label}')
                else:
                    entries[label]=item
            for label,row in r['baselines'].items():
                add(label,row,baseline_schedules(base)[label])
            for arm in r['searches']:
                require(arm['optimizer_seed']==opt and arm['nfev']==arm['requested_evaluations']==420 and len(arm['history'])==420, 'incomplete history')
                unique={}
                for i,row in enumerate(arm['history']):
                    require(row['generation']*20+row['index']==i, 'bad history order')
                    require(same(row,checked_zip(z,prefix+f'evaluations/{arm["arm"]}_{opt}/{i:05d}.json')), 'evaluation mismatch')
                    if row['status']=='evaluated' and row['feasible']:
                        unique.setdefault(tuple(row['schedule']['nodes']),row)
                shortlist=sorted(unique.values(),key=lambda row:row['search_value'])[:10]
                require(len(shortlist)==10 and same(shortlist,arm['shortlist']) and same(shortlist[0],arm['best_feasible']), 'shortlist mismatch')
                for i,row in enumerate(shortlist):
                    add(f'{arm["arm"]}_{opt}_{i}',row)
    require(len(entries)==65, 'missing candidate labels')
    with archive.open('rb') as f:
        archive_hash=hashlib.file_digest(f,'sha256').hexdigest()
    return {'version':VERSION,'confirmation_gate':'closed','design':asdict(base),
            'source':normalized_source(),'training_raw_source':source,'training_env':env,
            'provenance':provenance,'entries':entries,'archive_sha256':archive_hash}


def load_plan(path):
    p=read_checked(path)
    require(p['version']==VERSION and p['confirmation_gate']=='closed' and same(p['design'],asdict(SearchDesign())), 'invalid plan design')
    require(p['source']==normalized_source(), 'source differs from frozen plan')
    match_training_source(p['training_raw_source'])
    labels=set(baseline_schedules(design(p))) | {f'{a}_{o}_{i}' for a in ARMS for o in OPTIMIZER_SEEDS for i in range(10)}
    require(set(p['entries'])==labels, 'missing/extra labels')
    return p


def schedules(p):
    return {k:schedule_from(v) for k,v in p['entries'].items()}


def jobs_for(p, grid, count, index, bench=False):
    require(1<=count<=len(TRAIN_SEEDS) and 0<=index<count, 'invalid shard allocation')
    ss=schedules(p)
    if bench:
        require(count==1 and index==0 and grid in (256,512), 'benchmark uses same cases on each host')
        # Fixed calibration set: unmagnetized + two arm winners, seeds 42 and 43.
        ss={k:ss[k] for k in ('no_field','classical_2026_0','topology_aware_2026_0')}
        seeds=TRAIN_SEEDS[:2]
    else:
        require(grid==256, 'only 256 production is enabled; 512 requires review')
        seeds=TRAIN_SEEDS[index::count]
    d=replace(design(p),grid=grid)
    return d, [(d,s,seed,True) for seed in seeds for s in sorted(set(ss.values()),key=schedule_id)]


def execute(p, out, grid, count, index, workers, resume, bench, ram, disk, local_benchmark=None, reference_benchmark=None):
    require(workers>=1 and ram>=1.5 and disk>=5, 'invalid resource settings')
    d,jobs=jobs_for(p,grid,count,index,bench)
    env=environment()
    require(numerical_env(env)==p['training_env'], 'match training Python/NumPy/SciPy and thread settings before running')
    require(not git('status','--porcelain'), 'commit runner before executing; working tree must be clean')
    calibration=None
    if not bench:
        require(local_benchmark is not None and reference_benchmark is not None,'production requires local and common reference benchmarks')
        read_run(p,local_benchmark,grid,1,0,True)
        local_manifest=read_json(local_benchmark/'manifest.json')
        require(same(local_manifest['environment'],env) and local_manifest['git_head']==git('rev-parse','HEAD'),'local calibration environment differs')
        read_run(p,reference_benchmark,grid,1,0,True)
        if local_benchmark.resolve()!=reference_benchmark.resolve():
            report=compare_benchmarks(p,grid,[reference_benchmark,local_benchmark])[0]
            require(report['pass'],'cross-machine calibration failed')
        else:
            report={'max_abs_field_difference':0.,'max_abs_scalar_diagnostic_difference':0.,'identical_winding_curves':True,'pass':True}
        report.pop('path',None)
        calibration={'reference':digest(canonical(read_json(reference_benchmark/'complete.json'))),
                     'local':digest(canonical(read_json(local_benchmark/'complete.json'))),'comparison':report}
    identity={'plan_sha256':digest(canonical(p)),'grid':grid,'shards':count,'index':index,'benchmark':bench,
              'environment':env,'git_head':git('rev-parse','HEAD'),'jobs':len(jobs),'calibration':calibration}
    with run_lock(out):
        m=out/'manifest.json'
        if m.exists():
            require(resume and same(read_json(m),identity),'resume requires identical plan, machine environment and commit')
        else:
            require(not resume and all(x.name=='.run.lock' for x in out.iterdir()),'use new output or --resume existing valid run')
            atomic_json(m,identity)
        require(not (out/'complete.json').exists(),'already complete; do not rerun')
        store=Store(out,d,'all'); resources=Resources(out,ram,disk); start=time.monotonic()
        pending=[j for j in jobs if store.load(j[1],j[2],require_raw=True) is None]
        print(f'Grid {grid}; shard {index}/{count}; {len(pending)} new / {len(jobs)} total trajectories',flush=True)
        tag=str(time.time_ns()); session=out/'sessions'
        atomic_json(session/f'{tag}-start.json',{'workers':workers,'remaining':len(pending),'resume':resume,'ram_gib':ram,'disk_gib':disk})
        try:
            with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),initializer=init_worker) as pool:
                dispatch(pool,pending,workers,resources,lambda j,r,b:store.commit(j[1],j[2],r,b),f'grid {grid} shard {index}')
            records=read_run(p,out,grid,count,index,bench,complete=False)
        except BaseException as e:
            atomic_json(session/f'{tag}-end.json',{'status':'paused_or_failed','error':repr(e),'seconds':time.monotonic()-start,**resources.report()})
            raise
        atomic_json(session/f'{tag}-end.json',{'status':'complete','seconds':time.monotonic()-start,**resources.report()})
        require(p['source']==normalized_source() and git('rev-parse','HEAD')==identity['git_head'],'source changed during execution')
        atomic_json(out/'complete.json',{'manifest_sha256':digest(canonical(identity)),'records_sha256':digest(canonical(records)),
              'trajectories':len(records),'new':len(pending),'seconds_this_session':time.monotonic()-start,**resources.report()})
        print(f'COMPLETE {out}: {len(records)} trajectories. Confirmation closed.',flush=True)


def read_run(p,out,grid,count,index,bench,complete=True):
    d,jobs=jobs_for(p,grid,count,index,bench); m=read_json(out/'manifest.json')
    expected={'plan_sha256':digest(canonical(p)),'grid':grid,'shards':count,'index':index,'benchmark':bench,'jobs':len(jobs)}
    require(all(m[k]==v for k,v in expected.items()) and numerical_env(m['environment'])==p['training_env'],'shard manifest mismatch')
    store=Store(out,d,'all'); rows={}
    expected_paths={store.path(s,seed) for _,s,seed,_ in jobs}
    actual={x.parent for x in (out/'trajectories').glob('*/[0-9]*/record.json')}
    require(actual==expected_paths,'missing or unexpected shard records')
    for _,s,seed,_ in jobs:
        row=store.load(s,seed,require_raw=True)
        require(row is not None,'missing row')
        # Validate raw shape/time/bounds, not only hash, on every collected trajectory.
        verified_fields(out,{'trajectory':row['path'],'raw_sha256':row['raw_sha256']},grid,d.samples)
        rows[row['path']]=row
    if complete:
        c=read_json(out/'complete.json')
        require(c['manifest_sha256']==digest(canonical(m)) and c['records_sha256']==digest(canonical(rows)) and c['trajectories']==len(rows),'completion mismatch')
    return rows


def compare_benchmarks(p,grid,paths):
    require(len(paths)>=2 and len(set(paths))==len(paths),'need different benchmark directories')
    sets=[read_run(p,o,grid,1,0,True) for o in paths]
    reports=[]
    for o,rows in zip(paths[1:],sets[1:]):
        max_field=0.; max_metric=0.; equal_topology=True
        for k,row in rows.items():
            ref=sets[0][k]
            def fields(path,r):
                return verified_fields(path,{'trajectory':r['path'],'raw_sha256':r['raw_sha256']},grid,design(p).samples)
            max_field=max(max_field,float(np.max(np.abs(fields(paths[0],ref)-fields(o,row)))))
            for a,b in zip(ref['samples'],row['samples']):
                equal_topology=equal_topology and same(a['winding_curve'],b['winding_curve'])
                for metric,v in a.items():
                    if isinstance(v,(int,float)) and not isinstance(v,bool):
                        max_metric=max(max_metric,abs(v-b[metric]))
        # Engineering reproducibility gate, not the scientific convergence screen.
        reports.append({'path':str(o),'max_abs_field_difference':max_field,'max_abs_scalar_diagnostic_difference':max_metric,
                        'identical_winding_curves':equal_topology,'pass':max_field<=1e-8 and max_metric<=1e-8 and equal_topology})
    return reports


def collect(p,paths,out,coarse_root):
    count=len(paths); all_rows={}; locations={}; manifests=[]; indices=set()
    for path in paths:
        m=read_json(path/'manifest.json'); i=m['index']
        require(i not in indices,'duplicate shard index'); indices.add(i)
        rows=read_run(p,path,256,count,i,False)
        require(not (set(rows)&set(all_rows)),'duplicate trajectory across shards')
        all_rows.update(rows); locations.update({k:path for k in rows}); manifests.append(m)
    require(indices==set(range(count)),'missing shard')
    require(all(m['calibration']['comparison']['pass'] for m in manifests) and len({m['calibration']['reference'] for m in manifests})==1,'shards lack common calibration reference')
    d=replace(design(p),grid=256); ss=schedules(p)
    require(len(all_rows)==len(set(ss.values()))*len(d.seeds),'incomplete combined design')
    # Original raw arrays are mandatory for field convergence, and never overwritten.
    def row(s,seed): return all_rows[trajectory_path(s,seed).as_posix()]
    refs={seed:row(ss['no_field'],seed) for seed in d.seeds}
    results={k:aggregate(s,{seed:row(s,seed) for seed in d.seeds},refs,d) for k,s in ss.items()}
    comparisons={}
    for k in ss:
        e=p['entries'][k]; a=e['coarse']['cases']; b=results[k]['cases']; comparisons[k]=[]
        for x,y in zip(a,b):
            require(x['seed']==y['seed'],'coarse/fine seed mismatch')
            fa=verified_fields(coarse_root/f'train-{e["coarse_run"]}',x,128,d.samples)
            fb=verified_fields(locations[y['trajectory']],y,256,d.samples)
            comparisons[k].append({'seed':x['seed'],**grid_comparison(fa,fb,x,y)})
    # All topology candidates vs all classical candidates and every equal-cost
    # conventional reference. Not an automatic selection.
    contrasts={}
    for opt in OPTIMIZER_SEEDS:
        for i in range(10):
            k=f'topology_aware_{opt}_{i}'
            for q in [f'classical_{o}_{j}' for o in OPTIMIZER_SEEDS for j in range(10)]+['static','pulse','delayed','ramp_hold_decay']:
                contrasts[q+'__vs__'+k]=[{'seed':x['seed'],**contrast_screen(x['topology_score'],y['topology_score'],u['topology_score'],v['topology_score'])}
                    for x,y,u,v in zip(p['entries'][q]['coarse']['cases'],results[q]['cases'],p['entries'][k]['coarse']['cases'],results[k]['cases'])]
    write_checked(out,{'status':'development_only','confirmation_gate':'closed','plan_sha256':digest(canonical(p)),
        'manifests':manifests,'trajectories':len(all_rows),'results':results,'grid_comparisons':comparisons,'contrasts':contrasts})


def main():
    parser=argparse.ArgumentParser(description=__doc__); sub=parser.add_subparsers(dest='command',required=True)
    a=sub.add_parser('plan'); a.add_argument('--archive',type=Path,required=True); a.add_argument('--plan',type=Path,required=True)
    for name in ('benchmark','run'):
        a=sub.add_parser(name); a.add_argument('--plan',type=Path,required=True); a.add_argument('--output',type=Path,required=True)
        a.add_argument('--grid',type=int,choices=(256,512) if name=='benchmark' else (256,),default=256)
        a.add_argument('--workers',type=int,default=2); a.add_argument('--resume',action='store_true'); a.add_argument('--min-ram-gib',type=float,default=1.5); a.add_argument('--min-disk-gib',type=float,default=10)
        if name=='run':
            a.add_argument('--shards',type=int,required=True); a.add_argument('--index',type=int,required=True)
            a.add_argument('--local-benchmark',type=Path,required=True); a.add_argument('--reference-benchmark',type=Path,required=True)
    a=sub.add_parser('compare'); a.add_argument('--plan',type=Path,required=True); a.add_argument('--grid',type=int,choices=(256,512),required=True); a.add_argument('--benchmarks',type=Path,nargs='+',required=True)
    a=sub.add_parser('collect'); a.add_argument('--plan',type=Path,required=True); a.add_argument('--outputs',type=Path,nargs='+',required=True); a.add_argument('--coarse-root',type=Path,required=True); a.add_argument('--output',type=Path,required=True)
    a=parser.parse_args()
    try:
        if a.command=='plan':
            p=make_plan(a.archive); write_checked(validate_output(a.plan),p)
            print(f'Frozen {len(p["entries"])} labels, {len(set(schedules(p).values()))*8} unique 256 jobs. Confirmation closed.')
            return 0
        p=load_plan(a.plan)
        if a.command=='compare':
            r=compare_benchmarks(p,a.grid,a.benchmarks); print(json.dumps(r,indent=2)); return 0 if all(x['pass'] for x in r) else 2
        if a.command=='collect':
            collect(p,a.outputs,validate_output(a.output),a.coarse_root); print(f'COLLECTED {a.output}. Confirmation closed.'); return 0
        bench=a.command=='benchmark'
        execute(p,validate_output(a.output),a.grid,1 if bench else a.shards,0 if bench else a.index,a.workers,a.resume,bench,a.min_ram_gib,a.min_disk_gib,None if bench else a.local_benchmark,None if bench else a.reference_benchmark)
        return 0
    except Paused as e:
        print(f'STOPPED: {e}. Completed checkpoints preserved; resume with identical settings.',file=sys.stderr); return 2

if __name__=='__main__':
    raise SystemExit(main())
