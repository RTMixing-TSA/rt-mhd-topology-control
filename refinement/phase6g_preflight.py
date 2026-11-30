"""Read-only confirmation preflight. No solver instantiation or holdout execution."""
from __future__ import annotations
import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
            'NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'
from refinement import phase6a as a
from scripts import phase5d_production as prod
from optimization.controlled_study import Schedule

DRAFT = ROOT/'configs/phase6g_confirmation_draft.json'
DRAFT_SHA = '443068767d77496ce521d9cd1e3ffa27165a21dd081201398e558b7150b30884'
SEEDS = tuple(range(100,140))
ALLOCATION = {'ryzen1': (), 'ryzen2': tuple(range(100,122)), 'intel': tuple(range(122,140))}


def validate_draft(path=DRAFT):
    p=prod.read_checked(path)
    a.require(prod.digest(prod.canonical(p))==DRAFT_SHA, 'draft differs from reviewed draft')
    a.require(p['confirmation_gate']=='closed' and p['status']=='proposed_not_execution_authorization', 'not a closed draft')
    a.require(tuple(p['seeds'])==SEEDS and not set(SEEDS)&set(a.TRAIN_SEEDS), 'seed mismatch')
    a.require(p['production_source']==a.normalized_source(), 'production source mismatch')
    labels=p['references']+p['primary_pair']+p['original_winners']['classical']+p['original_winners']['topology_aware']
    a.require(len(labels)==len(set(labels))==13 and set(labels)==set(p['schedules']), 'schedule coverage mismatch')
    ss={k:Schedule(v['kind'],v['amplitude'],tuple(v['nodes'])) for k,v in p['schedules'].items()}
    a.require(len(set(ss.values()))==13, 'duplicate schedules')
    for k,s in ss.items():
        a.require(abs(s.cost(1)-(0 if k=='no_field' else .04))<=1e-12 and s.peak<=.75, 'field budget/peak mismatch')
    a.require(p['counts']=={'nominal_256':520,'nominal_512':520,'half_timestep_512':12,'total':1052}, 'job count mismatch')
    return p


def storage(p, role):
    seeds=ALLOCATION[role]; n=len(seeds)*len(p['schedules']); h=len(set(seeds)&set(p['half_timestep']['seeds']))*len(p['half_timestep']['labels'])
    # Upper planning estimate: 49 float64 concentration snapshots per run,
    # no compression credit, plus 25% overhead and 10 GiB reserve.
    raw=8*p['samples_saved']*(n*(256*257+512*513)+h*512*513)
    if role=='ryzen1':
        n=520; h=12
        raw=8*p['samples_saved']*(n*(256*257+512*513)+h*512*513)
    return {'assigned_seeds':list(seeds),'nominal_256_jobs':len(seeds)*13,'nominal_512_jobs':len(seeds)*13,
            'half_jobs':len(set(seeds)&set(p['half_timestep']['seeds']))*3,
            'uncompressed_concentration_gib':raw/prod.GIB,
            'recommended_free_gib':1.25*raw/prod.GIB+10}


def observed_seeds(obj):
    """Only singular explicit seed identifiers; reservation lists are not outcomes."""
    if isinstance(obj,dict):
        for k,v in obj.items():
            if k in ('seed','perturbation_seed','physical_seed') and type(v) is int:
                yield v
            elif isinstance(v,(dict,list)):
                yield from observed_seeds(v)
    elif isinstance(obj,list):
        for v in obj:
            yield from observed_seeds(v)


def path_seeds(path):
    parts=Path(path).parts
    for i,part in enumerate(parts):
        m=re.fullmatch(r'seed[-_](\d+)(?:\.[^.]+)?',part,re.I)
        if m: yield int(m.group(1))
        if i>=2 and parts[i-2]=='trajectories' and part.isdecimal():
            yield int(part)


def scan(roots):
    found=set(); hits={}; errors=[]; counts={'files':0,'json_documents':0,'jsonl_rows':0,'archives_not_inspected':0}; archives=[]
    def report(path, values):
        values=set(values); found.update(values)
        if values&set(SEEDS): hits.setdefault(str(path),set()).update(values&set(SEEDS))
    for root in roots:
        if not root.is_dir(): errors.append({'path':str(root),'error':'missing scan directory'}); continue
        def onerror(e): errors.append({'path':str(e.filename),'error':str(e)})
        for folder,dirs,files in os.walk(root,onerror=onerror,followlinks=False):
            for name in files:
                path=Path(folder)/name; counts['files']+=1
                report(path,path_seeds(path.relative_to(root)))
                ext=path.suffix.lower()
                if ext in ('.zip','.7z','.tar','.gz','.rar'):
                    counts['archives_not_inspected']+=1; archives.append(str(path)); continue
                if ext not in ('.json','.jsonl'): continue
                try:
                    if ext=='.json':
                        report(path,observed_seeds(json.loads(path.read_bytes()))); counts['json_documents']+=1
                    else:
                        vals=set()
                        with path.open(encoding='utf-8-sig') as f:
                            for line in f:
                                if line.strip():
                                    vals.update(observed_seeds(json.loads(line))); counts['jsonl_rows']+=1
                        report(path,vals)
                except (OSError,ValueError,RecursionError) as e:
                    errors.append({'path':str(path),'error':str(e)})
    return {'roots':[str(x) for x in roots], 'counts':counts,'explicit_seeds_seen':sorted(found),'candidate_seed_hits':[{'path':k,'seeds':sorted(v)} for k,v in sorted(hits.items())],'read_errors':errors,'archives_not_inspected':archives}


def preflight(role,roots,output):
    p=validate_draft(); env=prod.environment(); actual=a.numerical_env(env)
    git_head=prod.git('rev-parse','HEAD'); clean=not prod.git('status','--porcelain')
    st=storage(p,role); output=prod.validate_output(output); output.parent.mkdir(parents=True,exist_ok=True)
    free=shutil.disk_usage(output.parent).free/prod.GIB
    ram=prod.available_memory(); report={'role':role,'draft_sha256':DRAFT_SHA,'git_head':git_head,'clean_tree':clean,'environment':actual,'expected_environment':p['environment'],'environment_match':actual==p['environment'],'storage':st,'free_gib':free,'storage_recommended_met':free>=st['recommended_free_gib'],'available_ram_gib':None if ram is None else ram/prod.GIB,'scan':scan(roots),'confirmation_gate':'closed','execution_authorized':False}
    prod.write_checked(output,report)
    print(json.dumps({k:v for k,v in report.items() if k!='scan'},indent=2)); print('Scan counts:',report['scan']['counts'],'candidate hits:',len(report['scan']['candidate_seed_hits']),'read errors:',len(report['scan']['read_errors'])); print('Report:',output,'; confirmation CLOSED')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--role',choices=ALLOCATION,required=True); parser.add_argument('--scan-root',type=Path,action='append'); parser.add_argument('--output',type=Path,required=True)
    x=parser.parse_args(); preflight(x.role,[r.resolve() for r in (x.scan_root or [ROOT/'runs'])],x.output)

if __name__=='__main__': main()
