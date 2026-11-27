"""Reevaluate frozen development schedules on nested grids; never opens confirmation."""
from __future__ import annotations
import argparse, hashlib, io, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from optimization.controlled_study import Schedule
from optimization.scale_study import SearchDesign, aggregate
from scripts.phase5c_search import Evaluator, hashes, write
from scripts.phase5b_contrast import contrast_screen
from topology_analysis.scale_topology import scale_score


def schedule(row):
    s=row['schedule']; return Schedule(s['kind'],s['amplitude'],tuple(s['nodes']))

def load_design(manifest):
    return SearchDesign(**{**manifest['design'],'seeds':tuple(manifest['design']['seeds'])})

def frozen_schedules(result,scope):
    out={k:schedule(v) for k,v in result['baselines'].items()}
    for r in result['searches']:
        rows=r['shortlist'] if scope=='shortlist' else [r['best_feasible']] if r['best_feasible'] else []
        for j,row in enumerate(rows): out[f"{r['arm']}_{r['optimizer_seed']}_{j}"]=schedule(row)
    return out

def verified_fields(root,row,n,samples):
    p=root/row['trajectory']/'fields.npz'; raw=p.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=row['raw_sha256']: raise ValueError('raw hash mismatch')
    with np.load(io.BytesIO(raw),allow_pickle=False) as z: f=z['fields']; t=z['times']
    if f.shape!=(samples,n+1,n) or not np.array_equal(t,np.linspace(0,1,samples)) or not np.isfinite(f).all() or f.min()<-1e-12 or f.max()>1+1e-12:
        raise ValueError('invalid raw fields')
    return f

def grid_comparison(coarse,fine,score_a,score_b):
    n=coarse.shape[2]; m=fine.shape[2]; q=m//n
    if m<=n or m!=q*n or coarse.shape[0]!=fine.shape[0] or coarse.shape[1]!=n+1 or fine.shape[1]!=m+1: raise ValueError('expected nested nodal fields')
    rms=np.sqrt(np.mean((coarse-fine[:,::q,::q])**2,axis=(1,2)))
    w=abs(score_a['final_width_normalized']-score_b['final_width_normalized']); t=abs(score_a['topology_score']-score_b['topology_score'])
    return {'max_field_rms':float(max(rms)),'field_rms_by_time':rms.tolist(),'final_normalized_width_difference':w,'topology_difference':t,
            'passed':{'field':bool(max(rms)<=.03),'width':w<=.02,'topology':t<=.05}}

def primary_results(ev,schedules,base_design,d):
    if d.samples==base_design.samples: return ev(list(schedules.values()))
    if d.samples!=2*base_design.samples-1: raise ValueError('not nested temporal samples')
    ev(list(schedules.values())); ref=Schedule('static')
    def subset(s,seed):
        r=ev.cache[s,seed]; return {**r,'samples':r['samples'][::2]}
    refs={seed:subset(ref,seed) for seed in d.seeds}
    return {s:aggregate(s,{seed:subset(s,seed) for seed in d.seeds},refs,base_design) for s in set(schedules.values())}

def full_sampling(fields,d):
    if len(fields)!=49 or d.thresholds!=33: raise ValueError('need 49 time samples and primary 33 thresholds')
    primary=np.linspace(.1,.9,33); dense=np.linspace(.1,.9,65); t=np.linspace(0,1,49); tp=t[::2]
    def avg(v,ts): return float(np.trapezoid(v,ts))
    # Primary at all 49 times for temporal screen; other diagnostics vary one factor at a time on primary times.
    main=[scale_score(c,primary,grid=d.observation_grid,sigma=d.sigma,connectivity=d.connectivity)[0] for c in fields]
    p=avg(main[::2],tp)
    def score(*,thresholds=primary,grid=d.observation_grid,sigma=d.sigma,connectivity=d.connectivity):
        return avg([scale_score(c,thresholds,grid=grid,sigma=sigma,connectivity=connectivity)[0] for c in fields[::2]],tp)
    vals={'time49':avg(main,t),'threshold65':score(thresholds=dense),'observation512':score(grid=512),'four_connected':score(connectivity=1)}
    changes={k:abs(v-p) for k,v in vals.items()}
    scales=[{'sigma':s,'score':p if s==d.sigma else score(sigma=s)} for s in (0.,1/56,1/28,float(np.sqrt(2/1200)),2/28)]
    return {'primary':p,'sensitivities':vals,'differences':changes,'passed':{k:changes[k]<=.025 for k in ('time49','threshold65','observation512')},'scales':scales}


def run(search,out,grids,workers,scope,diagnostics=False):
    manifest=json.loads((search/'manifest.json').read_text()); result=json.loads((search/'result.json').read_text()); base=load_design(manifest)
    if manifest['confirmation_gate']!='closed' or result['confirmation_gate']!='closed': raise ValueError('not a development run')
    current=hashes()
    if any(current.get(k)!=v for k,v in manifest['source_sha256'].items()): raise ValueError('search sources differ; reconstruct exact source')
    if scope=='best' and (base.population>5 or base.generations>1): raise ValueError('best-only is restricted to smoke pilots; training needs shortlist')
    if sorted(set(grids))!=list(grids) or len(grids)<2 or any(n not in (64,128,256,512) for n in grids) or any(b!=2*a for a,b in zip(grids,grids[1:])): raise ValueError('use successive nested grids')
    if diagnostics and (base.samples!=25 or base.thresholds!=33 or base.observation_grid!=256): raise ValueError('full diagnostic screen requires primary protocol')
    schedules=frozen_schedules(result,scope)
    if not any(k.startswith('classical_') for k in schedules) or not any(k.startswith('topology_aware_') for k in schedules): raise ValueError('no feasible candidate in at least one arm')
    out.mkdir(parents=True,exist_ok=False); start=time.monotonic(); data={}; raw_dirs={}
    write(out/'manifest.json',{'status':'development_only','confirmation_gate':'closed','search_manifest_sha256':hashlib.sha256((search/'manifest.json').read_bytes()).hexdigest(),'search_result_sha256':hashlib.sha256((search/'result.json').read_bytes()).hexdigest(),'grids':grids,'scope':scope,'full_diagnostics':diagnostics,'source_sha256':current,'schedules':{k:v.__dict__ for k,v in schedules.items()}})
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for n in grids:
            primary=replace(base,grid=n); d=replace(primary,samples=49) if diagnostics else primary
            sub=out/str(n); sub.mkdir(); ev=Evaluator(d,sub,pool)
            rows=primary_results(ev,schedules,primary,d)
            data[n]={k:rows[v] for k,v in schedules.items()}; raw_dirs[n]=sub
            write(sub/'results.json',data[n])
            print(f'completed grid {n}: {len(ev.cache)} unique trajectories',flush=True)
    comparisons={}
    for a,b in zip(grids,grids[1:]):
        key=f'{a}_to_{b}'; comparisons[key]={}
        for name in schedules:
            rows=[]
            for ra,rb in zip(data[a][name]['cases'],data[b][name]['cases']):
                if ra['seed']!=rb['seed']: raise ValueError('seed mismatch')
                fa=verified_fields(raw_dirs[a],ra,a,49 if diagnostics else base.samples); fb=verified_fields(raw_dirs[b],rb,b,49 if diagnostics else base.samples)
                rows.append({'seed':ra['seed'],**grid_comparison(fa,fb,ra,rb)})
            comparisons[key][name]=rows
    a,b=grids[-2:]; contrasts={}
    for name in schedules:
        if not name.startswith('topology_aware_'): continue
        other='classical_'+name.split('topology_aware_',1)[1].split('_')[0]+'_0'
        for comparator in [other,'static','delayed','pulse','ramp_hold_decay']:
            if comparator not in schedules: continue
            contrasts[f'{comparator}__vs__{name}']=[{'seed':x['seed'],**contrast_screen(x['topology_score'],y['topology_score'],u['topology_score'],v['topology_score'])} for x,y,u,v in zip(data[a][comparator]['cases'],data[b][comparator]['cases'],data[a][name]['cases'],data[b][name]['cases'])]
    sampled={}
    if diagnostics:
        for name in schedules:
            sampled[name]=[]
            for r in data[b][name]['cases']:
                f=verified_fields(raw_dirs[b],r,b,49); s=full_sampling(f,base)
                if abs(s['primary']-r['topology_score'])>1e-12: raise ArithmeticError('primary score mismatch')
                sampled[name].append({'seed':r['seed'],**s})
    # Deliberately no automatic winner/gate opening, even if all checks pass.
    if hashes()!=current: raise RuntimeError('source changed during refinement')
    doc={'status':'development_only','confirmation_gate':'closed','scope':scope,'grids':grids,'results':data,'grid_comparisons':comparisons,'contrasts':contrasts,'sampling':sampled,'seconds':time.monotonic()-start}
    write(out/'result.json',doc); return doc


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--search',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--grids',type=int,nargs='+',default=[128,256,512]); p.add_argument('--workers',type=int,default=2); p.add_argument('--scope',choices=('best','shortlist'),default='shortlist'); p.add_argument('--full-diagnostics',action='store_true'); a=p.parse_args(); out=a.output.resolve()
    if a.workers<1 or (out.is_relative_to(ROOT) and not out.is_relative_to(ROOT/'runs')): p.error('use positive workers and runs/ or external path')
    run(a.search.resolve(),out,a.grids,a.workers,a.scope,a.full_diagnostics)
if __name__=='__main__': main()
