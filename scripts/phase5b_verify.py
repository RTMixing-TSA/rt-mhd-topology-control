"""High-resolution verification runner. Development only; never opens production gate.
Every invocation creates a new output directory, with raw fields and provenance.
Use `compare` on two completed runs (or import verified Phase 5 raw fields).
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
from hashlib import sha256
import io,json,platform,sys,time
from pathlib import Path
import numpy as np
import scipy
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from scripts.validate_nonlinear import AuditedSolver,snapshot
from solver_interface.mhd_solver import MHDConfig,MHDSolver
from optimization.controlled_study import energy_matched
from scripts.spectral_reference import ReferenceConfig,SpectralReference
from topology_analysis.scale_topology import scale_score
from topology_analysis.mixing_metrics import compute_mixing_metrics

TIMES=np.linspace(0,1,25)
THRESHOLDS=np.linspace(.1,.9,33)
SCALES=(0.,1/56,1/28,float(np.sqrt(2/1200)),2/28)
CASES=('no_field','static','ramp_hold_decay','weak_static','weak_ramp')
SOURCES=('scripts/phase5b_verify.py','scripts/validate_nonlinear.py','scripts/spectral_reference.py','scripts/fast_unmagnetized.py','solver_interface/mhd_solver.py','optimization/controlled_study.py','topology_analysis/scale_topology.py','topology_analysis/digital.py','topology_analysis/mixing_metrics.py')

def digest(data): return sha256(data).hexdigest()
def source_hashes(): return {p:digest((ROOT/p).read_bytes()) for p in SOURCES}

def case_config(n,seed,case):
    if case not in CASES or n<32 or n%2 or seed<0: raise ValueError('invalid case/grid/seed')
    if case=='no_field': kind='static'; b=0.
    else:
        kind={'weak_static':'static','weak_ramp':'ramp_hold_decay'}.get(case,case)
        b=energy_matched(kind,.01 if case.startswith('weak_') else .04,1).peak
    return MHDConfig(resolution=(n,n+1),atwood_number=.1,seed=seed,b_field_strength=b,b_field_schedule=kind,time_steps=40)

def write_json(path,data):
    with path.open('x',encoding='utf-8') as f: json.dump(data,f,indent=2,allow_nan=False); f.write('\n')

def validate_fields(fields,times,n):
    if not np.array_equal(times,TIMES) or fields.shape!=(len(TIMES),n+1,n) or not np.isfinite(fields).all(): raise ValueError('invalid sampled fields')
    return float(fields.min()),float(fields.max())

def run_case(out,method,case,n,seed,steps=960):
    cfg=case_config(n,seed,case)
    if method=='spectral' and cfg.b_field_schedule!='static': raise ValueError('reference only supports constant B')
    if method=='fast-zero' and case!='no_field': raise ValueError('accelerator only supports zero field')
    if method not in ('finite','fast-zero','spectral'): raise ValueError('invalid method')
    out.mkdir(parents=True,exist_ok=False); start=time.monotonic()
    hashes=source_hashes(); records=[]
    if method=='spectral':
        s=SpectralReference(ReferenceConfig(n=n,atwood=cfg.atwood_number,gravity=cfg.gravity,reynolds=cfg.reynolds_number,peclet=cfg.peclet_number,pm=cfg.magnetic_prandtl,field=cfg.b_field_strength))
        fields=s.run(MHDSolver(cfg).rho,steps=steps,samples=len(TIMES))
    else:
        cls=AuditedSolver
        if method=='fast-zero':
            from scripts.fast_unmagnetized import FastUnmagnetizedAudit
            cls=FastUnmagnetizedAudit
        s=cls(cfg); fields=[]
        for t in TIMES:
            s.advance(float(t)); fields.append(s.rho.copy()); r=snapshot(s); r['budget']=s.budget.tolist(); records.append(r)
            print(f'{case} {seed} {n} t={t:.6f}',flush=True)
        fields=np.stack(fields)
    lo,hi=validate_fields(fields,TIMES,n)
    if method!='spectral' and (lo<-1e-12 or hi>1+1e-12): raise ValueError('finite-volume scalar bounds failed')
    if source_hashes()!=hashes: raise RuntimeError('source changed during run')
    raw=out/'fields.npz'
    with raw.open('xb') as f: np.savez_compressed(f,times=TIMES,fields=fields)
    env={'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__}
    if method=='fast-zero':
        import numba
        env['numba']=numba.__version__
    write_json(out/'record.json',{'status':'development_only','method':method,'case':case,'grid':n,'seed':seed,'config':asdict(cfg),'reference_steps':steps if method=='spectral' else None,'raw_sha256':digest(raw.read_bytes()),'source_sha256':hashes,'environment':env,'min_c':lo,'max_c':hi,'audit_records':records,'seconds':time.monotonic()-start})

def load_run(path):
    record=json.loads((path/'record.json').read_text()); raw=(path/'fields.npz').read_bytes()
    if digest(raw)!=record['raw_sha256']: raise ValueError('raw hash mismatch')
    with np.load(io.BytesIO(raw),allow_pickle=False) as z: f=z['fields']; t=z['times']
    validate_fields(f,t,record['grid'])
    return record,f

def compare(a,b,fa,fb,*,topology=True):
    """Compare matching physical configs on nested nodal grids. No clipping."""
    ca=dict(a['config']); cb=dict(b['config']); ca.pop('resolution'); cb.pop('resolution')
    # cfl/time_steps are numerical controls; all other physical settings match.
    for k in ('cfl','time_steps'): ca.pop(k); cb.pop(k)
    if ca!=cb or a['case']!=b['case'] or a['seed']!=b['seed']: raise ValueError('nonmatched physical cases')
    n,m=a['grid'],b['grid']; stride=m//n
    if m<n or stride*n!=m: raise ValueError('require ordered nested grids')
    validate_fields(fa,TIMES,n); validate_fields(fb,TIMES,m)
    err=np.sqrt(np.mean((fa-fb[:,::stride,::stride])**2,axis=(1,2)))
    def width(f):
        p=f.mean(axis=2)
        return np.trapezoid(4*p*(1-p),dx=2/(f.shape[1]-1),axis=1)/2
    wa,wb=width(fa),width(fb)
    result={'coarse_method':a['method'],'fine_method':b['method'],'coarse_grid':n,'fine_grid':m,'case':a['case'],'seed':a['seed'],'field_rms_by_time':err.tolist(),'max_field_rms':float(max(err)),'final_field_rms':float(err[-1]),'normalized_width_by_time_a':wa.tolist(),'normalized_width_by_time_b':wb.tolist(),'max_normalized_width_difference':float(max(abs(wa-wb))), 'range_a':[float(fa.min()),float(fa.max())],'range_b':[float(fb.min()),float(fb.max())]}
    if not topology: return result
    if min(fa.min(),fb.min())<-1e-12 or max(fa.max(),fb.max())>1+1e-12:
        result['topology_status']='not_scored_scalar_bounds_violated'; return result
    result['topology_status']='development_only'
    result['scales']=[]
    for sigma in SCALES:
        # Primary score retains Phase 5 full sampling; sensitivity scales use same full samples.
        aa=[scale_score(c,THRESHOLDS,grid=256,sigma=sigma)[0] for c in fa]
        bb=[scale_score(c,THRESHOLDS,grid=256,sigma=sigma)[0] for c in fb]
        x=float(np.trapezoid(aa,TIMES)); y=float(np.trapezoid(bb,TIMES))
        result['scales'].append({'sigma':sigma,'score_a':x,'score_b':y,'abs_difference':abs(x-y),'samples_a':aa,'samples_b':bb})
    return result

def load_phase5(raw,manifest,n,seed,case):
    """Authenticate Phase 5 inputs against the archived manifest, not filename alone."""
    doc=json.loads(manifest.read_text()); matches=[r for r in doc['rows'] if (r['grid'],r['seed'],r['name'])==(n,seed,case)]
    if len(matches)!=1: raise ValueError('Phase 5 case absent/ambiguous')
    r=matches[0]; data=(raw/f'{case}_{seed}_{n}.npz').read_bytes()
    if digest(data)!=r['raw_sha256']: raise ValueError('Phase 5 raw hash mismatch')
    with np.load(io.BytesIO(data),allow_pickle=False) as z: fields=z['fields']; times=z['times']
    validate_fields(fields,times,n)
    return {**r,'case':case,'method':'finite'},fields

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='action',required=True)
    r=sub.add_parser('run'); r.add_argument('--output',required=True,type=Path); r.add_argument('--method',choices=('finite','fast-zero','spectral'),default='finite'); r.add_argument('--case',choices=CASES,required=True); r.add_argument('--grid',type=int,required=True); r.add_argument('--seed',type=int,required=True); r.add_argument('--steps',type=int,default=960)
    c=sub.add_parser('compare'); c.add_argument('--a',type=Path); c.add_argument('--b',type=Path,required=True); c.add_argument('--phase5-raw',type=Path); c.add_argument('--phase5-grid',type=int,default=256); c.add_argument('--output',type=Path,required=True); c.add_argument('--no-topology',action='store_true')
    a=p.parse_args(); out=a.output.resolve()
    # Outputs belong in the ignored runs/ tree or outside this checkout.
    if out.is_relative_to(ROOT) and not out.is_relative_to(ROOT/'runs'): p.error('use runs/ or an external output path')
    if out.exists(): p.error('refusing to overwrite output')
    if a.action=='run': run_case(out,a.method,a.case,a.grid,a.seed,a.steps)
    else:
        if (a.a is None)==(a.phase5_raw is None): p.error('provide exactly one of --a or --phase5-raw')
        b,fb=load_run(a.b)
        if a.a is not None: x,fx=load_run(a.a)
        else: x,fx=load_phase5(a.phase5_raw,ROOT/'validation/phase5/resolution_screen.json',a.phase5_grid,b['seed'],b['case'])
        out.parent.mkdir(parents=True,exist_ok=True); write_json(out,compare(x,b,fx,fb,topology=not a.no_topology))
if __name__=='__main__': main()
