"""Re-evaluate frozen pilot winners without retraining (diagnostic, not convergence proof)."""
import argparse, json, sys
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
import numpy as np
from optimization.controlled_study import (Schedule, StudyDesign, energy_matched,
    field_diagnostics, summarize)
from solver_interface.mhd_solver import MHDConfig, MHDSolver


def recheck(pilot,grids):
    values=dict(pilot['design'])
    for k in ('atwoods','train_seeds','holdout_seeds','grid','thresholds'): values[k]=tuple(values[k])
    d=StudyDesign(**values)
    # Nested sampling, with the original threshold range and twice as many intervals.
    fine_thresholds=tuple(map(float,np.linspace(d.thresholds[0],d.thresholds[-1],2*len(d.thresholds)-1)))
    if not np.allclose(fine_thresholds[::2],d.thresholds,rtol=0,atol=1e-14):
        raise ValueError('pilot must use uniform threshold sampling')
    specs={'no_field':Schedule('static'), 'static_equal_cost':energy_matched('static',d.budget,d.duration),
           'pulse_equal_cost':energy_matched('pulse',d.budget,d.duration),
           'ramp_hold_decay_equal_cost':energy_matched('ramp_hold_decay',d.budget,d.duration),
           'delayed_equal_cost':energy_matched('delayed',d.budget,d.duration)}
    for a in pilot['arms']:
        if a['best_feasible']:
            s=dict(a['best_feasible']['schedule']); s['nodes']=tuple(s['nodes']); specs[a['arm']+'_selected']=Schedule(**s)
    specs={k:s for k,s in specs.items() if s.peak<=d.peak_cap+1e-12}
    rows=[]
    for g in grids:
        dd=replace(d,grid=(g,g+1))
        for atwood,seed in dd.cases('holdout'):
            reference=None
            for name,s in specs.items():
                cfg=MHDConfig(resolution=dd.grid,atwood_number=atwood,seed=seed,b_field_strength=s.peak,
                              b_field_schedule=s.kind,custom_schedule_nodes=s.nodes if s.kind=='custom' else None,
                              time_steps=40,t_end=dd.duration,reynolds_number=dd.reynolds,peclet_number=dd.peclet,
                              magnetic_prandtl=dd.magnetic_prandtl,cfl=dd.cfl)
                times=np.linspace(0,dd.duration,2*dd.samples-1)
                fields=MHDSolver(cfg).run_simulation(save_times=times)
                # Coarse threshold diagnostic derived from the same saved fields, not rerunning dynamics.
                fine=[{'time':float(t),**field_diagnostics(fields[float(t)],fine_thresholds)} for t in times]
                coarse=[]
                for r in fine:
                    curve=r['betti_curve'][::2]
                    score=float(np.trapezoid([abs(x-1)+abs(y-1) for x,y in curve],dd.thresholds)/(dd.thresholds[-1]-dd.thresholds[0]))
                    coarse.append({**r,'betti_curve':curve,'topology_deviation':score})
                if name=='no_field': reference=fine[-1]['width_normalized']
                rows.append({'name':name,'grid':list(dd.grid),'atwood':atwood,'seed':seed,
                             'field_cost':s.cost(dd.duration),'config':asdict(cfg),
                             'base_sampling':summarize(coarse[::2],dd,reference),
                             'dense_time':summarize(coarse,dd,reference),
                             'dense_thresholds':summarize(fine[::2],dd,reference),
                             'dense_both':summarize(fine,dd,reference),'dense_samples':fine})
    return {'status':'post_selection_diagnostic_not_independent_confirmation','grids':grids,
            'fine_thresholds':fine_thresholds,'rows':rows}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot',type=Path,required=True); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--grids',type=int,nargs='+',default=[32,64]); a=p.parse_args()
    out=a.output.resolve()
    if out.exists() or any(out.is_relative_to(ROOT/f) for f in ('manuscript','figures','validation/phase2','validation/phase3')):
        p.error('refusing to overwrite existing/legacy output')
    data=a.pilot.read_bytes(); pilot=json.loads(data)
    if pilot.get('status')!='diagnostic_pilot_not_production': p.error('expected diagnostic pilot')
    for name,digest in pilot['source_sha256'].items():
        if sha256((ROOT/name).read_bytes()).hexdigest()!=digest: p.error('pilot source hash mismatch: '+name)
    r=recheck(pilot,a.grids); r['pilot_sha256']=sha256(data).hexdigest()
    r['recheck_source_sha256']=sha256(Path(__file__).read_bytes()).hexdigest()
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f: json.dump(r,f,indent=2,allow_nan=False); f.write('\n')
    print('Saved recheck:',out)

if __name__=='__main__': main()
