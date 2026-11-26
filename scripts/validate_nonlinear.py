"""Phase 2 solution verification; never writes to manuscript/ or figures/.
Run from repo root: python scripts/validate_nonlinear.py --output runs/nonlinear_verification
Requires NumPy/SciPy. Results are diagnostics, not evidence of optimal control.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import platform
import sys
import time
import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from solver_interface.mhd_solver import MHDConfig, MHDSolver

TIMES = (0., .3, .6, .9, 1.)
# Actual planned parameter values; three representative forcing regimes at all
# three nested resolutions; same initial spectrum and interface thickness.
CASES = {
    'low_unforced': (.1, 0., 'static'),
    'high_unforced': (.5, 0., 'static'),
    'mid_pulse': (.25, .75, 'pulse'),
    'high_static': (.5, .5, 'static'),
}


def integral(s, q):
    """Interior control-volume sum (not a trapezoidal nodal mass)."""
    return float(np.sum(q[1:-1])*s.dx*s.dy)


def energy(s):
    """Laplacian-compatible discrete energy, excluding uniform imposed B.
    The imposed B energy is area*B**2/2, with zero cross term by psi wall BC.
    This diagnostic is not the collocated nodal kinetic-energy quadrature.
    """
    k = .5*integral(s, s.phi*s.omega)
    m = -.5*integral(s, s.psi_m*s._laplacian(s.psi_m))
    p = 2*s.config.atwood_number*s.config.gravity*integral(s, s.grid_y*s.rho)
    return np.array([k,m,p])


def boundary_flux(s):
    """Independent scalar flux calculation at the two interior CV faces.
    Faces lie HALF A CELL from physical walls; numerical advective exchange
    here is not physical wall-normal flux. Dirichlet diffusion is allowed.
    Positive net flux enters the interior control-volume domain.
    """
    q=s.rho
    vy0=.5*(s.v[0]+s.v[1]); vy1=.5*(s.v[-2]+s.v[-1])
    def slope(a,b,c):
        return np.where((a*b>0)&(a*c>0), np.sign(a)*np.minimum(np.minimum(abs(a),abs(b)),abs(c)),0.)
    lo=slope(2*(q[1]-q[0]),.5*(q[2]-q[0]),2*(q[2]-q[1]))
    hi=slope(2*(q[-2]-q[-3]),.5*(q[-1]-q[-3]),2*(q[-1]-q[-2]))
    adv0=vy0*np.where(vy0>=0,q[0],q[1]-.5*lo)
    adv1=vy1*np.where(vy1>=0,q[-2]+.5*hi,q[-1])
    diff0=-(q[1]-q[0])/(s.dy*s.config.peclet_number)
    diff1=-(q[-1]-q[-2])/(s.dy*s.config.peclet_number)
    return np.array([s.dx*np.sum(adv0-adv1),s.dx*np.sum(diff0-diff1),
                     s.dx*(np.sum(abs(adv0))+np.sum(abs(adv1)))])


def rates(s):
    j=-s._laplacian(s.psi_m)
    visc=-integral(s,s.omega**2)/s.config.reynolds_number
    resist=-integral(s,j**2)/(s.config.reynolds_number*s.config.magnetic_prandtl)
    scalar=2*s.config.atwood_number*s.config.gravity*integral(s,s.grid_y*s._laplacian(s.rho))/s.config.peclet_number
    return np.array([visc,resist,scalar])


class AuditedSolver(MHDSolver):
    """Observe RK stages without altering the production RHS or time evolution."""
    def __init__(self, config):
        self.budget=np.zeros(6); self.steps=0; self.min_dt=float('inf'); self.max_dt=0.
        self.stages=[]; self.audit_checkpoint=None
        super().__init__(config)

    def _rhs(self,state,b):
        result=super()._rhs(state,b)
        self.stages.append(np.r_[boundary_flux(self),rates(self)])
        return result

    def _step_pde(self,dt,time_mid):
        if self._preview_checkpoint is not None:
            self.audit_checkpoint=(self.budget.copy(),self.steps,self.min_dt,self.max_dt)
        self.stages=[]
        super()._step_pde(dt,time_mid)
        # SSPRK3 weights for RHS quadrature (1/6, 1/6, 2/3).
        self.budget+=dt*np.asarray([1/6,1/6,2/3])@np.asarray(self.stages)
        self.steps+=1; self.min_dt=min(self.min_dt,dt); self.max_dt=max(self.max_dt,dt)


    def advance(self,t):
        """Audit only monotonically increasing queries; mirror preview rollback."""
        if t < self.current_time:
            raise ValueError("Audit queries must be nondecreasing")
        if t > self.current_time+1e-13 and self._preview_checkpoint is not None:
            self.budget,self.steps,self.min_dt,self.max_dt=self.audit_checkpoint
        return self.generate_density_field(t)


def snapshot(s):
    c=s.rho; d=s.get_state_diagnostics(); e=energy(s)
    profile=c.mean(axis=1)
    width=float(np.trapezoid(4*profile*(1-profile),dx=s.dy))
    mixed=float(np.trapezoid(np.mean(4*c*(1-c),axis=1),dx=s.dy))
    return dict(time=s.current_time,mass=integral(s,c),width=width,molecular_width=mixed,
                kinetic=e[0],induced_magnetic=e[1],potential=e[2],min_c=float(c.min()),max_c=float(c.max()),
                velocity_div=d['max_divergence'],magnetic_div=d['max_magnetic_divergence'],
                wall_adjacent_departure=float(max(np.max(abs(c[1])),np.max(abs(1-c[-2])))),
                wall_strip_departure=float(max(np.max(c[s.grid_y[:,0]<=-.9]),np.max(1-c[s.grid_y[:,0]>=.9]))),
                wall_v=float(np.max(abs(s.v[[0,-1]]))))


def run_one(job):
    case,n,cfl,seed=job
    a,b,protocol=CASES[case]
    cfg=MHDConfig(resolution=(n,n+1),atwood_number=a,b_field_strength=b,b_field_schedule=protocol,cfl=cfl,seed=seed)
    start=time.perf_counter()
    # Independent fresh trajectories for each output not needed: restore budget
    # as well as state when the production solver rolls back a preview step.
    s=AuditedSolver(cfg); rows=[]; fields=[]
    for t in TIMES:
        s.advance(t)
        row=snapshot(s); row.update(zip(('advective_mass','diffusive_mass','gross_advective_mass','viscous_work','resistive_work','scalar_potential_work'),s.budget.tolist()))
        row['mass_residual']=row['mass']-(rows[0]['mass'] if rows else row['mass'])-row['advective_mass']-row['diffusive_mass']
        row['energy_residual']=sum(row[k] for k in ('kinetic','induced_magnetic','potential'))-(sum(rows[0][k] for k in ('kinetic','induced_magnetic','potential')) if rows else sum(row[k] for k in ('kinetic','induced_magnetic','potential')))-sum(row[k] for k in ('viscous_work','resistive_work','scalar_potential_work'))
        rows.append(row); fields.append(np.stack([s.rho,s.u,s.v,s.psi_m]))
    return dict(case=case,n=n,cfl=cfl,seed=seed,config=asdict(cfg),steps=s.steps,min_dt=s.min_dt,max_dt=s.max_dt,seconds=time.perf_counter()-start,rows=rows),np.asarray(fields)


def compare(a,b,fa,fb):
    """Nested-grid or identical-grid RMS errors, at identical physical nodes."""
    stride=b['n']//a['n']
    assert b['n']==stride*a['n']
    fine=fb[:,:,::stride,::stride]
    diff=fa-fine
    return dict(coarse_n=a['n'],fine_n=b['n'],coarse_cfl=a['cfl'],fine_cfl=b['cfl'],
                rows=[dict(time=t,rho_rms=float(np.sqrt(np.mean(d[0]**2))),
                           velocity_rms=float(np.sqrt(np.mean(d[1]**2+d[2]**2))),
                           psi_rms=float(np.sqrt(np.mean(d[3]**2))),
                           width_abs=abs(ra['width']-rb['width']),
                           molecular_width_abs=abs(ra['molecular_width']-rb['molecular_width']))
                      for t,d,ra,rb in zip(TIMES,diff,a['rows'],b['rows'])])


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=2); p.add_argument('--grids',type=int,nargs=3,default=(32,64,128))
    p.add_argument('--cases',nargs='+',choices=tuple(CASES),default=list(CASES)); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--extra-fine',nargs='*',choices=tuple(CASES),default=[],
                   help="Optional 8N grids for selected cases, compared to 4N")
    args=p.parse_args(); grids=sorted(args.grids)
    if grids[1]!=2*grids[0] or grids[2]!=2*grids[1] or grids[0]<32: p.error('require 3 nested grids N,2N,4N, N>=32')
    if args.workers<1 or len(set(args.cases))!=len(args.cases) or len(set(args.extra_fine))!=len(args.extra_fine): p.error("require positive workers and distinct case names")
    if not set(args.extra_fine)<=set(args.cases): p.error("extra-fine cases must also be in --cases")
    out=args.output.resolve()
    if any(out.is_relative_to(ROOT/d) for d in ("figures","manuscript")): p.error("do not write validation into legacy result directories")
    out.mkdir(parents=True,exist_ok=False)
    jobs=[(c,n,.2,args.seed) for c in args.cases for n in grids]
    jobs += [(c,grids[1],cfl,args.seed) for c in args.cases for cfl in (.1,.05)]
    jobs += [(c,2*grids[-1],.2,args.seed) for c in args.extra_fine]
    results={}; failures=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(run_one,j):j for j in jobs}
        from concurrent.futures import as_completed
        for f in as_completed(futures):
            j=futures[f]
            try:
                r,fields=f.result(); results[j]=(r,fields)
                stem=f'{j[0]}_{j[1]}_cfl{j[2]}'
                (out/f'{stem}.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
                np.savez_compressed(out/f'{stem}.npz',fields=fields,times=TIMES)
                print(stem, 'completed',round(r['seconds'],2),'s',flush=True)
            except Exception as e:
                failures.append(dict(job=j,error=repr(e))); print(j,'FAILED',repr(e),flush=True)
    comparisons={}
    for c in args.cases:
        comparisons[c]={}
        for kind,seq in [('spatial',[(c,n,.2,args.seed) for n in grids+([2*grids[-1]] if c in args.extra_fine else [])]),('temporal',[(c,grids[1],cf,args.seed) for cf in (.2,.1,.05)])]:
            comparisons[c][kind]=[compare(results[x][0],results[y][0],results[x][1],results[y][1]) for x,y in zip(seq,seq[1:]) if x in results and y in results]
    summary=dict(environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform()),jobs=len(jobs),failures=failures,comparisons=comparisons,parameters=dict(grids=grids,cases=args.cases,extra_fine=args.extra_fine,seed=args.seed,workers=args.workers))
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    return int(bool(failures))

if __name__=='__main__':
    raise SystemExit(main())
