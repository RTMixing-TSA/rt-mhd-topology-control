"""Phase 4 pilot: fixed-cost open-loop control. Not production validated."""
from dataclasses import asdict, dataclass
import numpy as np
from scipy.optimize import differential_evolution
from solver_interface.mhd_solver import MHDConfig, MHDSolver
from topology_analysis.betti_compute import compute_betti_numbers
from topology_analysis.mixing_metrics import compute_mixing_metrics

# Exact integrals of the squared unit-amplitude canonical schedules over [0,1].
FACTORS = {'static':1., 'delayed':.6, 'pulse':.4,
           'ramp_hold_decay':.3/3+.4+.3*(1+.2+.2**2)/3}

@dataclass(frozen=True)
class Schedule:
    kind: str
    amplitude: float = 0.
    nodes: tuple = ()

    def __post_init__(self):
        if self.kind == 'custom':
            if not self.nodes or self.amplitude != 0 or not np.all(np.isfinite(self.nodes)) or min(self.nodes)<0:
                raise ValueError('custom requires finite nonnegative nodes')
        elif self.kind not in FACTORS or self.nodes or not np.isfinite(self.amplitude) or self.amplitude<0:
            raise ValueError('invalid schedule')

    @property
    def peak(self):
        return float(max(self.nodes) if self.kind=='custom' else self.amplitude)

    def cost(self, T):
        if not np.isfinite(T) or T<=0: raise ValueError('invalid duration')
        if self.kind!='custom': return float(T*FACTORS[self.kind]*self.amplitude**2)
        b=np.asarray(self.nodes,dtype=float)
        if len(b)==1: return float(T*b[0]**2)
        return float(T*np.mean((b[:-1]**2+b[:-1]*b[1:]+b[1:]**2)/3))


def energy_matched(kind, budget, T):
    if kind not in FACTORS or not np.isfinite(budget) or budget<0 or not np.isfinite(T) or T<=0:
        raise ValueError('invalid matching inputs')
    return Schedule(kind,float(np.sqrt(budget/(T*FACTORS[kind]))))


def normalized_schedule(direction,budget,T):
    x=np.asarray(direction,dtype=float)
    if x.ndim!=1 or len(x)<2 or not np.all(np.isfinite(x)) or np.any(x<0) or not np.isfinite(budget) or budget<=0:
        raise ValueError('invalid schedule direction or budget')
    x=x/np.max(x) if np.max(x)>0 else np.ones_like(x)
    raw=Schedule('custom',nodes=tuple(map(float,x)))
    return Schedule('custom',nodes=tuple(map(float,x*np.sqrt(budget/raw.cost(T)))))


@dataclass(frozen=True)
class StudyDesign:
    atwoods: tuple = (.1,)
    train_seeds: tuple = (42,43)
    holdout_seeds: tuple = (44,45)
    grid: tuple = (32,33)
    duration: float = 1.
    samples: int = 7
    thresholds: tuple = tuple(map(float,np.linspace(.1,.9,9)))
    budget: float = .04
    peak_cap: float = .75
    topology_weight: float = 1.
    min_final_width_fraction: float = .5
    max_final_width_fraction: float = 1.1
    max_width_normalized: float = .8
    max_absolute_mixedness: float = .6
    reynolds: float = 1200.
    peclet: float = 1200.
    magnetic_prandtl: float = 1.
    cfl: float = .2

    def __post_init__(self):
        if not self.atwoods or len(set(self.atwoods))!=len(self.atwoods) or any(not 0<a<1 for a in self.atwoods):
            raise ValueError('invalid Atwood numbers')
        seeds=self.train_seeds+self.holdout_seeds
        if not self.train_seeds or not self.holdout_seeds or len(set(seeds))!=len(seeds) or any(not isinstance(s,int) or s<0 for s in seeds):
            raise ValueError('disjoint unique integer seed sets required')
        if len(self.grid)!=2 or any(not isinstance(n,int) or n<4 for n in self.grid) or self.grid[0]<=24 or not isinstance(self.samples,int) or self.samples<2:
            raise ValueError('grid must resolve the fixed perturbation spectrum (nx > 24); samples >= 2')
        if len(self.thresholds)<2 or not np.all(np.isfinite(self.thresholds)) or not 0<self.thresholds[0]<self.thresholds[-1]<1 or np.any(np.diff(self.thresholds)<=0):
            raise ValueError('invalid thresholds')
        pos=(self.duration,self.budget,self.peak_cap,self.topology_weight,self.reynolds,self.peclet,self.magnetic_prandtl,self.cfl)
        if not np.all(np.isfinite(pos)) or min(pos)<=0 or self.cfl>.25 or self.budget>=self.duration*self.peak_cap**2:
            raise ValueError('invalid positive settings or budget leaves no headroom')
        if not (0<=self.min_final_width_fraction<=1<=self.max_final_width_fraction<np.inf and 0<self.max_width_normalized<1 and 0<self.max_absolute_mixedness<1):
            raise ValueError('invalid mixing envelope')

    def cases(self, split):
        if split not in ('train','holdout'): raise ValueError('invalid split')
        return [(a,s) for a in self.atwoods for s in (self.train_seeds if split=='train' else self.holdout_seeds)]


def topology_score(field,thresholds):
    """Sampled level-set deviation from a connected circumferential band (1,1)."""
    c=np.asarray(field,dtype=float)
    if c.ndim!=2 or not c.size or not np.all(np.isfinite(c)) or np.min(c)<-1e-10 or np.max(c)>1+1e-10:
        raise ValueError('invalid concentration')
    m=4*c*(1-c)
    b=[compute_betti_numbers(m>=tau,periodic_x=True) for tau in thresholds]
    curve=[[p['betti_0'],p['betti_1']] for p in b]
    return float(np.trapezoid([abs(x-1)+abs(y-1) for x,y in curve],thresholds)/(thresholds[-1]-thresholds[0])),curve


def field_diagnostics(field,thresholds):
    score,curve=topology_score(field,thresholds)
    m=compute_mixing_metrics(field,periodic_x=True)
    return {**m,'width_normalized':m['mixing_width']/3.,'topology_deviation':score,'betti_curve':curve}


def summarize(records,d,reference):
    times=np.asarray([r['time'] for r in records])
    if len(times)<2 or not np.all(np.diff(times)>0) or times[0]!=0 or times[-1]!=d.duration:
        raise ValueError('trajectory must span [0,T]')
    def avg(k): return float(np.trapezoid([r[k] for r in records],times)/d.duration)
    final=records[-1]['width_normalized']
    maxw=max(r['width_normalized'] for r in records)
    maxm=max(r['absolute_mixedness'] for r in records)
    v={'width_peak':max(0.,maxw-d.max_width_normalized),'absolute_mixedness_peak':max(0.,maxm-d.max_absolute_mixedness),
       'final_width_low':max(0.,d.min_final_width_fraction*reference-final),
       'final_width_high':max(0.,final-d.max_final_width_fraction*reference)}
    return {'classical_score':.5*(avg('width_normalized')+avg('absolute_mixedness')),
            'topology_score':avg('topology_deviation'),'final_width_normalized':final,
            'reference_final_width_normalized':reference,'max_width_normalized':maxw,'max_absolute_mixedness':maxm,
            'mean_width_normalized':avg('width_normalized'),'mean_absolute_mixedness':avg('absolute_mixedness'),
            'violations':v,'violation':float(sum(v.values()))}


def pareto_indices(values):
    x=np.asarray(values,dtype=float)
    if x.ndim!=2 or not x.shape[1] or not np.all(np.isfinite(x)): raise ValueError('invalid objective matrix')
    return [i for i,v in enumerate(x) if not np.any(np.all(x<=v,axis=1)&np.any(x<v,axis=1))]


class ControlledStudy:
    def __init__(self,design):
        self.design=design
        self.cache={}
        self.evaluations={}

    def trajectory(self,schedule,a,seed):
        key=(schedule,a,seed)
        if key not in self.cache:
            d=self.design
            cfg=MHDConfig(resolution=d.grid,atwood_number=a,seed=seed,b_field_strength=schedule.peak,
                          b_field_schedule=schedule.kind,custom_schedule_nodes=schedule.nodes if schedule.kind=='custom' else None,
                          time_steps=40,t_end=d.duration,reynolds_number=d.reynolds,peclet_number=d.peclet,
                          magnetic_prandtl=d.magnetic_prandtl,cfl=d.cfl)
            times=np.linspace(0,d.duration,d.samples)
            states=MHDSolver(cfg).run_simulation(save_times=times)
            self.cache[key]={'config':asdict(cfg),'samples':[{'time':float(t),**field_diagnostics(states[float(t)],d.thresholds)} for t in times]}
        return self.cache[key]

    def evaluate(self,schedule,split):
        key=(schedule,split)
        if key in self.evaluations: return self.evaluations[key]
        d=self.design
        if schedule.peak>d.peak_cap+1e-12: raise ValueError('peak cap exceeded')
        cases=[]
        for a,s in d.cases(split):
            ref=self.trajectory(Schedule('static'),a,s)
            r=self.trajectory(schedule,a,s)
            cases.append({'atwood':a,'seed':s,**r,**summarize(r['samples'],d,ref['samples'][-1]['width_normalized'])})
        c=float(np.mean([x['classical_score'] for x in cases])); t=float(np.mean([x['topology_score'] for x in cases]))
        v=max(x['violation'] for x in cases)
        result={'schedule':asdict(schedule),'split':split,'peak':schedule.peak,'field_cost':schedule.cost(d.duration),
                'classical_score':c,'topology_score':t,'topology_aware_score':c+d.topology_weight*t,
                'violation':v,'feasible':v<=1e-12,'cases':cases}
        self.evaluations[key]=result
        return result

    def optimize(self,arm,*,nodes=3,generations=1,popsize=2,random_seed=2026):
        if arm not in ('classical','topology_aware') or nodes<2 or generations<0 or popsize<1: raise ValueError('invalid settings')
        d=self.design; history=[]
        def objective(x):
            schedule=normalized_schedule(x,d.budget,d.duration)
            if schedule.peak>d.peak_cap+1e-12:
                value=1+(schedule.peak-d.peak_cap)/d.peak_cap
                history.append({'direction':list(map(float,x)),'schedule':asdict(schedule),'field_cost':schedule.cost(d.duration),
                                'peak':schedule.peak,'status':'peak_rejected','search_score':value})
                return value
            r=self.evaluate(schedule,'train'); score=r[arm+'_score']
            value=score/(1+score) if r['feasible'] else 1+r['violation']
            history.append({'direction':list(map(float,x)),'status':'evaluated','search_score':value,**r})
            return value
        rng=np.random.default_rng(random_seed)
        initial=rng.uniform(0,1,(max(5,popsize*nodes),nodes)); initial[0,:]=.5
        res=differential_evolution(objective,[(0,1)]*nodes,init=initial,seed=random_seed,maxiter=generations,
                                   tol=0,atol=0,polish=False,updating='deferred')
        valid=[x for x in history if x['status']=='evaluated' and x['feasible']]
        return {'arm':arm,'settings':{'nodes':nodes,'generations':generations,'popsize':popsize,'random_seed':random_seed},
                'nfev':int(res.nfev),'nit':int(res.nit),'requested_evaluations':len(initial)*(generations+1),
                'termination':str(res.message),'history':history,
                'best_feasible':min(valid,key=lambda x:x['search_score']) if valid else None}

    def comparisons(self,best,split):
        d=self.design; s=Schedule(**{**best['schedule'],'nodes':tuple(best['schedule']['nodes'])})
        schedules=[('optimized',s),('no_field',Schedule('static'))]
        for kind in FACTORS:
            schedules.extend([(kind+'_equal_cost',energy_matched(kind,d.budget,d.duration)),(kind+'_equal_peak',Schedule(kind,s.peak))])
        return [{'name':name,'status':'peak_rejected','schedule':asdict(sch),'field_cost':sch.cost(d.duration),'peak':sch.peak}
                if sch.peak>d.peak_cap+1e-12 else {'name':name,'status':'evaluated',**self.evaluate(sch,split)}
                for name,sch in schedules]
