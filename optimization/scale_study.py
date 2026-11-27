"""Phase 5C development search; confirmation seeds are deliberately inaccessible."""
from dataclasses import asdict, dataclass
import numpy as np
from optimization.controlled_study import Schedule, StudyDesign, normalized_schedule, summarize
from topology_analysis.scale_topology import scale_score
from topology_analysis.mixing_metrics import compute_mixing_metrics

TRAIN_SEEDS = tuple(range(42, 50))
CONFIRM_SEEDS = tuple(range(100, 120))
OPTIMIZER_SEEDS = (2026, 2027, 2028)

@dataclass(frozen=True)
class SearchDesign:
    grid: int = 128
    seeds: tuple = TRAIN_SEEDS
    nodes: int = 5
    population: int = 20
    generations: int = 20  # excludes initialization
    topology_weight: float = 1.
    samples: int = 25
    thresholds: int = 33
    observation_grid: int = 256
    sigma: float = 1/28
    connectivity: int = 2
    budget: float = .04
    peak_cap: float = .75

    def __post_init__(self):
        if (self.grid not in (32,64,128,256,512) or not self.seeds or len(set(self.seeds))!=len(self.seeds)
                or any(s not in TRAIN_SEEDS for s in self.seeds) or self.nodes not in (3,5,7)
                or self.population<5 or self.generations<0 or self.samples<2 or self.thresholds<2
                or self.observation_grid<3 or self.connectivity not in (1,2)
                or not np.isfinite([self.sigma,self.topology_weight,self.budget,self.peak_cap]).all()
                or self.sigma<0 or self.topology_weight<=0 or not 0<self.budget<self.peak_cap**2):
            raise ValueError('invalid development search settings or reserved seed')

    def physical_design(self):
        # summarize only needs the duration and fixed mixing envelope. Never simulate holdout.
        return StudyDesign(train_seeds=self.seeds,holdout_seeds=CONFIRM_SEEDS,grid=(self.grid,self.grid+1),
                           samples=self.samples,budget=self.budget,peak_cap=self.peak_cap,topology_weight=self.topology_weight)


def sample_metrics(c,t,d):
    if not np.isfinite(c).all() or c.min()<-1e-12 or c.max()>1+1e-12:
        raise ValueError('invalid scalar bounds')
    score,curve=scale_score(c,np.linspace(.1,.9,d.thresholds),grid=d.observation_grid,sigma=d.sigma,connectivity=d.connectivity)
    m=compute_mixing_metrics(c,periodic_x=True)
    return {'time':float(t),**m,'width_normalized':m['mixing_width']/3,'topology_deviation':score,'winding_curve':curve}


def aggregate(schedule, cases, refs, d):
    if set(cases)!=set(d.seeds) or set(refs)!=set(d.seeds): raise ValueError('missing or unexpected seed')
    rows=[]
    for seed in d.seeds:
        r=cases[seed]; ref=refs[seed]
        rows.append({'seed':seed,**summarize(r['samples'],d.physical_design(),ref['samples'][-1]['width_normalized']),
                     'trajectory':r['path'],'raw_sha256':r['raw_sha256']})
    c=float(np.mean([r['classical_score'] for r in rows])); t=float(np.mean([r['topology_score'] for r in rows])); v=max(r['violation'] for r in rows)
    return {'schedule':asdict(schedule),'field_cost':schedule.cost(1),'peak':schedule.peak,
            'classical_score':c,'topology_score':t,'topology_aware_score':c+d.topology_weight*t,
            'feasible':v<=1e-12,'violation':v,'cases':rows}


def search_value(row,arm):
    if arm not in ('classical','topology_aware'): raise ValueError('unknown arm')
    if row['status']=='peak_rejected': return 1.+row['peak_violation']
    score=row[arm+'_score']
    return score/(1+score) if row['feasible'] else 1+row['violation']


def differential_search(d,arm,optimizer_seed,evaluate_batch,record=lambda r:None):
    """Fixed-budget DE/rand/1/bin. Same random stream for both arms, no early stop.

    Initial populations and mutation index/crossover draws are paired across arms;
    populations themselves diverge as a legitimate consequence of selection.
    """
    if arm not in ('classical','topology_aware') or optimizer_seed not in OPTIMIZER_SEEDS: raise ValueError('invalid arm or optimizer seed')
    rng=np.random.default_rng(optimizer_seed)
    pop=rng.random((d.population,d.nodes)); pop[0]=.5
    history=[]
    def evaluate(x,g):
        schedules=[normalized_schedule(v,d.budget,1.) for v in x]
        valid=[s for s in schedules if s.peak<=d.peak_cap+1e-12]
        result=evaluate_batch(valid)
        rows=[]
        for i,(v,s) in enumerate(zip(x,schedules)):
            if s.peak>d.peak_cap+1e-12:
                row={'status':'peak_rejected','schedule':asdict(s),'peak':s.peak,'field_cost':s.cost(1.),'peak_violation':(s.peak-d.peak_cap)/d.peak_cap}
            else: row={'status':'evaluated',**result[s]}
            row={**row,'generation':g,'index':i,'direction':v.tolist()}
            row['search_value']=search_value(row,arm); rows.append(row); history.append(row); record(row)
        return np.array([r['search_value'] for r in rows])
    values=evaluate(pop,0)
    for g in range(1,d.generations+1):
        trial=np.empty_like(pop)
        for i in range(d.population):
            a,b,c=rng.choice(np.delete(np.arange(d.population),i),3,replace=False)
            mutant=np.clip(pop[a]+.8*(pop[b]-pop[c]),0,1)
            cross=rng.random(d.nodes)<.7; cross[rng.integers(d.nodes)]=True
            trial[i]=np.where(cross,mutant,pop[i])
        scores=evaluate(trial,g); accept=scores<=values
        pop[accept]=trial[accept]; values[accept]=scores[accept]
    # Deduplicate normalized schedules by exact node values. Tie-break by first evaluation.
    valid={}
    for r in history:
        if r['status']=='evaluated' and r['feasible']:
            valid.setdefault(tuple(r['schedule']['nodes']),r)
    shortlist=sorted(valid.values(),key=lambda r:r['search_value'])[:10]
    return {'arm':arm,'optimizer_seed':optimizer_seed,'nfev':len(history),'requested_evaluations':d.population*(d.generations+1),
            'distinct_feasible':len(valid),'peak_rejections':sum(r['status']=='peak_rejected' for r in history),
            'history':history,'shortlist':shortlist,'best_feasible':shortlist[0] if shortlist else None}
