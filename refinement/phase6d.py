"""Phase 6D-A: read-only 512 concentration diagnostic sensitivity (development only)."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import replace
import multiprocessing as mp
from pathlib import Path
import sys, time
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from refinement import phase6c as c, phase6a as a
from scripts import phase5d_production as prod
from optimization.scale_study import sample_metrics
from optimization.controlled_study import summarize
from topology_analysis.scale_topology import scale_score
import numpy as np

TOL = 1e-12  # replay tolerance, NOT a new scientific convergence bound
BENCH = ('no_field', 'classical_2028_7', 'topology_aware_2028_5')


def variants(d):
    """One factor at a time, all at the 25 actual saved times."""
    return {
        'primary': (d.observation_grid, d.sigma, d.connectivity, d.thresholds),
        'sigma_zero': (256, 0., 2, 33),
        'sigma_half': (256, 1/56, 2, 33),
        'sigma_diffusion': (256, float(np.sqrt(2/1200)), 2, 33),
        'sigma_double': (256, 2/28, 2, 33),
        'threshold65': (256, d.sigma, 2, 65),
        'observation512': (512, d.sigma, 2, 33),
        'four_connected': (256, d.sigma, 1, 33),
    }


def close(actual, expected, path='record'):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            raise ValueError(f'keys differ: {path}')
        for k in expected:
            close(actual[k], expected[k], f'{path}.{k}')
    elif isinstance(expected, (list, tuple)):
        if not isinstance(actual, (list, tuple)) or len(actual) != len(expected):
            raise ValueError(f'length differs: {path}')
        for i, (x, y) in enumerate(zip(actual, expected)):
            close(x, y, f'{path}[{i}]')
    elif isinstance(expected, float):
        if not isinstance(actual, (int, float)) or not np.isfinite(actual) or abs(actual-expected) > TOL:
            raise ValueError(f'scalar replay differs: {path}: {actual} != {expected}')
    elif actual != expected:
        raise ValueError(f'exact replay differs: {path}: {actual} != {expected}')


def diagnose(fields, times, d, original, reference):
    """Recompute primary sample diagnostics, then alternate observation operators."""
    if len(fields) != d.samples or not np.array_equal(times, np.linspace(0, 1, d.samples)):
        raise ValueError('wrong saved times')
    samples = []
    curves = {k: [] for k in variants(d)}
    for i, (field, t) in enumerate(zip(fields, times)):
        row = sample_metrics(field, t, d)
        close(row, original[i], f'sample[{i}]')
        samples.append(row)
        curves['primary'].append(row['topology_deviation'])
        for k, (grid, sigma, conn, count) in variants(d).items():
            if k == 'primary':
                continue
            score, _ = scale_score(field, np.linspace(.1, .9, count), grid=grid,
                                   sigma=sigma, connectivity=conn)
            curves[k].append(score)
    scores = {k: float(np.trapezoid(v, times)) for k, v in curves.items()}
    return summarize(samples, d.physical_design(), reference), scores, curves


def worker(job):
    base, label, seed, schedule, d, expected = job
    start = time.monotonic()
    root = base / f'seed-{seed}'
    row = prod.Store(root, d, 'all').load(schedule, seed, require_raw=True)
    if row is None or row['raw_sha256'] != expected['raw_sha256'] or row['path'] != expected['trajectory']:
        raise ValueError(f'raw identity differs: {label}/{seed}')
    fields = a.verified_fields(root, expected, 512, d.samples)
    summary, scores, curves = diagnose(fields, np.linspace(0, 1, d.samples), d,
                                       row['samples'], expected['reference_final_width_normalized'])
    close({**summary, 'seed': seed, 'trajectory': row['path'], 'raw_sha256': row['raw_sha256']}, expected)
    return {'label': label, 'seed': seed, 'raw_sha256': row['raw_sha256'],
            'scores': scores, 'time_curves': curves, 'primary_summary': summary,
            'seconds': time.monotonic()-start}


def load_inputs(base):
    p, f, q = c.checked_inputs(base/'plan.json', base/'refinement-256.json', base/'selection-512-v2.json')
    z = prod.read_checked(base/'refinement-512.json')
    c.req(z['status']=='development_only' and z['confirmation_gate']=='closed' and a.same(z['selection'],q), '512 provenance mismatch')
    c.req(z['trajectories']==144 and set(z['results'])==set(q['labels']), '512 coverage mismatch')
    c.req(len(z['manifests'])==8 and {m['seed'] for m in z['manifests']}==set(a.TRAIN_SEEDS), 'manifest coverage mismatch')
    c.req(len({m['git_head'] for m in z['manifests']})==1 and len({m['calibration']['reference'] for m in z['manifests']})==1, 'inconsistent production identity')
    d=replace(a.design(p),grid=512)
    ss=a.schedules(p)
    for label, result in z['results'].items():
        c.req(a.same(result['schedule'],p['entries'][label]['schedule']), 'schedule changed')
        c.req([r['seed'] for r in result['cases']]==list(a.TRAIN_SEEDS), 'case coverage mismatch')
        for r in result['cases']:
            c.req(r['trajectory']==c.pathkey(ss[label],r['seed']), 'trajectory identity changed')
    c.req(len({r['trajectory'] for v in z['results'].values() for r in v['cases']})==144, 'duplicate trajectory')
    return p,q,z,d,ss


def compare_all(rows, labels):
    """No exclusions; all matched contrasts at each observation setting."""
    lookup={(r['label'],r['seed']):r for r in rows}
    c.req(len(lookup)==len(rows)==len(labels)*len(a.TRAIN_SEEDS) and set(lookup)=={(l,s) for l in labels for s in a.TRAIN_SEEDS}, 'comparison coverage mismatch')
    settings=list(rows[0]['scores'])
    results={}
    for k in settings:
        means={l:float(np.mean([lookup[l,s]['scores'][k] for s in a.TRAIN_SEEDS])) for l in labels}
        contrasts={}
        for t in labels:
            if not t.startswith('topology_aware_'): continue
            for l in labels:
                if not (l.startswith('classical_') or l in ('static','pulse','delayed','ramp_hold_decay')): continue
                delta=[lookup[l,s]['scores'][k]-lookup[t,s]['scores'][k] for s in a.TRAIN_SEEDS]
                contrasts[l+'__vs__'+t]={'per_seed':delta,'mean':float(np.mean(delta)),
                    'positive':sum(x>TOL for x in delta),'negative':sum(x< -TOL for x in delta),
                    'ties':sum(abs(x)<=TOL for x in delta)}
        results[k]={'schedule_means':means,'contrasts':contrasts}
    return results


def run(base, workers, benchmark):
    c.req(1<=workers<=4,'workers must be 1–4')
    p,q,z,d,ss=load_inputs(base)
    env=prod.environment()
    c.req(a.numerical_env(env)==p['training_env'],'numerical environment differs from production')
    # Dedicated sibling: never write to any original seed, shard, or summary.
    out=base/'diagnostic-512-v1'
    ident={'status':'development_only','confirmation_gate':'closed','parent512':c.sha(z),
           'runner':prod.digest(Path(__file__).read_bytes().replace(b'\r\n',b'\n')),
           'environment':a.numerical_env(env),'variants':variants(d),'replay_tolerance':TOL}
    jobs=[]
    for seed in a.TRAIN_SEEDS:
        for label in q['labels']:
            if benchmark and (seed!=42 or label not in BENCH): continue
            jobs.append((base,label,seed,ss[label],d,z['results'][label]['cases'][seed-42]))
    def checkpoint(j): return out/'cases'/f'{j[1]}--{j[2]}.json'
    with prod.run_lock(out):
        m=out/'manifest.json'
        if m.exists(): c.req(a.same(prod.read_checked(m),ident),'diagnostic resume identity differs')
        else:
            c.req(all(x.name=='.run.lock' for x in out.iterdir()), 'unexpected existing diagnostic output')
            prod.write_checked(m,ident)
        # Verify each source batch completion and all raw hashes before analysis.
        for seed in sorted({j[2] for j in jobs}):
            manifest=next(m for m in z['manifests'] if m['seed']==seed)
            c.req(manifest['kind']=='production' and manifest['plan']==c.sha(p) and manifest['selection']==c.sha(q) and manifest['runner']==c.source(), 'batch provenance mismatch')
            c.read_batch(p,base/f'seed-{seed}',manifest,c.seed_jobs(p,q,seed))
            print(f'Verified original seed {seed}',flush=True)
        rows=[]; pending=[]
        for j in jobs:
            path=checkpoint(j)
            if path.exists():
                r=prod.read_checked(path)
                c.req((r['label'],r['seed'],r['raw_sha256'])==(j[1],j[2],j[5]['raw_sha256']), 'checkpoint mismatch')
                c.req(set(r['scores'])==set(variants(d)) and set(r['time_curves'])==set(variants(d)), 'checkpoint settings mismatch')
                for k,v in r['time_curves'].items():
                    c.req(len(v)==d.samples and np.isfinite(v).all() and abs(r['scores'][k]-np.trapezoid(v,np.linspace(0,1,d.samples)))<=TOL,'checkpoint score mismatch')
                rows.append(r)
            else: pending.append(j)
        print(f'{len(jobs)} cases; {len(rows)} reused; {len(pending)} pending',flush=True)
        start=time.monotonic(); active={}; index=0; reason=None; last=start
        resources=prod.Resources(out,1.5,10)
        with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),initializer=prod.init_worker) as pool:
            while active or (index<len(pending) and reason is None):
                try:
                    reason=reason or resources.check()
                    while reason is None and index<len(pending) and len(active)<workers:
                        j=pending[index]; active[pool.submit(worker,j)]=j; index+=1
                    if not active: break
                    done,_=wait(active,timeout=2,return_when=FIRST_COMPLETED)
                    for f in done:
                        j=active.pop(f)
                        try:
                            r=f.result(); prod.write_checked(checkpoint(j),r); rows.append(r)
                            print(f'{len(rows)}/{len(jobs)} {j[1]} seed {j[2]}: {r["seconds"]:.1f}s',flush=True)
                        except Exception as e:
                            reason=reason or repr(e); print(f'FAILED {j[1]}/{j[2]}: {e!r}',flush=True)
                    if time.monotonic()-last>=30:
                        print(f'{len(rows)}/{len(jobs)} complete; {len(active)} active',flush=True); last=time.monotonic()
                except KeyboardInterrupt:
                    if reason=='interrupted': raise
                    reason='interrupted'; print('Stopping admissions; completing active cases.',flush=True)
        if reason is not None or len(rows)!=len(jobs): raise RuntimeError(f'incomplete; checkpoints preserved: {reason}')
        rows.sort(key=lambda r:(r['label'],r['seed']))
        if benchmark:
            print(f'BENCHMARK COMPLETE: {time.monotonic()-start:.1f}s this session; per-case times {[round(r["seconds"],1) for r in rows]}',flush=True)
            return
        refs={r['seed']:r['primary_summary']['final_width_normalized'] for r in rows if r['label']=='no_field'}
        for r in rows:
            close(r['primary_summary']['reference_final_width_normalized'],refs[r['seed']], 'raw no-field width reference')
        c.req(ident['runner']==prod.digest(Path(__file__).read_bytes().replace(b'\r\n',b'\n')) and p['source']==a.normalized_source() and q['runner']==c.source(), 'source changed during analysis')
        result={'identity':ident,'cases':rows,'comparisons':compare_all(rows,q['labels'])}
        path=out/'result.json'
        if path.exists(): c.req(a.same(prod.read_checked(path),result),'existing result differs')
        else: prod.write_checked(path,result)
        print(f'COMPLETE: {path}; 144 cases; confirmation closed',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base',type=Path,default=ROOT/'runs/phase6')
    ap.add_argument('--workers',type=int,default=2)
    ap.add_argument('--benchmark',action='store_true')
    x=ap.parse_args(); run(x.base.resolve(),x.workers,x.benchmark)

if __name__=='__main__': main()
