"""Restartable, training-only execution of the unchanged Phase 5C search.

Checkpoint unit: one completed trajectory + one evaluation record. Replay the
original DE from its fixed RNG seed, using verified on-disk checkpoints. No
confirmation mode. Never silently repair, overwrite or drop a failed result.
"""
from __future__ import annotations
import argparse
import ctypes
import hashlib
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import asdict

# Set BEFORE importing numerical libraries, including in spawned workers.
THREAD_ENV = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
              'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')
if __name__ == '__main__':
    for _key in THREAD_ENV:
        os.environ[_key] = '1'
import numpy as np
import scipy
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from optimization.controlled_study import FACTORS, Schedule, energy_matched
from optimization.scale_study import (OPTIMIZER_SEEDS, SearchDesign, TRAIN_SEEDS,
                                      aggregate, differential_search, sample_metrics)
from scripts.phase5c_search import config, hashes, schedule_id
from solver_interface.mhd_solver import MHDSolver

GIB = 1024**3
SCHEMA = 1
ARMS = ('classical', 'topology_aware')


class Paused(RuntimeError):
    """Safe stop; completed checkpoints remain available for replay."""


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def atomic_bytes(path, data):
    """Publish only a complete fsynced file; a single locked parent owns writes."""
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.pending-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if path.exists():
            raise FileExistsError(path)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def atomic_json(path, value):
    atomic_bytes(path, canonical(value) + b'\n')


def read_json(path):
    return json.loads(path.read_bytes())


def write_checked(path, value):
    atomic_json(path, {'sha256': digest(canonical(value)), 'payload': value})


def read_checked(path):
    envelope = read_json(path)
    value = envelope['payload']
    if digest(canonical(value)) != envelope['sha256']:
        raise ValueError(f'checkpoint checksum mismatch: {path}')
    return value


@contextmanager
def run_lock(out):
    """OS lock released on process exit, even after a crash; never remove lock file."""
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.run.lock').open('a+b') as f:
        if f.seek(0, os.SEEK_END) == 0:
            f.write(b'0'); f.flush()
        f.seek(0)
        if os.name == 'nt':
            import msvcrt
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as e:
                raise RuntimeError(f'run already locked: {out}') from e
            try:
                yield
            finally:
                f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as e:
                raise RuntimeError(f'run already locked: {out}') from e
            try:
                yield
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)


def available_memory():
    """Available physical RAM, not merely unused pages. None if unsupported."""
    if os.name == 'nt':
        class MemoryStatus(ctypes.Structure):
            _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
                (k, ctypes.c_ulonglong) for k in ('total', 'available', 'total_page',
                                                  'avail_page', 'total_virtual',
                                                  'avail_virtual', 'avail_extended')]
        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError('GlobalMemoryStatusEx failed')
        return int(status.available)
    if sys.platform.startswith('linux'):
        info = Path('/proc/meminfo').read_text()
        free = int(next(s.split()[1] for s in info.splitlines() if s.startswith('MemAvailable:'))) * 1024
        # Also respect a cgroup v2 limit when running in a container.
        try:
            lim = Path('/sys/fs/cgroup/memory.max').read_text().strip()
            if lim != 'max':
                free = min(free, max(0, int(lim) - int(Path('/sys/fs/cgroup/memory.current').read_text())))
        except (OSError, ValueError):
            pass
        return free
    return None


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def environment():
    return {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__,
            'platform': platform.platform(), 'machine': platform.machine(),
            'executable': sys.executable,
            'packages': subprocess.check_output([sys.executable, '-m', 'pip', 'freeze', '--all'],
                                                 cwd=ROOT, text=True).splitlines(),
            'thread_environment': {k: os.environ.get(k) for k in THREAD_ENV}}


def identity(d, seed, retention):
    if git('status', '--porcelain'):
        raise ValueError('commit or safely resolve local changes before starting; run outputs belong in runs/ or outside Git')
    return {'schema': SCHEMA, 'status': 'development_only', 'confirmation_gate': 'closed',
            'design': asdict(d), 'optimizer_seeds': [seed], 'retention': retention,
            'environment': environment(), 'local_git_head': git('rev-parse', 'HEAD'),
            'source_sha256': hashes()}


def validate_output(out):
    out = out.resolve()
    if out == ROOT / 'runs' or (out.is_relative_to(ROOT) and not out.is_relative_to(ROOT / 'runs')):
        raise ValueError('use a dedicated child of runs/ or a dedicated external directory')
    return out


def baseline_schedules(d):
    return {'no_field': Schedule('static'), **{k: energy_matched(k, d.budget, 1.) for k in FACTORS}}


def trajectory_path(s, seed):
    return Path('trajectories') / schedule_id(s) / str(seed)


def keep_initial(s, seed, retention):
    # Prespecified, outcome-independent 1% of custom candidate trajectories.
    # All canonical controls and all shortlisted candidates are retained.
    return retention == 'all' or s.kind != 'custom' or int(digest(f'{schedule_id(s)}:{seed}'.encode()), 16) % 100 == 0


def init_worker():
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def compute(job):
    d, s, seed, keep = job
    start = time.monotonic()
    cfg = config(d, s, seed)  # training-seed guard from Phase 5C
    times = np.linspace(0, 1, d.samples)
    states = MHDSolver(cfg).run_simulation(save_times=times)
    fields = np.stack([states[float(t)] for t in times])
    records = [sample_metrics(c, t, d) for t, c in zip(times, fields)]
    buf = io.BytesIO()
    np.savez_compressed(buf, times=times, fields=fields)
    raw = buf.getvalue()
    row = {'path': trajectory_path(s, seed).as_posix(), 'seed': seed,
           'config': asdict(cfg), 'schedule': asdict(s), 'raw_sha256': digest(raw),
           'raw_bytes': len(raw), 'samples': records, 'seconds': time.monotonic()-start,
           'initial_raw_retained': bool(keep)}
    # Omitted fields still have their original compressed-byte hash. No worker
    # writes into the checkpoint store; only the parent can commit a result.
    return row, raw if keep else None


def stable_row(row):
    return {k: v for k, v in row.items() if k not in ('seconds', 'initial_raw_retained')}


class Store:
    def __init__(self, out, design, retention):
        self.out, self.d, self.retention = out, design, retention

    def path(self, s, seed):
        return self.out / trajectory_path(s, seed)

    def load(self, s, seed, *, require_raw=False):
        path = self.path(s, seed)
        if not path.exists():
            return None
        row = read_checked(path / 'record.json')
        if (row['seed'] != seed or row['path'] != trajectory_path(s, seed).as_posix()
                or canonical(row['schedule']) != canonical(asdict(s))
                or canonical(row['config']) != canonical(asdict(config(self.d, s, seed)))
                or row['initial_raw_retained'] != keep_initial(s, seed, self.retention)
                or len(row['samples']) != self.d.samples
                or not np.array_equal([r['time'] for r in row['samples']], np.linspace(0, 1, self.d.samples))):
            raise ValueError(f'invalid trajectory identity: {path}')
        raw = path / 'fields.npz'
        if raw.exists():
            if raw.stat().st_size != row['raw_bytes'] or file_digest(raw) != row['raw_sha256']:
                raise ValueError(f'raw checksum mismatch: {raw}')
        elif require_raw or row['initial_raw_retained']:
            raise ValueError(f'required raw file missing: {raw}')
        return row

    def commit(self, s, seed, row, raw, *, promote=False):
        path = self.path(s, seed)
        if raw is not None and (len(raw) != row['raw_bytes'] or digest(raw) != row['raw_sha256']):
            raise ValueError('worker payload checksum mismatch')
        old = self.load(s, seed)
        if promote:
            if old is None or raw is None or canonical(stable_row(old)) != canonical(stable_row(row)):
                raise ValueError(f'promoted trajectory differs from original: {path}')
            if not (path / 'fields.npz').exists():
                atomic_bytes(path / 'fields.npz', raw)
            return old
        if old is not None:
            raise ValueError(f'refusing to overwrite completed trajectory: {path}')
        if (raw is not None) != keep_initial(s, seed, self.retention):
            raise ValueError('retention policy mismatch')
        path.parent.mkdir(parents=True, exist_ok=True)
        # A crash before directory publication leaves only an ignored staging
        # directory, not a seemingly completed trajectory. Never delete it automatically.
        stage = Path(tempfile.mkdtemp(prefix='.pending-', dir=path.parent))
        if raw is not None:
            atomic_bytes(stage / 'fields.npz', raw)
        write_checked(stage / 'record.json', row)
        if path.exists():
            raise FileExistsError(path)
        stage.rename(path)
        return self.load(s, seed)


class Resources:
    def __init__(self, out, mem_gib, disk_gib):
        self.out, self.mem, self.disk = out, mem_gib*GIB, disk_gib*GIB
        self.min_mem = None
        self.min_disk = None

    def check(self):
        free = shutil.disk_usage(self.out).free
        mem = available_memory()
        self.min_disk = free if self.min_disk is None else min(self.min_disk, free)
        if mem is not None:
            self.min_mem = mem if self.min_mem is None else min(self.min_mem, mem)
        if free < self.disk:
            return f'free disk below {self.disk/GIB:.2f} GiB ({free/GIB:.2f} GiB available)'
        if mem is not None and mem < self.mem:
            return f'available RAM below {self.mem/GIB:.2f} GiB ({mem/GIB:.2f} GiB available)'
        return None

    def report(self):
        return {'min_available_ram_bytes': self.min_mem, 'min_free_disk_bytes': self.min_disk}


def dispatch(pool, jobs, workers, resources, on_done, label):
    """Bound in-flight tasks, drain on first Ctrl+C/low resource, checkpoint each result.

    Worker failure is never scored as an infeasible candidate. Completed results
    are retained; an uncompleted task is deterministically retried on resume.
    """
    jobs = list(jobs)
    if not jobs:
        return
    start = last = time.monotonic()
    pending = {}
    done_count = 0
    index = 0
    reason = None
    while pending or (index < len(jobs) and reason is None):
        try:
            reason = reason or resources.check()
            while reason is None and index < len(jobs) and len(pending) < workers:
                j = jobs[index]
                pending[pool.submit(compute, j)] = j
                index += 1
            if not pending:
                break
            done, _ = wait(pending, timeout=2, return_when=FIRST_COMPLETED)
            # Keep futures pending until their parent-side checkpoint has been committed.
            for f in done:
                j = pending[f]
                try:
                    row, raw = f.result()
                    on_done(j, row, raw)
                    done_count += 1
                except Exception as e:
                    reason = reason or f'{type(e).__name__}: {e}'
                    print(f'FAILED {label}: seed {j[2]}, schedule {schedule_id(j[1])}: {e!r}', flush=True)
                    try:
                        atomic_json(resources.out/'failures'/f'{time.time_ns()}.json',
                                    {'label':label,'seed':j[2],'schedule':asdict(j[1]),
                                     'design':asdict(j[0]),'error':repr(e),'traceback':traceback.format_exc()})
                    except OSError as log_error:
                        print(f'Could not save failure record: {log_error!r}',file=sys.stderr,flush=True)
                pending.pop(f)
            now = time.monotonic()
            if now-last >= 10 or done_count == len(jobs):
                eta = (now-start)*(len(jobs)-done_count)/done_count if done_count else None
                remaining = f'; batch ETA ~{eta:.0f}s' if eta is not None else ''
                print(f'{label}: {done_count}/{len(jobs)} new trajectories; {len(pending)} active; {now-start:.1f}s{remaining}', flush=True)
                last = now
        except KeyboardInterrupt:
            if reason == 'interrupted by user':
                raise
            reason = 'interrupted by user'
            print('Pause requested. Finishing active tasks and saving their checkpoints; no new tasks will start.', flush=True)
    if reason is not None:
        raise Paused(reason)
    if done_count != len(jobs):
        raise RuntimeError('incomplete batch')


class DiskEvaluator:
    def __init__(self, d, store, pool, workers, resources, source, *, readonly=False):
        self.d, self.store, self.pool, self.workers = d, store, pool, workers
        self.resources, self.source, self.readonly = resources, source, readonly
        self.hits = self.new = self.batch = 0
        self.seen = {}  # small scalar timing map, not arrays or sample histories

    def __call__(self, schedules):
        if hashes() != self.source:
            raise RuntimeError('source changed during run')
        d = self.d
        ref = Schedule('static')
        unique = list(dict.fromkeys([ref, *schedules]))
        jobs = []
        rows = {}  # only one DE population batch held in memory
        for s in unique:
            for seed in d.seeds:
                row = self.store.load(s, seed)
                if row is None:
                    jobs.append((d, s, seed, keep_initial(s, seed, self.store.retention)))
                else:
                    self.hits += 1
                    rows[s, seed] = row
        self.batch += 1
        if jobs:
            if self.readonly:
                raise ValueError('missing trajectory checkpoint during audit')
            def save(j, row, raw):
                _, s, seed, _ = j
                rows[s, seed] = self.store.commit(s, seed, row, raw)
                self.new += 1
            dispatch(self.pool, jobs, self.workers, self.resources, save, f'batch {self.batch}')
        for s in unique:
            for seed in d.seeds:
                key = (s, seed)
                self.seen[key] = rows[key]['seconds']
        refs = {seed: rows[ref, seed] for seed in d.seeds}
        return {s: aggregate(s, {seed: rows[s, seed] for seed in d.seeds}, refs, d) for s in schedules}


def schedule_from(row):
    s = row['schedule']
    return Schedule(s['kind'], s['amplitude'], tuple(s['nodes']))


def build_result(d, seed, ev, out, readonly=False):
    base = baseline_schedules(d)
    baseline = ev(list(base.values()))
    searches = []
    start = time.monotonic()
    new_at_start = ev.new
    total = 2*d.population*(d.generations+1)
    processed = 0
    for arm in ARMS:
        n = 0
        def log(row):
            nonlocal n, processed
            if row['generation']*d.population+row['index'] != n:
                raise RuntimeError('unexpected DE record order')
            path = out / 'evaluations' / f'{arm}_{seed}' / f'{n:05d}.json'
            if path.exists():
                if canonical(read_checked(path)) != canonical(row):
                    raise ValueError(f'DE replay mismatch: {path}')
            elif readonly:
                raise ValueError(f'missing DE checkpoint: {path}')
            else:
                write_checked(path, row)
            n += 1
            processed += 1
            if n % d.population == 0 and not readonly:
                elapsed = time.monotonic()-start
                new_since_start = ev.new-new_at_start
                # Worst-case remaining unique candidate simulations plus shortlist
                # reproduction, projected from observed new-work throughput. Cache
                # hits and replay can make the actual remaining work much smaller.
                eta = ((total-processed)*len(d.seeds)+2*10*len(d.seeds))*elapsed/new_since_start if new_since_start else None
                estimate = f'; rough upper-work ETA ~{eta/3600:.2f}h' if eta is not None else ''
                print(f'{arm} seed {seed}: generation {row["generation"]}/{d.generations}; '
                      f'{processed}/{total} paired candidate evaluations ({100*processed/total:.1f}%); '
                      f'{ev.new} new trajectories this session; {elapsed:.1f}s search elapsed{estimate}', flush=True)
        searches.append(differential_search(d, arm, seed, ev, log))
        saved = sorted((out / 'evaluations' / f'{arm}_{seed}').glob('[0-9]*.json'))
        if [p.name for p in saved] != [f'{i:05d}.json' for i in range(n)]:
            raise ValueError('unexpected evaluation checkpoint files')
    return {'status': 'development_only', 'confirmation_gate': 'closed',
            'baselines': {k: baseline[v] for k, v in base.items()}, 'searches': searches,
            'unique_trajectories': len(ev.seen), 'trajectory_seconds': list(ev.seen.values())}


def require_finalists(d, store, result, pool, workers, resources, *, readonly=False):
    # Every shortlisted schedule in BOTH arms, not only the winning ones.
    finalist = list(dict.fromkeys(schedule_from(r) for a in result['searches'] for r in a['shortlist']))
    jobs = []
    for s in finalist:
        for seed in d.seeds:
            old = store.load(s, seed)
            if old is None:
                raise ValueError('missing finalist record')
            if not (store.path(s, seed) / 'fields.npz').exists():
                if readonly:
                    raise ValueError('missing shortlisted raw fields')
                jobs.append((d, s, seed, True))
    def save(j, row, raw):
        _, s, seed, _ = j
        store.commit(s, seed, row, raw, promote=True)
    dispatch(pool, jobs, workers, resources, save, 'shortlist raw-field reproduction')
    for s in finalist:
        for seed in d.seeds:
            store.load(s, seed, require_raw=True)
    return len(finalist)*len(d.seeds)


def audit_store(store, seen):
    expected = {store.path(s, seed) for s, seed in seen}
    actual = {p.parent for p in (store.out/'trajectories').glob('*/[0-9]*/record.json')}
    if actual != expected:
        raise ValueError('unexpected or missing completed trajectory checkpoints')
    raw_paths = [p/'fields.npz' for p in actual if (p/'fields.npz').exists()]
    return {'trajectory_records': len(actual), 'retained_raw_files': len(raw_paths),
            'retained_raw_bytes': sum(p.stat().st_size for p in raw_paths)}


def execute(d, seed, out, workers, retention, resume, resources, *, verify=False):
    with run_lock(out):
        expected = identity(d, seed, retention)
        manifest_path = out/'manifest.json'
        if manifest_path.exists():
            if not (resume or verify):
                raise FileExistsError('run exists; use --resume with identical design and environment')
            if canonical(read_json(manifest_path)) != canonical(expected):
                raise ValueError('resume refused: commit, source, package environment or scientific configuration changed')
        else:
            if resume or verify or any(p.name != '.run.lock' for p in out.iterdir()):
                raise ValueError('no valid manifest; use a fresh directory, preserve this one')
            atomic_json(manifest_path, expected)
        if (out/'result.json').exists() and not verify:
            raise ValueError('run already completed; use verify instead')
        start = time.monotonic()
        store = Store(out, d, retention)
        if verify:
            ev = DiskEvaluator(d, store, None, workers, resources, expected['source_sha256'], readonly=True)
            result = build_result(d, seed, ev, out, True)
            result['shortlist_raw_count'] = require_finalists(d, store, result, None, workers, resources, readonly=True)
            result['storage'] = audit_store(store, ev.seen)
            saved = read_json(out/'result.json')
            if any(canonical(saved[k]) != canonical(v) for k,v in result.items()):
                raise ValueError('completed result does not match replay')
            print(f'VERIFIED {result["unique_trajectories"]} trajectories and both complete DE histories.', flush=True)
            return saved
        sessions = out/'sessions'
        sessions.mkdir(exist_ok=True)
        tag = str(time.time_ns())
        atomic_json(sessions/f'{tag}-start.json', {'workers': workers, 'resume': resume,
                    'min_ram_gib': resources.mem/GIB, 'min_disk_gib': resources.disk/GIB})
        ev = None
        try:
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn'), initializer=init_worker) as pool:
                ev = DiskEvaluator(d, store, pool, workers, resources, expected['source_sha256'])
                result = build_result(d, seed, ev, out)
                result['shortlist_raw_count'] = require_finalists(d, store, result, pool, workers, resources)
            result['storage'] = audit_store(store, ev.seen)
            if hashes() != expected['source_sha256'] or git('rev-parse','HEAD') != expected['local_git_head']:
                raise RuntimeError('source or commit changed during run')
            result.update({'cache_hits': ev.hits, 'seconds': time.monotonic()-start,
                           'retention': retention, 'run_schema': SCHEMA})
            atomic_json(out/'result.json', result)
            print(f'COMPLETE {out}: {result["unique_trajectories"]} unique trajectories; confirmation remains closed.', flush=True)
            status = 'complete'
        except BaseException as e:
            status = 'paused_or_failed'
            atomic_json(sessions/f'{tag}-end.json', {'status':status, 'error':repr(e), 'seconds':time.monotonic()-start,
                        'new_trajectories': ev.new if ev else 0, **resources.report()})
            raise
        atomic_json(sessions/f'{tag}-end.json', {'status':status, 'seconds':time.monotonic()-start,
                    'new_trajectories': ev.new, **resources.report()})
        return result


def benchmark(out, worker_counts, mem_gib, disk_gib):
    d = SearchDesign()
    schedules = [Schedule('static'), energy_matched('ramp_hold_decay', d.budget, 1.)]
    jobs = [(d,s,seed,False) for s in schedules for seed in TRAIN_SEEDS]
    with run_lock(out):
        if any(p.name != '.run.lock' for p in out.iterdir()):
            raise ValueError('benchmark requires a fresh output directory')
        atomic_json(out/'manifest.json', identity(d, 2026, 'benchmark_no_raw'))
        results = []
        reference = None
        for workers in worker_counts:
            resources = Resources(out,mem_gib,disk_gib)
            records = {}
            start = time.monotonic()
            def save(j,row,raw):
                records[row['path']] = row
                write_checked(out/f'workers-{workers}'/trajectory_path(j[1],j[2])/'record.json',row)
            print(f'Benchmark {workers} workers: {len(jobs)} identical 128-grid trajectories',flush=True)
            try:
                with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),initializer=init_worker) as pool:
                    dispatch(pool,jobs,workers,resources,save,f'benchmark {workers}')
                signatures = {k:digest(canonical(stable_row(v))) for k,v in records.items()}
                if reference is None: reference = signatures
                elif signatures != reference: raise ValueError('worker configurations produced differing numerical results')
                seconds = time.monotonic()-start
                row={'workers':workers,'status':'complete','seconds':seconds,'trajectories':len(jobs),
                     'trajectories_per_second':len(jobs)/seconds,
                     'mean_raw_bytes':float(np.mean([r['raw_bytes'] for r in records.values()])),
                     'max_raw_bytes':max(r['raw_bytes'] for r in records.values()),
                     'mean_record_bytes':float(np.mean([len(canonical(r)) for r in records.values()])),
                     **resources.report()}
            except Paused as e:
                row={'workers':workers,'status':'paused','reason':str(e),'trajectories':len(records),
                     'seconds':time.monotonic()-start,**resources.report()}
                results.append(row); atomic_json(out/f'workers-{workers}-summary.json',row)
                break
            results.append(row); atomic_json(out/f'workers-{workers}-summary.json',row)
        complete=[r for r in results if r['status']=='complete']
        best=max(complete,key=lambda r:r['trajectories_per_second']) if complete else None
        atomic_json(out/'result.json',{'status':'development_only','confirmation_gate':'closed','results':results,
                    'fastest_tested_workers':best['workers'] if best else None,
                    'estimated_upper_training_hours':(2*3*20*21*8+3*5*8+3*2*10*8)/best['trajectories_per_second']/3600 if best else None,
                    'estimated_full_raw_training_gib':(2*3*20*21*8+3*5*8)*best['mean_raw_bytes']/GIB if best else None,
                    'estimated_sampled_raw_training_gib':(.01*2*3*20*21*8+3*5*8+3*2*10*8)*best['mean_raw_bytes']/GIB if best else None,
                    'estimated_trajectory_record_gib':(2*3*20*21*8+3*5*8)*best['mean_record_bytes']/GIB if best else None})
        print(json.dumps(read_json(out/'result.json'),indent=2),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command',required=True)
    for name in ('train','verify','benchmark'):
        q=sub.add_parser(name)
        q.add_argument('--output',type=Path,required=True)
        q.add_argument('--workers',type=int,nargs='+' if name=='benchmark' else None,default=[1,2,4,6,8] if name=='benchmark' else 4)
        q.add_argument('--min-ram-gib',type=float,default=1.5)
        q.add_argument('--min-disk-gib',type=float,default=5.)
        if name!='benchmark':
            q.add_argument('--optimizer-seed',type=int,choices=OPTIMIZER_SEEDS,required=True)
            q.add_argument('--profile',choices=('pilot','training'),default='training')
            q.add_argument('--retention',choices=('sampled','all'),default='sampled')
            if name=='train': q.add_argument('--resume',action='store_true')
    a=p.parse_args()
    out=validate_output(a.output)
    counts=a.workers if isinstance(a.workers,list) else [a.workers]
    if not counts or len(set(counts))!=len(counts) or any(n<1 for n in counts) or not np.isfinite([a.min_ram_gib,a.min_disk_gib]).all() or min(a.min_ram_gib,a.min_disk_gib)<=0:
        p.error('positive unique workers and positive resource reserves required')
    try:
        if a.command=='benchmark':
            benchmark(out,counts,a.min_ram_gib,a.min_disk_gib)
        else:
            d=SearchDesign(grid=64,seeds=(42,43),population=5,generations=1) if a.profile=='pilot' else SearchDesign()
            execute(d,a.optimizer_seed,out,a.workers,a.retention,getattr(a,'resume',False),
                    Resources(out,a.min_ram_gib,a.min_disk_gib),verify=a.command=='verify')
    except (Paused,KeyboardInterrupt) as e:
        print(f'STOPPED: {e}. Completed records are preserved. Training can resume with --resume.',file=sys.stderr,flush=True)
        return 2
    return 0

if __name__=='__main__':
    # Explicitly install a parent Ctrl+C handler even when the launcher
    # inherited SIG_IGN (e.g. noninteractive shells). Spawned workers ignore it.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    mp.freeze_support()
    raise SystemExit(main())
