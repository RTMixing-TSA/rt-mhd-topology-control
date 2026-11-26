"""Reanalyze Phase 2 raw snapshots without rerunning or changing the solver.

Usage: python scripts/validate_topology.py --input <extracted phase2 archive>
       --output validation/phase3/topology_diagnostics.json
Only writes the explicitly requested diagnostic JSON; no production data.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import numpy as np
import scipy
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from topology_analysis.betti_compute import compute_betti_numbers, compute_filtration_curve, threshold_sensitivity_analysis
from topology_analysis.masking import create_mixing_mask
from topology_analysis.mixing_metrics import compute_mixing_metrics, compute_phase_topology


def describe(c):
    mask = create_mixing_mask(c)
    periodic = compute_betti_numbers(mask, periodic_x=True)
    rolled = compute_betti_numbers(np.roll(mask, mask.shape[1]//3, axis=1), periodic_x=True)
    if periodic != rolled:
        raise AssertionError('periodic translation changed topology')
    sensitivity = threshold_sensitivity_analysis(c, periodic_x=True)
    totals = sensitivity.betti_0 + sensitivity.betti_1
    filt = compute_filtration_curve(c, num_levels=15, periodic_x=True)
    fine_filt = compute_filtration_curve(c, num_levels=57, periodic_x=True)
    phase = compute_phase_topology(c, periodic_x=True)
    mix = compute_mixing_metrics(c, periodic_x=True)
    return dict(planar=compute_betti_numbers(mask), periodic=periodic,
                periodic_4=compute_betti_numbers(mask, 1, periodic_x=True),
                threshold_total_min=int(totals.min()), threshold_total_max=int(totals.max()),
                thresholds=sensitivity.to_dict(orient='records'),
                filtration=filt, filtration_57_integrated=[fine_filt['integrated_betti_0'],fine_filt['integrated_betti_1']],
                phase=phase, mixing=mix)


def run(source):
    checksums = {}
    for line in (source/'SHA256SUMS.txt').read_text().splitlines():
        checksum, name = line.split(maxsplit=1)
        checksums[name.strip()] = checksum
    files = sorted((source/'raw').glob('*.npz'))
    if not files or set(checksums) != {f'raw/{p.name}' for p in files}:
        raise ValueError('raw file set differs from Phase 2 checksum manifest')
    records = []
    for path in files:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != checksums[f'raw/{path.name}']:
            raise ValueError(f'checksum mismatch: {path.name}')
        meta = json.loads((source/'diagnostics'/f'{path.stem}.json').read_text())
        with np.load(path, allow_pickle=False) as raw:
            fields, times = raw['fields'], raw['times']
            n = meta['n']
            if fields.shape != (len(times), 4, n+1, n):
                raise ValueError(f'wrong field shape: {path.name}')
            rows=[]
            for i,t in enumerate(times):
                c=fields[i,0]
                if not np.isfinite(c).all() or c.min() < -1e-10 or c.max() > 1+1e-10:
                    raise ValueError(f'invalid concentration: {path.name}')
                row=describe(c); row['time']=float(t)
                # Phase 2 width uses factor 4, this API uses historical factor 6.
                old=meta['rows'][i]
                if not np.isclose(row['mixing']['mixing_width'],1.5*old['width'],atol=1e-10):
                    raise AssertionError('inconsistent width convention or field order')
                rows.append(row)
        records.append(dict(source=path.name,sha256=digest,case=meta['case'],n=n,cfl=meta['cfl'],seed=meta['seed'],rows=rows))
    # Separate sampling effect from solution effect for final fields: restrict
    # fine field to same physical nodes as coarse field; no interpolation.
    comparisons=[]
    for coarse in records:
        if coarse['cfl'] != .2: continue
        fine=next((r for r in records if r['case']==coarse['case'] and r['cfl']==.2 and r['n']==2*coarse['n']),None)
        if fine is None: continue
        with np.load(source/'raw'/fine['source'],allow_pickle=False) as raw:
            c=raw['fields'][-1,0,::2,::2]
            restricted=compute_betti_numbers(create_mixing_mask(c),periodic_x=True)
        comparisons.append(dict(case=coarse['case'],coarse_n=coarse['n'],fine_n=fine['n'],
                                coarse=coarse['rows'][-1]['periodic'],fine=fine['rows'][-1]['periodic'],
                                fine_restricted_to_coarse=restricted))
    return dict(schema='phase3-periodic-topology-v1',environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__),records=records,comparisons=comparisons)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--input',type=Path,required=True); p.add_argument('--output',type=Path,required=True)
    args=p.parse_args(); result=run(args.input)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__': main()
