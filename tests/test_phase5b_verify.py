import json
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pytest
from scripts.phase5b_verify import (case_config,TIMES,compare,run_case,load_run,digest,load_phase5,write_json)
from solver_interface.mhd_solver import MHDSolver


def records(n,case='no_field',seed=42,method='finite'):
    cfg=case_config(n,seed,case); c=MHDSolver(cfg).rho
    f=np.repeat(c[None],len(TIMES),axis=0)
    return {'case':case,'seed':seed,'method':method,'grid':n,'config':asdict(cfg)},f


def test_nested_physical_nodes_and_width_normalization():
    a,fa=records(32); b,fb=records(64)
    x=compare(a,b,fa,fb,topology=False)
    assert x['max_field_rms']<1e-15
    # Constant .5 gives max possible width (normalized 1), independent of grid.
    x=compare(a,b,np.full_like(fa,.5),np.full_like(fb,.5),topology=False)
    assert x['normalized_width_by_time_a']==[1.]*25
    assert x['normalized_width_by_time_b']==[1.]*25


def test_reject_mismatched_configuration_and_nonnested_grid():
    a,fa=records(32); b,fb=records(64,case='weak_static')
    with pytest.raises(ValueError,match='nonmatched'): compare(a,b,fa,fb,topology=False)
    b,fb=records(48)
    with pytest.raises(ValueError,match='nested'): compare(a,b,fa,fb,topology=False)


def test_reference_overshoot_not_clipped_or_topology_scored():
    a,fa=records(32); b,fb=records(32,method='spectral'); fb[1,3,3]=-0.01
    x=compare(a,b,fa,fb)
    assert x['range_b'][0]==-.01 and x['topology_status']=='not_scored_scalar_bounds_violated'
    assert 'scales' not in x


def test_write_once_and_hash_guard(tmp_path):
    out=tmp_path/'run'; run_case(out,'spectral','no_field',32,42,steps=48)
    r,f=load_run(out); assert f.shape==(25,33,32) and r['method']=='spectral'
    with pytest.raises(FileExistsError): run_case(out,'spectral','no_field',32,42,steps=48)
    with (out/'fields.npz').open('ab') as z: z.write(b'corruption')
    with pytest.raises(ValueError,match='hash'): load_run(out)


def test_phase5_import_requires_exact_hash(tmp_path):
    a,fa=records(32); raw=tmp_path/'no_field_42_32.npz'
    np.savez_compressed(raw,times=TIMES,fields=fa)
    manifest=tmp_path/'manifest.json'
    write_json(manifest,{'rows':[{**a,'name':a['case'],'raw_sha256':digest(raw.read_bytes())}]})
    b,fb=load_phase5(tmp_path,manifest,32,42,'no_field'); np.testing.assert_array_equal(fa,fb)
    raw.write_bytes(b'not the original')
    with pytest.raises(ValueError,match='hash'): load_phase5(tmp_path,manifest,32,42,'no_field')
