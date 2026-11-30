import json
from dataclasses import asdict
from pathlib import Path
import pytest
from refinement import phase6g_preflight as g
from optimization.scale_study import SearchDesign
from scripts import phase5d_production as prod


def test_actual_frozen_draft_and_allocations():
    p=g.validate_draft()
    assert set(g.ALLOCATION['ryzen2']).isdisjoint(g.ALLOCATION['intel'])
    assert set(g.ALLOCATION['ryzen2'])|set(g.ALLOCATION['intel'])==set(g.SEEDS)
    reports=[g.storage(p,k) for k in ('ryzen2','intel')]
    assert sum(r['nominal_256_jobs']+r['nominal_512_jobs']+r['half_jobs'] for r in reports)==1052
    assert g.storage(p,'ryzen1')['nominal_512_jobs']==0
    with pytest.raises(ValueError): SearchDesign(seeds=(100,))


def test_tamper(tmp_path):
    p=g.validate_draft(); p['schedules']['static']['amplitude']=.21
    dest=tmp_path/'changed.json'; prod.write_checked(dest,p)
    with pytest.raises(ValueError,match='draft differs'):g.validate_draft(dest)


def test_scan(tmp_path):
    p=tmp_path/'seed-120';p.mkdir();(p/'record.json').write_text(json.dumps({'seed':120,'config':{'seed':120},'reserved_seeds':[100,101]}))
    p=tmp_path/'trajectories'/'schedule'/'139';p.mkdir(parents=True);(p/'fields.npz').touch()
    (tmp_path/'reserved.json').write_text('{"holdout_seeds":[100,101],"seed":42}')
    (tmp_path/'log.jsonl').write_text('{"seed":121}\n{"seed":43}\n')
    (tmp_path/'bad.json').write_text('{')
    (tmp_path/'archive.zip').touch()
    r=g.scan([tmp_path]); assert r['explicit_seeds_seen']==[42,43,120,121,139]
    assert len(r['candidate_seed_hits'])==3 and len(r['read_errors'])==1 and r['counts']['archives_not_inspected']==1


def test_preflight_no_execution(tmp_path,monkeypatch):
    p=g.validate_draft(); monkeypatch.setattr(prod,'environment',lambda:p['environment']);monkeypatch.setattr(prod,'git',lambda *args: 'fakehead' if args[0]=='rev-parse' else '')
    out=tmp_path/'report.json'; r=g.preflight('ryzen2',[tmp_path],out)
    assert prod.read_checked(out)==r and not r['execution_authorized'] and r['environment_match']
    with pytest.raises(FileExistsError):g.preflight('ryzen2',[tmp_path],out)
