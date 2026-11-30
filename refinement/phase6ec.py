"""One additional spectral spatial refinement, development only; no holdout access."""
from __future__ import annotations
import argparse, io, os, sys
from pathlib import Path
if __name__ == '__main__':
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        os.environ[key]='1'
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
import numpy as np
from refinement import phase6eb as e
from refinement import phase6a as a, phase6c as c, phase6d as da
from scripts import phase5d_production as prod

PARENT_EB='7a318558189c70fd40e37418e31f574aeb44f190269d53bad7cd861eedab85b9'
EB_SOURCE='35864fe70cad5eba01f5a37eacf1d0117dcfb0eae0bf32f6787537ed261b8ecc'
MODES=((512,3840),)
PREVIOUS=(256,1920)
SEED=e.SEED
LABELS=e.LABELS

def source():
    return prod.digest(Path(__file__).read_bytes().replace(b'\r\n',b'\n'))

def load_inputs(base):
    p,q,z,d,ss=e.load_inputs(base)
    parent=prod.read_checked(base/'spectral-v1'/'seed-45'/'result.json')
    c.req(c.sha(parent)==PARENT_EB and e.source()==EB_SOURCE,'spectral parent or runner differs')
    ident=parent['identity']
    c.req(ident['runner']==EB_SOURCE and ident['parent512']==c.sha(z) and ident['parent6ea']==e.PARENT_EA and ident['seed']==SEED and ident['confirmation_gate']=='closed' and ident['status']=='development_only','spectral parent identity mismatch')
    c.req(a.same(ident['modes'],e.MODES) and a.same(ident['labels'],LABELS),'spectral parent design mismatch')
    c.req(set(parent['cases'])=={e.key(n,s,l) for n,s in e.MODES for l in LABELS},'spectral parent coverage mismatch')
    for n,s in e.MODES:
        for l in LABELS:
            r=parent['cases'][e.key(n,s,l)]
            c.req(r['label']==l and r['seed']==SEED and r['grid']==n and r['steps']==s and r['nodes']==e.settings(d,ss[l],n)[1],'spectral schedule mismatch')
            da.close(r['production_summary'],z['results'][l]['cases'][SEED-42])
    return p,q,z,d,ss,parent

def previous_fields(base,parent,d):
    n,s=PREVIOUS; out=base/'spectral-v1'/'seed-45'; fields={}
    for l in LABELS:
        k=e.key(n,s,l); r=parent['cases'][k]; path=out/k
        checkpoint=prod.read_checked(path/'record.json')
        da.close(checkpoint,{k:r[k] for k in checkpoint})
        c.req(set(r)-set(checkpoint)=={'summary','production_summary','production_fields'},'parent checkpoint keys differ')
        raw=(path/'fields.npz').read_bytes(); c.req(prod.digest(raw)==r['raw_sha256'],'parent raw hash mismatch')
        with np.load(io.BytesIO(raw),allow_pickle=False) as data:
            f=data['fields']; c.req(f.shape==(d.samples,n+1,n) and np.array_equal(data['times'],np.linspace(0,1,d.samples)),'invalid parent fields')
        da.close(e.diagnose(f,d),r['diagnostics']); fields[l]=f
    return fields

def compare(out,result,parent,previous,d):
    n,s=PREVIOUS; m,t=MODES[0]; rows={}
    for l in LABELS:
        r=parent['cases'][e.key(n,s,l)]; k=e.key(m,t,l); f=result['cases'][k]
        raw=(out/k/'fields.npz').read_bytes(); c.req(prod.digest(raw)==f['raw_sha256'],'new raw hash mismatch')
        with np.load(io.BytesIO(raw),allow_pickle=False) as data:
            field=data['fields']; c.req(field.shape==(d.samples,m+1,m) and np.array_equal(data['times'],np.linspace(0,1,d.samples)),'invalid new fields')
        rows[l]={'fields':e.raw_error(previous[l],e.restrict(field,n)),
                 'topology_score':{'previous':r['summary']['topology_score'],'refined':f['summary']['topology_score']},
                 'max_clip_abs':{'previous':r['diagnostics']['max_clip_abs'],'refined':f['diagnostics']['max_clip_abs']},
                 'bounds_pass':{'previous':r['diagnostics']['bounds_pass'],'refined':f['diagnostics']['bounds_pass']},
                 'production_final_rms':{'previous':r['production_fields']['final_rms'],'refined':f['production_fields']['final_rms']}}
    x,y=(rows[l]['topology_score'] for l in LABELS[1:]); delta=x['refined']-y['refined']; sensitivity=abs(x['refined']-x['previous'])+abs(y['refined']-y['previous'])
    return {'kind':'spatial_and_timestep','previous_mode':PREVIOUS,'refined_mode':MODES[0],'cases':rows,
            'contrast':{'previous':x['previous']-y['previous'],'refined':delta,'observed_sensitivity_sum':sensitivity,'positive_exceeds_observed_sensitivity':delta-sensitivity>c.TIE,
                        'exploratory_only':not all(r['bounds_pass'][v] for r in rows.values() for v in ('previous','refined'))}}

def run(base):
    p,q,z,d,ss,parent=load_inputs(base); env,head=c.host(p)
    previous=previous_fields(base,parent,d)
    original={l:z['results'][l]['cases'][SEED-42] for l in LABELS}
    old={l:a.verified_fields(base/'seed-45',original[l],512,d.samples) for l in LABELS}
    ident={'status':'development_only','confirmation_gate':'closed','seed':SEED,'labels':LABELS,'modes':MODES,'parent512':c.sha(z),'parent6ea':e.PARENT_EA,'parent6eb':c.sha(parent),'parent_runner':e.source(),'runner':source(),'git_head':head,'environment':a.numerical_env(env)}
    out=base/'spectral-refinement-v1'/'seed-45'
    with prod.run_lock(out.parent):
        result=e.campaign(out,ident,d,ss,old,original,MODES)
        result['refinement']=compare(out,result,parent,previous,d)
        c.req(source()==ident['runner'] and e.source()==ident['parent_runner'] and p['source']==a.normalized_source() and q['runner']==c.source() and prod.git('rev-parse','HEAD')==head and not prod.git('status','--porcelain'),'source changed during run')
        target=out/'result.json'
        if target.exists(): c.req(a.same(prod.read_checked(target),result),'existing result differs')
        else: prod.write_checked(target,result)
        print(f'COMPLETE: {target}; three spectral refinement records; confirmation closed',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--base',type=Path,default=ROOT/'runs/phase6'); run(ap.parse_args().base.resolve())
if __name__=='__main__': main()
