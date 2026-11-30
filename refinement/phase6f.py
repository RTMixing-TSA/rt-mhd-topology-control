"""Read-only morphology and spectral clipping audit; development seeds only."""
from __future__ import annotations
import argparse, io, os, sys, time
from pathlib import Path
if __name__=='__main__':
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        os.environ[k]='1'
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.ndimage import gaussian_filter
from refinement import phase6a as a, phase6c as c, phase6d as da, phase6eb as eb, phase6ec as ec
from scripts import phase5d_production as prod
from topology_analysis.scale_topology import observation_field, winding_betti

PAIR=('classical_2028_7','topology_aware_2028_5')
LABELS=('no_field','static','delayed','pulse','ramp_hold_decay',*PAIR)
SCALES=('sigma_zero','sigma_half','primary','sigma_double')
DA_SHA='c013ac48cab3f57326a7dcbda8d25fa962a1c9291d23f77ce9d61ff4054b8aa4'
EC_SHA='0051269af73c40aeeb3d9983415b0d7c1ead8b8f3e957ff46c09c06b7b1279df'
THRESH=np.linspace(.1,.9,33)

def source(): return prod.digest(Path(__file__).read_bytes().replace(b'\r\n',b'\n'))

def load_production(base):
    p,q,z,d,ss=da.load_inputs(base)
    diag=prod.read_checked(base/'diagnostic-512-v1'/'result.json')
    c.req(c.sha(z)==eb.db.PARENT512 and c.sha(diag)==DA_SHA and diag['identity']['parent512']==c.sha(z) and diag['identity']['runner']==prod.digest(Path(da.__file__).read_bytes().replace(b'\r\n',b'\n')) and diag['identity']['confirmation_gate']=='closed','wrong diagnostic parent')
    lookup={(r['label'],r['seed']):r for r in diag['cases']}
    c.req(len(lookup)==144 and set(lookup)=={(l,s) for l in q['labels'] for s in a.TRAIN_SEEDS},'diagnostic coverage')
    c.req(a.same(diag['identity']['variants'],da.variants(d)),'diagnostic variants changed')
    return p,q,z,d,lookup

def decompose(curves,times):
    x=np.asarray(curves,dtype=int)
    c.req(x.shape==(len(times),33,4) and np.all(x[...,1]>=x[...,2]),'invalid winding curves')
    terms=np.stack((abs(x[...,0]-1),x[...,1]-x[...,2],1-x[...,2]),axis=-1)
    c.req(np.array_equal(terms.sum(axis=-1),x[...,3]),'decomposition differs')
    avg=np.trapezoid(terms,THRESH,axis=1)/.8
    names=('components','contractible_holes','missing_winding')
    return {'time_terms':{k:avg[:,i].tolist() for i,k in enumerate(names)},
            'integrated_terms':{k:float(np.trapezoid(avg[:,i],times)) for i,k in enumerate(names)},
            'score':float(np.trapezoid(avg.sum(axis=1),times))}

def morphology(f,d,expected):
    times=np.linspace(0,1,d.samples); result={}
    for name in SCALES:
        grid,sigma,conn,count=da.variants(d)[name]; c.req(count==33,'unexpected threshold count')
        curves=[]
        for frame in f:
            cc=observation_field(frame,grid=grid,sigma=sigma); m=4*cc*(1-cc)
            curves.append([winding_betti(m>=t,conn) for t in THRESH])
        r=decompose(curves,times)
        da.close(np.sum(list(r['time_terms'].values()),axis=0).tolist(),expected['time_curves'][name])
        da.close(r['score'],expected['scores'][name]); result[name]={**r,'curves':curves}
    return result

def choose_event(x,y):
    # Deterministic largest absolute per-time/per-threshold difference, ties earliest then lowest threshold.
    delta=np.asarray(x)[...,3]-np.asarray(y)[...,3]
    if not np.any(delta): return delta.shape[0]-1,16,0
    i,j=np.unravel_index(np.argmax(abs(delta)),delta.shape)
    return int(i),int(j),int(delta[i,j])

def render_pair(out,seed,fields,rows,d):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(len(SCALES),4,figsize=(12,10),layout='constrained')
    events={}
    for i,name in enumerate(SCALES):
        x,y=(rows[l]['scales'][name]['curves'] for l in PAIR)
        ti,ji,delta=choose_event(x,y); grid,sigma,_,_=da.variants(d)[name]; threshold=THRESH[ji]
        events[name]={'time_index':ti,'threshold_index':ji,'difference':delta}
        for j,l in enumerate(PAIR):
            f=fields[l][ti]; cc=observation_field(f,grid=grid,sigma=sigma); mask=4*cc*(1-cc)>=threshold
            ax=axes[i,j*2]; ax.imshow(f,origin='lower',extent=(-1,1,-1,1),vmin=0,vmax=1,cmap='viridis',interpolation='nearest'); ax.set_title(('Classical' if j==0 else 'Topology-aware')+' concentration')
            ax=axes[i,j*2+1]; ax.imshow(mask,origin='lower',extent=(-1,1,-1,1),vmin=0,vmax=1,cmap='gray',interpolation='nearest'); ax.set_title(f'Mask: D={rows[l]["scales"][name]["curves"][ti][ji][3]}')
        for ax in axes[i]: ax.set_xlim(-1,1); ax.set_ylim(-1,1); ax.set_xlabel('x'); ax.set_ylabel('y')
        axes[i,0].set_ylabel(f'{name}\nt={ti/(d.samples-1):.3f}, tau={threshold:.3f}\ny')
    fig.suptitle(f'Development seed {seed}: largest local contrast; all-local ties use final time, tau=0.5')
    buf=io.BytesIO(); fig.savefig(buf,format='png',dpi=180); plt.close(fig)
    path=out/f'seed-{seed}.png'; data=buf.getvalue()
    if path.exists(): c.req(path.read_bytes()==data,'existing figure differs')
    else: prod.atomic_bytes(path,data)
    return events

def production(base,out,ident,z,d,lookup):
    with prod.run_lock(out):
        manifest(out,ident); rows=[]; events={}
        for seed in a.TRAIN_SEEDS:
            pair_fields={}; pair_rows={}
            for label in LABELS:
                original=z['results'][label]['cases'][seed-42]; expected=lookup[label,seed]
                c.req(original['seed']==seed and expected['raw_sha256']==original['raw_sha256'],'raw identity differs')
                f=a.verified_fields(base/f'seed-{seed}',original,512,d.samples)
                path=out/'cases'/f'{label}--{seed}.json'
                if path.exists():
                    r=prod.read_checked(path); c.req((r['label'],r['seed'],r['raw_sha256'])==(label,seed,original['raw_sha256']),'checkpoint mismatch')
                    for name in SCALES:
                        sc=r['scales'][name]; da.close(decompose(sc['curves'],np.linspace(0,1,d.samples)),{k:v for k,v in sc.items() if k!='curves'}); da.close(sc['score'],expected['scores'][name]); da.close(np.sum(list(sc['time_terms'].values()),axis=0).tolist(),expected['time_curves'][name])
                else:
                    r={'label':label,'seed':seed,'raw_sha256':original['raw_sha256'],'scales':morphology(f,d,expected)}; prod.write_checked(path,r)
                rows.append(r)
                if label in PAIR: pair_fields[label]=f; pair_rows[label]=r
                print(f'{len(rows)}/56 {label} seed {seed}',flush=True)
            events[str(seed)]=render_pair(out,seed,pair_fields,pair_rows,d)
        return {'identity':ident,'cases':rows,'events':events,'figure_hashes':{str(s):prod.digest((out/f'seed-{s}.png').read_bytes()) for s in a.TRAIN_SEEDS}}

def raw_observation(f,grid,sigma):
    # Exact same interpolation/filter as observation_field, deliberately no input bounds gate.
    # Used solely for mask sensitivity on unbounded spectral data, never for production scores.
    ny,nx=f.shape; x=np.arange(grid)*nx/grid; i=np.floor(x).astype(int); wx=x-i
    cx=f[:,i]*(1-wx)+f[:,(i+1)%nx]*wx
    y=np.arange(grid+1)*(ny-1)/grid; j=np.floor(y).astype(int); wy=(y-j)[:,None]
    cc=cx[j]*(1-wy)+cx[np.minimum(j+1,ny-1)]*wy
    return gaussian_filter(cc,sigma=sigma*grid/2,mode=('nearest','wrap'),truncate=4.) if sigma>0 else cc

def clipping(f,d,expected):
    results={}; grid,sigma,conn,count=da.variants(d)['primary']; c.req(count==33,'threshold count')
    for name in SCALES:
        grid,sigma,conn,_=da.variants(d)[name]; rows=[]
        for i,frame in enumerate(f):
            x=raw_observation(frame,grid,sigma); y=observation_field(np.clip(frame,0,1),grid=grid,sigma=sigma)
            mx=4*x*(1-x); my=4*y*(1-y); changed=[]; curves=[]; raw_curves=[]
            for t in THRESH:
                mask=mx>=t; clip=my>=t; n=int(np.count_nonzero(mask!=clip)); changed.append(n)
                b=winding_betti(clip,conn); curves.append(b); raw_curves.append(winding_betti(mask,conn) if n else b)
            if name=='primary': da.close(curves,expected['samples'][i]['winding_curve'])
            rows.append({'changed_pixels':changed,'raw_curves':raw_curves,'clipped_curves':curves,'max_observation_change':float(np.max(abs(mx-my)))})
        results[name]=rows
    return results

def load_spectral(base):
    p,q,z,d,ss,parent=ec.load_inputs(base); refined=prod.read_checked(base/'spectral-refinement-v1'/'seed-45'/'result.json')
    c.req(c.sha(refined)==EC_SHA and refined['identity']['parent6eb']==c.sha(parent) and refined['identity']['runner']==ec.source(),'wrong refined parent')
    return p,q,z,d,refined

def spectral(base,out,ident,z,d,refined):
    with prod.run_lock(out):
        manifest(out,ident); rows={}
        for l in eb.LABELS:
            k=eb.key(512,3840,l); r=refined['cases'][k]; path=base/'spectral-refinement-v1'/'seed-45'/k
            raw=(path/'fields.npz').read_bytes(); c.req(prod.digest(raw)==r['raw_sha256'],'spectral raw hash mismatch')
            with np.load(io.BytesIO(raw),allow_pickle=False) as data:
                f=data['fields']; c.req(f.shape==(d.samples,513,512) and np.array_equal(data['times'],np.linspace(0,1,d.samples)) and np.isfinite(f).all(),'spectral fields invalid')
            old=a.verified_fields(base/'seed-45',z['results'][l]['cases'][3],512,d.samples)
            da.close(eb.raw_error(f,old),r['production_fields']); da.close(eb.diagnose(f,d),r['diagnostics'])
            rows[l]={'raw_sha256':r['raw_sha256'],'scales':clipping(f,d,r['diagnostics'])}; print('Verified',l,flush=True)
        return {'identity':ident,'cases':rows}

def manifest(out,ident):
    path=out/'manifest.json'
    if path.exists(): c.req(a.same(prod.read_checked(path),ident),'resume identity mismatch')
    else:
        c.req(all(x.name=='.run.lock' for x in out.iterdir()),'unexpected output'); prod.write_checked(path,ident)

def run(base,mode):
    p,q,z,d,parent=(load_production(base) if mode=='production' else load_spectral(base)); env,head=c.host(p)
    ident={'status':'development_only','confirmation_gate':'closed','parent512':c.sha(z),'parent':DA_SHA if mode=='production' else EC_SHA,'mode':mode,'runner':source(),'git_head':head,'environment':a.numerical_env(env),'scales':SCALES}
    out=base/'morphology-v1'/mode
    with prod.run_lock(out.parent):
        result=(production if mode=='production' else spectral)(base,out,ident,z,d,parent)
        c.req(source()==ident['runner'] and p['source']==a.normalized_source() and q['runner']==c.source() and prod.git('rev-parse','HEAD')==head and not prod.git('status','--porcelain'),'source changed during run')
        target=out/'result.json'
        if target.exists(): c.req(a.same(prod.read_checked(target),result),'existing result differs')
        else: prod.write_checked(target,result)
        print('COMPLETE:',out/'result.json',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('mode',choices=('production','spectral')); ap.add_argument('--base',type=Path,default=ROOT/'runs/phase6'); args=ap.parse_args(); run(args.base.resolve(),args.mode)
if __name__=='__main__': main()
