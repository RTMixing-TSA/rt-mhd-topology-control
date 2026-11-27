"""Candidate scale-aware topology diagnostic on the x-periodic cylinder.

This is an observation operator, not a modification of the PDE state.  It is
not persistent homology and is not yet a production optimization objective.
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from topology_analysis.digital import component_labels, digital_euler


def winding_rank(mask, connectivity=2):
    """Rank of image H1(mask) -> H1(cylinder), either 0 or 1.

    Label planar components; each seam edge shifts the sheet index by one.
    Inconsistent integer sheet potentials detect a closed walk with nonzero
    winding. A seam-crossing disk by itself has no such closed walk.
    """
    fg = np.asarray(mask, dtype=bool)
    if fg.ndim != 2 or min(fg.shape) < 3:
        raise ValueError('require a mask at least 3 by 3')
    labels, n = component_labels(fg, connectivity, periodic_x=False)
    edges = [[] for _ in range(n+1)]
    left, right = labels[:, 0], labels[:, -1]
    pairs = [(right, left)]
    if connectivity == 2:
        pairs += [(right[1:], left[:-1]), (right[:-1], left[1:])]
    for a,b in pairs:
        valid = (a>0)&(b>0)
        for i,j in set(zip(a[valid],b[valid])):
            edges[i].append((j,1)); edges[j].append((i,-1))
    offsets = {}
    for root in range(1,n+1):
        if root in offsets: continue
        offsets[root]=0; stack=[root]
        while stack:
            i=stack.pop()
            for j,shift in edges[i]:
                expected=offsets[i]+shift
                if j in offsets:
                    if offsets[j]!=expected: return 1
                else:
                    offsets[j]=expected; stack.append(j)
    return 0


def winding_betti(mask, connectivity=2):
    """Return beta0, beta1, winding rank, and deviation from one wrapping band."""
    fg=np.asarray(mask,dtype=bool)
    _,b0=component_labels(fg,connectivity,periodic_x=True)
    b1=b0-digital_euler(fg,connectivity,periodic_x=True)
    rank=winding_rank(fg,connectivity)
    if b1<rank: raise ArithmeticError('winding rank exceeds beta1')
    return b0,b1,rank,abs(b0-1)+(b1-rank)+(1-rank)


def observation_field(concentration, *, grid=256, sigma=1/28):
    """Bilinearly interpolate to a fixed diagnostic lattice, then coarse-grain.

    The source/target grids have x periodic without duplicate endpoint and y
    bounded including endpoints, both on [-1,1]. Sigma is a physical length
    in dimensionless domain coordinates, not pixels. Constant extension at
    bounded y walls; periodic x. The input is never modified. Interpolation
    cannot recover scales absent from the source simulation.
    """
    c=np.asarray(concentration,dtype=float)
    if c.ndim!=2 or min(c.shape)<3 or not np.isfinite(c).all() or c.min()<-1e-12 or c.max()>1+1e-12:
        raise ValueError('invalid concentration')
    if not isinstance(grid,int) or grid<3 or not np.isfinite(sigma) or sigma<0:
        raise ValueError('invalid observation grid or scale')
    ny,nx=c.shape
    x=np.arange(grid)*nx/grid
    i=np.floor(x).astype(int); wx=x-i
    cx=c[:,i]*(1-wx)+c[:,(i+1)%nx]*wx
    y=np.arange(grid+1)*(ny-1)/grid
    j=np.floor(y).astype(int); wy=(y-j)[:,None]
    out=cx[j]*(1-wy)+cx[np.minimum(j+1,ny-1)]*wy
    if sigma>0:
        out=gaussian_filter(out,sigma=sigma*grid/2,mode=('nearest','wrap'),truncate=4.)
    return out


def scale_score(concentration, thresholds, *, grid=256, sigma=1/28, connectivity=2):
    """Threshold-averaged winding-aware score; retain every discrete count."""
    t=np.asarray(thresholds,dtype=float)
    if t.ndim!=1 or len(t)<2 or not np.isfinite(t).all() or not 0<t[0]<t[-1]<1 or np.any(np.diff(t)<=0):
        raise ValueError('invalid thresholds')
    c=observation_field(concentration,grid=grid,sigma=sigma)
    m=4*c*(1-c)
    curve=[winding_betti(m>=v,connectivity) for v in t]
    score=float(np.trapezoid([r[3] for r in curve],t)/(t[-1]-t[0]))
    return score,curve
