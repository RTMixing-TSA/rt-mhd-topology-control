import itertools
from collections import deque
import numpy as np
import pytest
from topology_analysis.scale_topology import winding_rank,winding_betti,observation_field,scale_score


def lifted_reference(mask,connectivity):
    """Independent direct cell graph, with horizontal lift coordinate."""
    ny,nx=mask.shape
    offsets=[(dy,dx) for dy,dx in itertools.product((-1,0,1),repeat=2)
             if (dy or dx) and (connectivity==2 or abs(dx)+abs(dy)==1)]
    lifted={}
    for y,x in zip(*np.where(mask)):
        root=(y,x)
        if root in lifted: continue
        lifted[root]=x; queue=deque([root])
        while queue:
            a,b=queue.popleft()
            for dy,dx in offsets:
                yy,xx=a+dy,(b+dx)%nx
                if not 0<=yy<ny or not mask[yy,xx]: continue
                k=(yy,xx); expected=lifted[a,b]+dx
                if k in lifted:
                    if lifted[k]!=expected: return 1
                else: lifted[k]=expected; queue.append(k)
    return 0

@pytest.mark.parametrize('connectivity',[1,2])
def test_exhaustive_winding(connectivity):
    for bits in range(512):
        fg=np.array([(bits>>i)&1 for i in range(9)],bool).reshape(3,3)
        assert winding_rank(fg,connectivity)==lifted_reference(fg,connectivity)
        b0,b1,r,score=winding_betti(fg,connectivity)
        assert 0<=r<=b1 and score>=0


def test_annulus_and_wrap():
    band=np.zeros((15,16),bool); band[5:10]=1
    ring=np.zeros_like(band); ring[3:12,3:12]=1; ring[5:10,5:10]=0
    assert winding_betti(band)==(1,1,1,0)
    assert winding_betti(ring)==(1,1,0,2)
    assert winding_betti(np.roll(ring,8,axis=1))==(1,1,0,2)
    disk=np.zeros_like(band); disk[3:7,2:6]=1
    assert winding_betti(np.roll(disk,-4,axis=1))==(1,0,0,1)
    band[7,5]=0
    assert winding_betti(band)==(1,2,1,1)


def test_translation_random():
    rng=np.random.default_rng(5)
    for _ in range(40):
        mask=rng.random((12,17))<rng.uniform(.1,.9)
        for conn in (1,2):
            expected=lifted_reference(mask,conn)
            assert winding_rank(mask,conn)==expected
            assert winding_betti(mask,conn)==winding_betti(np.roll(mask,7,axis=1),conn)


def test_observation_identity_and_bounds():
    rng=np.random.default_rng(1); c=rng.random((17,16)); before=c.copy()
    assert np.array_equal(observation_field(c,grid=16,sigma=0),c)
    o=observation_field(c,grid=32,sigma=1/28)
    assert o.min()>=0 and o.max()<=1 and np.array_equal(c,before)
    assert np.allclose(observation_field(np.roll(c,3,axis=1),grid=32),np.roll(o,6,axis=1))
    assert np.allclose(observation_field(np.ones_like(c)*.3,grid=31),.3)


def test_flat_band_and_homogenization():
    y=np.linspace(-1,1,65)[:,None]; c=np.broadcast_to(.5*(1+np.tanh(28*y)),(65,64))
    thresholds=np.linspace(.1,.9,17)
    for grid in (128,256):
        assert scale_score(c,thresholds,grid=grid)[0]==0
    # Homogenization remains indistinguishable topologically; mixing constraints necessary.
    assert scale_score(np.full((65,64),.5),thresholds)[0]==0
    assert scale_score(np.zeros((65,64)),thresholds)[0]==2


def test_invalid():
    with pytest.raises(ValueError): scale_score(np.ones((4,4)),[.5,.4])
    with pytest.raises(ValueError): observation_field(np.ones((4,4))*2)
    with pytest.raises(ValueError): observation_field(np.ones((4,4)),sigma=-1)


def test_interpolation_against_independent_regular_grid():
    from scipy.interpolate import RegularGridInterpolator
    rng=np.random.default_rng(917); c=rng.random((11,13))
    source_y=np.linspace(-1,1,11); source_x=np.linspace(-1,1,14)
    values=np.concatenate([c,c[:,:1]],axis=1)
    f=RegularGridInterpolator((source_y,source_x),values)
    x=np.linspace(-1,1,47,endpoint=False); y=np.linspace(-1,1,48)
    Y,X=np.meshgrid(y,x,indexing='ij')
    expected=f(np.stack([Y,X],axis=-1))
    assert np.allclose(observation_field(c,grid=47,sigma=0),expected,rtol=0,atol=2e-15)


def test_gaussian_physical_length_against_fourier_response():
    sigma=1/28; k=7; n=256
    x=np.linspace(-1,1,n,endpoint=False); wave=np.cos(k*np.pi*x)
    c=np.broadcast_to(.5+.2*wave,(n+1,n)).copy()
    expected=.2*np.exp(-.5*(k*np.pi*sigma)**2)
    observed=observation_field(c,grid=n,sigma=sigma)
    # Four-sigma truncation causes a small error in the ideal Gaussian response.
    measured=2*np.mean((observed[n//2]-.5)*wave)
    assert abs(measured-expected)<3e-5


def test_raw_change_detection(tmp_path):
    from hashlib import sha256
    from scripts.validate_scale_topology import compare
    path=tmp_path/'no_field_42_64.npz'
    path.write_bytes(b'changed bytes')
    row={'name':'no_field','seed':42,'grid':64,'raw_sha256':sha256(b'original bytes').hexdigest()}
    with pytest.raises(ValueError,match='raw trajectory changed'):
        compare([row],tmp_path)
