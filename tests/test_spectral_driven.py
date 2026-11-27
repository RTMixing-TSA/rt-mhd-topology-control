import numpy as np
from scripts.spectral_driven import DrivenSpectralReference
from scripts.spectral_reference import SpectralReference,ReferenceConfig

def test_constant_equivalence():
    n=32; cfg=ReferenceConfig(n=n,field=.2); a=SpectralReference(cfg); b=DrivenSpectralReference(cfg,[.2,.2,.2]); x,y=np.meshgrid(np.linspace(-1,1,n,endpoint=False),np.linspace(-1,1,n+1)); c=(y+1)/2+.001*np.sin(np.pi*x)*np.sin(np.pi*(y+1)/2); c[0]=0;c[-1]=1
    np.testing.assert_array_equal(a.run(c,steps=24,samples=3),b.run(c,steps=24,samples=3))

def test_variable_alfven():
    n=32; k=2*np.pi; l=np.pi/2; lam=k*k+l*l; amp=1e-7; cfg=ReferenceConfig(n=n,atwood=0.,reynolds=1e6); nodes=[.1,.3,.2]; s=DrivenSpectralReference(cfg,nodes); x,y=np.meshgrid(np.linspace(-1,1,n,endpoint=False),np.linspace(-1,1,n+1)); bc=np.cos(k*x)*np.sin(l*(y+1)); bs=np.sin(k*x)*np.sin(l*(y+1)); w=lam*amp*bc; w[[0,-1]]=0; z=np.zeros_like(w); h=s.project(np.stack([z,w,z])); steps=240
    for i in range(steps): h=s.step_at(h,i/steps,1/steps)
    angle=k*(nodes[0]+2*nodes[1]+nodes[2])/4; decay=np.exp(-lam/1e6); got=s.real(h)[:,:n+1]
    np.testing.assert_allclose(got[1],lam*amp*bc*np.cos(angle)*decay,atol=1e-10)
    np.testing.assert_allclose(got[2],-amp*bs*np.sin(angle)*decay,atol=1e-11)
