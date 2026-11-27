import numpy as np
import pytest
from scripts.spectral_reference import SpectralReference,ReferenceConfig

def grid(n):
    return np.meshgrid(np.linspace(-1,1,n,endpoint=False),np.linspace(-1,1,n+1))

def test_odd_extension_and_heat_mode():
    n=32; s=SpectralReference(ReferenceConfig(n=n,atwood=0.))
    x,y=grid(n); q=.1*np.sin(np.pi*(y+1)/2)*np.ones_like(x)
    q[[0,-1]]=0; c=(y+1)/2+q; h=s.initial(c)
    np.testing.assert_allclose(s.concentration(h),c,atol=1e-14)
    f=s.run(c,steps=24,samples=3)
    np.testing.assert_allclose(f[-1],(y+1)/2+q*np.exp(-np.pi**2/4/1200),atol=2e-14)

def test_manufactured_nonlinear_lorentz_and_induction():
    n=48; s=SpectralReference(ReferenceConfig(n=n,atwood=0.,field=.4))
    x,y=grid(n); k=np.pi; l=np.pi/2
    p=np.sin(k*x)*np.sin(l*(y+1)); q=.2*np.cos(2*k*x)*np.sin(2*l*(y+1))
    px=k*np.cos(k*x)*np.sin(l*(y+1)); py=l*np.sin(k*x)*np.cos(l*(y+1))
    qx=-.4*k*np.sin(2*k*x)*np.sin(2*l*(y+1)); qy=.4*l*np.cos(2*k*x)*np.cos(2*l*(y+1))
    lam=k*k+l*l; lam2=4*lam; b=.4
    p+=q; p[[0,-1]]=0; zero=np.zeros_like(p)
    h=s.project(np.stack([zero,zero,p])); got=s.real(s.rhs(h))[:,:n+1]
    expect=(b+py+qy)*(lam*px+lam2*qx)-(px+qx)*(lam*py+lam2*qy)
    np.testing.assert_allclose(got[1],expect,atol=2e-10)
    np.testing.assert_allclose(got[2],-(lam*(p-q)+lam2*q)/1200,atol=1e-13)

def test_alfven_linear_standing_mode():
    n=32; b=.4; s=SpectralReference(ReferenceConfig(n=n,atwood=0.,field=b,reynolds=1e6))
    x,y=grid(n); k=2*np.pi; l=np.pi/2; amp=1e-6
    basis=np.cos(k*x)*np.sin(l*(y+1)); sinbasis=np.sin(k*x)*np.sin(l*(y+1)); lam=k*k+l*l
    w=lam*amp*basis; w[[0,-1]]=0; zero=np.zeros_like(w)
    h=s.project(np.stack([zero,w,zero])); t=np.pi/(2*b*k)
    for i in range(150): h=s.step(h,t/150)
    got=s.real(h)[:,:n+1];
    # phi tends to zero at quarter period; psi = -amp*sin(kx)*sin(ly)*exp(-nu*k2*t).
    np.testing.assert_allclose(got[1],0,atol=5e-10)
    np.testing.assert_allclose(got[2],-amp*sinbasis*np.exp(-lam*t/1e6),atol=3e-11)

def test_nonlinear_advection_manufactured():
    n=48; s=SpectralReference(ReferenceConfig(n=n,atwood=0.,field=0.))
    x,y=grid(n); k=np.pi; l=np.pi/2
    phi=.03*np.sin(k*x)*np.sin(l*(y+1)); w=(k*k+l*l)*phi
    q=.12*np.cos(2*k*x)*np.sin(2*l*(y+1)); q[[0,-1]]=0; w[[0,-1]]=0
    u=.03*l*np.sin(k*x)*np.cos(l*(y+1)); v=-.03*k*np.cos(k*x)*np.sin(l*(y+1))
    qx=-.24*k*np.sin(2*k*x)*np.sin(2*l*(y+1)); qy=.24*l*np.cos(2*k*x)*np.cos(2*l*(y+1))
    h=s.project(np.stack([q,w,np.zeros_like(q)])); got=s.real(s.rhs(h))[:,:n+1]
    np.testing.assert_allclose(got[0],-u*qx-v*(qy+.5)-4*(k*k+l*l)*q/1200,atol=1e-13)
    np.testing.assert_allclose(got[1],-(k*k+l*l)*w/1200,atol=1e-12)
    np.testing.assert_array_equal(got[2],0)


def test_manufactured_buoyancy_sign_and_wall_symmetry():
    n=48; cfg=ReferenceConfig(n=n,atwood=.1,field=.2); s=SpectralReference(cfg)
    x,y=grid(n); k=2*np.pi; l=np.pi/2
    q=.1*np.sin(k*x)*np.sin(l*(y+1)); q[[0,-1]]=0
    h=s.project(np.stack([q,np.zeros_like(q),np.zeros_like(q)])); d=s.real(s.rhs(h))
    want=-2*cfg.atwood*cfg.gravity*.1*k*np.cos(k*x)*np.sin(l*(y+1))
    np.testing.assert_allclose(d[1,:n+1],want,atol=2e-13)
    np.testing.assert_allclose(d[:,[0,n]],0,atol=2e-13)
    np.testing.assert_allclose(d[:,n+1:],-d[:,n-1:0:-1],atol=2e-13)
