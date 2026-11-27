"""Independent, exploratory Fourier-Galerkin reference for the 2-D equations.
Not a production solver. Odd extension in y enforces homogeneous Dirichlet
conditions for q=c-(y+1)/2, omega and magnetic potential. x periodic, y doubled.
Use strict two-thirds truncation and classical fixed-step RK4. No clipping.
Only constant background B (including zero) is supported deliberately.
"""
from dataclasses import dataclass
import numpy as np
from scipy.fft import rfft2, irfft2

@dataclass(frozen=True)
class ReferenceConfig:
    n: int = 128
    atwood: float = .1
    gravity: float = 17.
    reynolds: float = 1200.
    peclet: float = 1200.
    pm: float = 1.
    field: float = 0.

class SpectralReference:
    def __init__(self, cfg):
        self.cfg=cfg; n=cfg.n
        if n<8 or n%2 or min(cfg.reynolds,cfg.peclet,cfg.pm)<=0 or not np.isfinite(list(vars(cfg).values())).all():
            raise ValueError('even n >= 8 and finite physical parameters required')
        self.n=n; self.shape=(2*n,n)
        self.profile=np.linspace(0,1,n+1)[:,None]
        self.kx=2*np.pi*np.fft.rfftfreq(n,d=2/n)[None,:]
        self.ky=2*np.pi*np.fft.fftfreq(2*n,d=2/n)[:,None]
        self.k2=self.kx**2+self.ky**2
        self.inv=np.divide(1.,self.k2,out=np.zeros_like(self.k2),where=self.k2!=0)
        self.keep=(3*np.arange(n//2+1)[None,:]<n)&(3*abs(np.fft.fftfreq(2*n)*2*n)[:,None]<2*n-1e-8)
        self.diff=np.array([1/cfg.peclet,1/cfg.reynolds,1/(cfg.reynolds*cfg.pm)])[:,None,None]
    def odd_extend(self,a):
        a=np.asarray(a,dtype=float)
        if a.shape[-2:]!=(self.n+1,self.n) or not np.isfinite(a).all() or np.max(abs(a[..., [0,-1],:]))>1e-12:
            raise ValueError('require finite nodal fields with homogeneous wall values')
        return np.concatenate((a[...,:-1,:],-a[..., -1:0:-1,:]),axis=-2)
    def project(self,nodal):
        return rfft2(self.odd_extend(nodal),axes=(-2,-1))*self.keep
    def real(self,h):
        return irfft2(h,s=self.shape,axes=(-2,-1))
    def initial(self,c):
        q=np.asarray(c)-self.profile
        return self.project(np.stack([q,np.zeros_like(q),np.zeros_like(q)]))
    def concentration(self,h):
        return self.real(h[0])[:self.n+1]+self.profile
    def rhs(self,h):
        q,w,p=h; cfg=self.cfg
        phi=w*self.inv; j=self.k2*p
        if cfg.field==0 and not np.any(p):
            # Zero field is an invariant subspace, not an approximate closure.
            u,v,qx,qy,wx,wy=self.real(np.stack([1j*self.ky*phi,-1j*self.kx*phi,1j*self.kx*q,1j*self.ky*q,1j*self.kx*w,1j*self.ky*w]))
            nonlinear=rfft2(np.stack([-u*qx-v*(qy+.5),-u*wx-v*wy-2*cfg.atwood*cfg.gravity*qx]),axes=(-2,-1))*self.keep
            out=-self.diff*self.k2*h; out[:2]+=nonlinear; return out
        u,v,qx,qy,wx,wy,px,py,jx,jy=self.real(np.stack([1j*self.ky*phi,-1j*self.kx*phi,1j*self.kx*q,1j*self.ky*q,1j*self.kx*w,1j*self.ky*w,1j*self.kx*p,1j*self.ky*p,1j*self.kx*j,1j*self.ky*j]))
        nonlinear=np.stack([-u*qx-v*(qy+.5),-u*wx-v*wy-2*cfg.atwood*cfg.gravity*qx+(cfg.field+py)*jx-px*jy,-u*px-v*py-cfg.field*v])
        return rfft2(nonlinear,axes=(-2,-1))*self.keep-self.diff*self.k2*h
    def step(self,h,dt):
        a=self.rhs(h); b=self.rhs(h+dt*a/2); c=self.rhs(h+dt*b/2); d=self.rhs(h+dt*c)
        return (h+dt*(a+2*b+2*c+d)/6)*self.keep
    def run(self,c,steps=960,samples=25):
        if steps<=0 or samples<2 or steps%(samples-1): raise ValueError('steps divisible by samples-1 required')
        h=self.initial(c); rows=[self.concentration(h)]; dt=1/steps
        for i in range(steps):
            h=self.step(h,dt)
            if (i+1)%(steps//(samples-1))==0:
                if not np.isfinite(h).all(): raise FloatingPointError('nonfinite reference solution')
                rows.append(self.concentration(h))
        return np.stack(rows)
