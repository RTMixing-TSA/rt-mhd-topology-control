"""Exploratory independent spectral reference with continuous piecewise-linear B(t).
No discontinuous pulse/delay support; no clipping. Not an external validation.
"""
from dataclasses import replace
import numpy as np
from scripts.spectral_reference import SpectralReference

class DrivenSpectralReference(SpectralReference):
    def __init__(self,cfg,nodes):
        super().__init__(cfg)
        self.nodes=np.asarray(nodes,dtype=float)
        if self.nodes.ndim!=1 or len(self.nodes)<2 or not np.isfinite(self.nodes).all() or self.nodes.min()<0:
            raise ValueError('require finite nonnegative piecewise-linear nodes')
        self.node_times=np.linspace(0,1,len(self.nodes))
    def rhs_at(self,h,t):
        # Keep the independent spatial operator, insert the imposed field at the RK stage time.
        cfg=self.cfg
        try:
            self.cfg=replace(cfg,field=float(np.interp(t,self.node_times,self.nodes)))
            return super().rhs(h)
        finally:
            self.cfg=cfg
    def step_at(self,h,t,dt):
        a=self.rhs_at(h,t); b=self.rhs_at(h+dt*a/2,t+dt/2); c=self.rhs_at(h+dt*b/2,t+dt/2); d=self.rhs_at(h+dt*c,t+dt)
        return (h+dt*(a+2*b+2*c+d)/6)*self.keep
    def run(self,c,steps=960,samples=25):
        if steps<=0 or samples<2 or steps%(samples-1) or steps%(len(self.nodes)-1): raise ValueError('steps must align samples and schedule knots')
        h=self.initial(c); rows=[self.concentration(h)]; dt=1/steps
        for i in range(steps):
            h=self.step_at(h,i*dt,dt)
            if (i+1)%(steps//(samples-1))==0:
                if not np.isfinite(h).all(): raise FloatingPointError('nonfinite reference solution')
                rows.append(self.concentration(h))
        return np.stack(rows)
