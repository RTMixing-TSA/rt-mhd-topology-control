"""Optional accelerated zero-field verification path; not production solver.
Uses the same MC flux and finite differences as Phase 1, without magnetic
terms (which are identically zero in this invariant subspace). No fastmath.
Numba is optional; the regular solver remains the reference implementation.
"""
import numpy as np
from numba import njit
from scripts.validate_nonlinear import AuditedSolver,boundary_flux,rates

@njit(cache=True)
def mc(a,b,c):
    if a*b>0 and a*c>0:
        return np.sign(a)*min(abs(a),abs(b),abs(c))
    return 0.

@njit(cache=True)
def transport_diffusion(q,u,v,dx,dy,diff):
    ny,nx=q.shape
    sx=np.zeros_like(q); sy=np.zeros_like(q)
    for j in range(ny):
        for i in range(nx):
            l=(i-1)%nx; r=(i+1)%nx
            sx[j,i]=mc(2*(q[j,i]-q[j,l]),.5*(q[j,r]-q[j,l]),2*(q[j,r]-q[j,i]))
            if 0<j<ny-1:
                sy[j,i]=mc(2*(q[j,i]-q[j-1,i]),.5*(q[j+1,i]-q[j-1,i]),2*(q[j+1,i]-q[j,i]))
    fx=np.empty_like(q); fy=np.empty((ny-1,nx))
    for j in range(ny):
        for i in range(nx):
            r=(i+1)%nx; a=.5*(u[j,i]+u[j,r])
            fx[j,i]=a*(q[j,i]+.5*sx[j,i] if a>=0 else q[j,r]-.5*sx[j,r])
            if j<ny-1:
                b=.5*(v[j,i]+v[j+1,i])
                fy[j,i]=b*(q[j,i]+.5*sy[j,i] if b>=0 else q[j+1,i]-.5*sy[j+1,i])
    out=np.zeros_like(q)
    for j in range(1,ny-1):
        for i in range(nx):
            l=(i-1)%nx; r=(i+1)%nx
            lap=(q[j,r]-2*q[j,i]+q[j,l])/dx**2+(q[j+1,i]-2*q[j,i]+q[j-1,i])/dy**2
            out[j,i]=-(fx[j,i]-fx[j,l])/dx-(fy[j,i]-fy[j-1,i])/dy+diff*lap
    return out

class FastUnmagnetizedAudit(AuditedSolver):
    def __init__(self,cfg):
        if cfg.b_field_strength!=0 or cfg.b_field_schedule!='static' or cfg.custom_schedule_nodes is not None or cfg.backend!='boussinesq_mhd':
            raise ValueError('only the zero-field invariant subspace is supported')
        super().__init__(cfg)
    def _rhs(self,state,b):
        self.rho,self.omega,self.psi_m=state
        if b!=0 or np.any(self.psi_m): raise ValueError('nonzero magnetic state in zero-field path')
        self._solve_streamfunction_and_velocity()
        c=self.config
        dr=transport_diffusion(self.rho,self.u,self.v,self.dx,self.dy,1/c.peclet_number)
        dw=transport_diffusion(self.omega,self.u,self.v,self.dx,self.dy,1/c.reynolds_number)-2*c.atwood_number*c.gravity*self._ddx_periodic(self.rho)
        dw[[0,-1]]=0
        self.stages.append(np.r_[boundary_flux(self),rates(self)])
        return dr,dw,np.zeros_like(self.psi_m)
