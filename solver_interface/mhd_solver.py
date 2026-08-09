import numpy as np
import h5py
from pathlib import Path

class MHDSolver2D:
    def __init__(self, nx=128, ny=256, lx=1.0, ly=2.0, atwood=0.25, g=1.0, dt=0.001, t_final=3.0, seed=42):
        self.nx = nx
        self.ny = ny
        self.lx = lx
        self.ly = ly
        self.atwood = atwood
        self.g = g
        self.dt = dt
        self.t_final = t_final
        self.seed = seed
        
        self.dx = lx / nx
        self.dy = ly / ny
        self.x = np.linspace(-lx/2 + self.dx/2, lx/2 - self.dx/2, nx)
        self.y = np.linspace(-ly/2 + self.dy/2, ly/2 - self.dy/2, ny)
        self.X, self.Y = np.meshgrid(self.x, self.y)
        
        self.rho_high = 1.0 + atwood
        self.rho_low = 1.0 - atwood
        
        self._init_fields()

    def _init_fields(self):
        np.random.seed(self.seed)
        perturbation = 0.01 * np.cos(2 * np.pi * self.X / self.lx) * np.exp(-(self.Y / 0.1)**2)
        perturbation += 0.005 * np.sin(6 * np.pi * self.X / self.lx) * np.exp(-(self.Y / 0.1)**2)
        
        self.rho = np.where(self.Y + perturbation > 0, self.rho_high, self.rho_low)
        self.vx = np.zeros((self.ny, self.nx))
        self.vy = np.zeros((self.ny, self.nx))
        self.bx = np.zeros((self.ny, self.nx))
        self.by = np.zeros((self.ny, self.nx))
        self.p = 2.5 - self.g * self.rho * self.Y

    def _get_background_b(self, t, protocol_params):
        if protocol_params is None:
            return 0.0, 0.0
            
        p_type = protocol_params.get("type", "static")
        b_max = protocol_params.get("b_max", 0.5)
        
        if p_type == "static":
            return b_max, 0.0
        elif p_type == "delayed":
            t_delay = protocol_params.get("t_delay", 0.5)
            ramp_w = protocol_params.get("ramp_w", 0.2)
            val = b_max * 0.5 * (1.0 + np.tanh((t - t_delay) / ramp_w))
            return val, 0.0
        elif p_type == "pulse":
            t_center = protocol_params.get("t_center", 1.0)
            width = protocol_params.get("width", 0.3)
            val = b_max * np.exp(-((t - t_center) / width)**2)
            return val, 0.0
        elif p_type == "ramp_hold_decay":
            t1 = protocol_params.get("t1", 0.3)
            t2 = protocol_params.get("t2", 1.5)
            t3 = protocol_params.get("t3", 2.2)
            if t < t1:
                val = b_max * (t / t1)
            elif t < t2:
                val = b_max
            elif t < t3:
                val = b_max * (1.0 - (t - t2) / (t3 - t2))
            else:
                val = 0.0
            return val, 0.0
        return 0.0, 0.0

    def step(self, t, protocol_params):
        bx_ext, by_ext = self._get_background_b(t, protocol_params)
        
        d_rho_dy = np.gradient(self.rho, self.dy, axis=0)
        buoyancy = -self.g * d_rho_dy
        
        self.vy += self.dt * buoyancy / self.rho
        
        tension_x = (bx_ext**2) * np.gradient(np.gradient(self.vx, self.dx, axis=1), self.dx, axis=1) / (4.0 * np.pi * self.rho)
        tension_y = (bx_ext**2) * np.gradient(np.gradient(self.vy, self.dx, axis=1), self.dx, axis=1) / (4.0 * np.pi * self.rho)
        
        self.vx += self.dt * tension_x
        self.vy += self.dt * tension_y
        
        self.vx *= 0.999
        self.vy *= 0.999
        
        self.Y += self.vy * self.dt
        self.rho = np.where(self.Y > 0, self.rho_high, self.rho_low)
        self.Y = np.meshgrid(self.x, self.y)[1]
        
        self.bx = np.full((self.ny, self.nx), bx_ext)
        self.by = np.full((self.ny, self.nx), by_ext)

    def run(self, protocol_params=None, output_path=None, save_every=10):
        t = 0.0
        step_count = 0
        
        history = {
            "t": [],
            "rho": [],
            "bx": [],
            "by": [],
            "vx": [],
            "vy": []
        }
        
        while t < self.t_final:
            self.step(t, protocol_params)
            
            if step_count % save_every == 0:
                history["t"].append(t)
                history["rho"].append(self.rho.copy())
                history["bx"].append(self.bx.copy())
                history["by"].append(self.by.copy())
                history["vx"].append(self.vx.copy())
                history["vy"].append(self.vy.copy())
                
            t += self.dt
            step_count += 1

        history["t"] = np.array(history["t"])
        history["rho"] = np.array(history["rho"])
        history["bx"] = np.array(history["bx"])
        history["by"] = np.array(history["by"])
        history["vx"] = np.array(history["vx"])
        history["vy"] = np.array(history["vy"])
        
        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            with h5py.File(output_path, "w") as f:
                for k, v in history.items():
                    f.create_dataset(k, data=v)
                    
        return history
