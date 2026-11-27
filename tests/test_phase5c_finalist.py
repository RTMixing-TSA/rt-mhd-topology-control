import numpy as np
import pytest
from scripts.phase5c_dense_feasibility import dense_check,widths
from scripts.phase5c_finalist_audit import budget_rows
from scripts.validate_nonlinear import AuditedSolver
from solver_interface.mhd_solver import MHDSolver,MHDConfig

def test_dense_constraint_detects_between_primary_samples():
    y=np.linspace(-1,1,33)[:,None]; base=np.broadcast_to(.5*(1+np.tanh(10*y)),(33,32)).copy(); fields=np.repeat(base[None],49,axis=0); ref=fields.copy(); assert dense_check(fields,ref)['feasible']; fields[1]=.5
    result=dense_check(fields,ref); assert not result['feasible']; assert result['violations']['absolute_mixedness_peak']==pytest.approx(.4); assert result['violations']['width_peak']==pytest.approx(.2)
    assert widths(fields)[0][-1]==pytest.approx(widths(ref)[0][-1])

def test_audited_custom_schedule_reproduces_trajectory():
    cfg=MHDConfig(resolution=(32,33),atwood_number=.1,seed=42,b_field_strength=.3,b_field_schedule='custom',custom_schedule_nodes=(.1,.3,.1),time_steps=40)
    t=np.linspace(0,.06,5); records,f=budget_rows(AuditedSolver(cfg),t); ref=MHDSolver(cfg).run_simulation(save_times=t)
    assert np.array_equal(f,np.stack([ref[float(x)] for x in t])); assert max(abs(x['mass_residual']) for x in records)<1e-10
    assert max(x['magnetic_div'] for x in records)<1e-10
