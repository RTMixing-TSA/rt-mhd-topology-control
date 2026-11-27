import numpy as np
import pytest
from scripts.phase5b_sampling import sampling_checks

def test_flat_resolved_layer_sampling_checks():
    y=np.linspace(-1,1,65); c=.5*(1+np.tanh(8*y[:,None]))*np.ones((1,64)); f=np.repeat(c[None],25,axis=0)
    r=sampling_checks(f)
    assert all(r['passed'].values()) and r['primary_25_33']==0 and r['connectivity_difference']==0

def test_sampling_rejects_overshoot():
    with pytest.raises(ValueError): sampling_checks(np.full((25,4,4),1.01))
