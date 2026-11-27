import pytest
from scripts.phase5b_contrast import contrast_screen

def test_positive_contrast_exceeds_refinement_changes():
    r=contrast_screen(.25,.27,.1,.11); assert r['screen_passed']; assert r['fine_contrast']==pytest.approx(.16); assert r['observed_sensitivity_sum']==pytest.approx(.03)

def test_uncertain_contrast_not_accepted():
    r=contrast_screen(.2,.18,.13,.17); assert r['topology_grid_screen']; assert not r['screen_passed']

def test_grid_failure_not_hidden_by_large_contrast():
    r=contrast_screen(.2,.5,.1,.12); assert r['positive_contrast_exceeds_observed_sensitivity']; assert not r['screen_passed']

def test_negative_or_nonfinite_score_rejected():
    for x in (-1,float('nan')):
        with pytest.raises(ValueError): contrast_screen(x,1,1,1)
