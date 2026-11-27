"""Observed refinement sensitivity of a paired contrast; not a rigorous error bound."""
import math

def contrast_screen(comparator_coarse,comparator_fine,candidate_coarse,candidate_fine,*,topology_tolerance=.05):
    vals=(comparator_coarse,comparator_fine,candidate_coarse,candidate_fine,topology_tolerance)
    if not all(math.isfinite(x) and x>=0 for x in vals): raise ValueError('finite nonnegative scores and tolerance required')
    a=abs(comparator_fine-comparator_coarse); b=abs(candidate_fine-candidate_coarse)
    c=comparator_fine-candidate_fine; d=comparator_coarse-candidate_coarse
    scale=a+b
    return {'coarse_contrast':d,'fine_contrast':c,'comparator_grid_change':a,'candidate_grid_change':b,
            'observed_sensitivity_sum':scale,'topology_grid_screen':a<=topology_tolerance and b<=topology_tolerance,
            'positive_contrast_exceeds_observed_sensitivity':c>scale,
            'screen_passed':a<=topology_tolerance and b<=topology_tolerance and c>scale}
