import numpy as np
import gudhi

def compute_betti_numbers(mask):
    cubical_complex = gudhi.CubicalComplex(
        dimensions=mask.shape, 
        top_dimensional_cells=mask.flatten('F')
    )
    cubical_complex.compute_persistence()
    betti = cubical_complex.persistent_betti_numbers(0, 0.5)
    
    b0 = betti[0] if len(betti) > 0 else 0
    b1 = betti[1] if len(betti) > 1 else 0
    
    return b0, b1

def compute_wasserstein_distance(pers1, pers2):
    return gudhi.wasserstein.wasserstein_distance(pers1, pers2, order=1, internal_p=2)

def extract_persistence_diagram(mask):
    cubical_complex = gudhi.CubicalComplex(
        dimensions=mask.shape, 
        top_dimensional_cells=mask.flatten('F')
    )
    return cubical_complex.compute_persistence()