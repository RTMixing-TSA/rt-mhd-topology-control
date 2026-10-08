import numpy as np
from scipy.ndimage import label
from skimage.measure import euler_number

def compute_betti_numbers(binary_mask: np.ndarray) -> dict:
    #betti 0 = count of fluid structures
    structure = np.ones((3, 3), dtype=int)
    labeled_array, num_features = label(binary_mask, structure=structure)
    betti_0 = num_features
    chi = euler_number(binary_mask, connectivity=2)
    #betti 1 = count of fluid pockets 
    betti_1 = betti_0 - chi
    return {
        "betti_0": betti_0,
        "betti_1": betti_1,
        "euler_characteristic": chi
    }

if __name__ == "__main__":
    from masking import create_mixing_mask
    test_field = np.random.uniform(0, 1, (100, 100))
    mask = create_mixing_mask(test_field)
    topology = compute_betti_numbers(mask)
    
    print(f"Topology Results: B0 (Plumes)={topology['betti_0']}, B1 (Pockets)={topology['betti_1']}")
