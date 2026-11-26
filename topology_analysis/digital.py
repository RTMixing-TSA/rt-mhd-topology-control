"""Digital topology on a rectangle or a cylinder (x periodic, y bounded)."""
import numpy as np
from scipy.ndimage import label, generate_binary_structure


def component_labels(mask, connectivity=2, *, periodic_x=False):
    """Label foreground with 4/8 neighbors; merge labels across the x seam."""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2 or not all(mask.shape):
        raise ValueError('mask must be a nonempty 2D array')
    if connectivity not in (1, 2):
        raise ValueError('connectivity must be 1 or 2')
    labels, n = label(mask, structure=generate_binary_structure(2, connectivity))
    if not periodic_x or n == 0:
        return labels, int(n)
    parent = np.arange(n + 1)

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    left, right = labels[:, 0], labels[:, -1]
    pairs = [(left, right)]
    if connectivity == 2:
        pairs += [(left[1:], right[:-1]), (left[:-1], right[1:])]
    for a, b in pairs:
        for i, j in zip(a[(a > 0) & (b > 0)], b[(a > 0) & (b > 0)]):
            parent[root(i)] = root(j)
    roots = np.array([root(i) for i in range(n + 1)])
    unique, compact = np.unique(roots, return_inverse=True)
    return compact[labels], int(len(unique) - 1)


def digital_euler(mask, connectivity=2, *, periodic_x=False):
    """Local 2x2 Euler contributions with complementary digital adjacency.

    A single occupied quadrant contributes +1/4; three contribute -1/4;
    a diagonal pair contributes -1/2 (8-connected) or +1/2 (4-connected).
    Pad only the bounded direction for a cylinder. No duplicate endpoint.
    """
    p = np.pad(np.asarray(mask, dtype=np.int8), ((1, 1), (0, 0) if periodic_x else (1, 1)))
    if periodic_x:
        q = np.roll(p, -1, axis=1)
        a, b, c, d = p[:-1], q[:-1], p[1:], q[1:]
    else:
        a, b, c, d = p[:-1, :-1], p[:-1, 1:], p[1:, :-1], p[1:, 1:]
    total = a+b+c+d
    diagonal = (total == 2) & (((a+d) == 2) | ((b+c) == 2))
    numerator = (np.count_nonzero(total == 1) - np.count_nonzero(total == 3)
                 + (2 if connectivity == 1 else -2)*np.count_nonzero(diagonal))
    if numerator % 4:
        raise ArithmeticError('nonintegral Euler characteristic')
    return int(numerator // 4)
