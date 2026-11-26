# Phase 3 diagnostic reanalysis

`topology_diagnostics.json` records 105 concentration fields at the five saved times for each of the 21 Phase 2 trajectories. Input SHA256 digests match `mhd-phase2-validation-data.zip`'s raw manifest. `fields[:,0]` is concentration, independently checked via the width convention in Phase 2's JSON. The same x-periodic and bounded-y grid is used throughout. Both digital adjacencies and planar counts are supplied for comparison, and the 16 threshold pairs and 15/57 level integrations expose sensitivity. No physical convergence claim is made. `fine_restricted_to_coarse` is a subsample of the same fine solution, not a new coarse solution or a low-pass filter.

Phase 3 uses W=6 integral of cbar(1-cbar); Phase 2 used factor 4, so values differ by exactly 3/2 for the same field. The topology mask sample fractions and physical nodal area fractions have different quadrature conventions. See the scripts README for reproduction instructions.
