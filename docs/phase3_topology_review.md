# Phase 3 — scientific topology review

Base: the Phase 2 files reconstructed from the Phase 1 corrected archive and the Phase 2 patch (user's remote commit `ecd5b26`). No solver changes, no optimization campaign, no changes to legacy CSV/PDF outputs. The objective formula and optimization settings remain unchanged; its input metrics are now periodic.

## Mathematical implementation

For uniform endpoint-exclusive x samples and bounded y, the digital domain is a cylinder. Component labels from SciPy are merged at the seam via disjoint sets; for 8-neighbor foreground this includes diagonal seam contacts. Use the dual background adjacency (4-neighbor for 8-neighbor foreground, 8-neighbor for 4-neighbor foreground). Euler characteristic is computed from the 2x2 corner configurations, padding only y in periodic mode: chi=(Q1-Q3+s*2*Qd)/4, where Q1 and Q3 count windows with one and three occupied corners, Qd counts diagonal-only pairs, and s=-1 for 8-connected foreground and +1 for 4-connected foreground. Rectangular mode pads both axes. This local formula corresponds to the Euler count with diagonal vertex contacts joined or split, respectively. Neither a bounded rectangle nor a cylinder with bounded y can support a 2-cycle in these masks, hence beta1=beta0-chi. A band surrounding the cylinder has beta1=1; an additional ordinary hole increases beta1 by one. Multiple separate bands can each carry a cycle. Beta1 does not specifically count detached pockets.

Reviewer oracle: independent Python graph flood fill of foreground and complementary background. The cylinder embeds as an annulus in the plane, with distinct inner and outer complementary caps represented by the two added y rows. Background may connect those caps through the mask's complement. The total number of complementary connected regions minus one is beta1. For planar mode the padding surrounds all sides. Oracle does not use the production labeling or Euler implementation.

## Verification performed

- 2,048 exhaustive comparisons (all 512 masks of shape 3x3, both adjacencies, both boundary modes), 120 randomized 9x13 periodic mask comparisons, 360 horizontal-roll comparisons, all exact.
- 42 independent oracle comparisons on the 21 final simulation masks (two adjacencies), all exact. All 105 saved masks passed a horizontal-roll check. Checksums for all 21 raw NPZs verified.
- 35 focused pytest cases passed (19 existing topology, 12 new periodic topology and integration checks, four existing publication pipeline tests). A full regression attempt was started, but not yet confirmed complete at delivery. The production optimizer and solver have long-running tests. CI should execute the full suite. No claim of a clean full suite.
- The first new flat-profile test incorrectly expected W<0.2. Independent integration of c=0.5(1+tanh(y/0.08)) gives W approximately 3*0.08=0.24; corrected to the analytic value and reran successfully. This was a test expectation error, not a solver change.
- Manufactured periodic sinusoid gives centered-gradient normalized TV approaching 0.8, invariant under cyclic translation. This is a gradient proxy, not a geometric tracing algorithm; it can miss unresolved/Nyquist features.
- Reanalysis reproduced byte-for-byte on repeat in the same environment. Width cross-check on every snapshot: Phase 2 used factor 4, current public metrics retain historical factor 6, so W_phase3=1.5*W_phase2. No raw physics differences are implied by this change of convention.

## Phase 2 reanalysis findings

21 trajectories, 5 times each, 105 fields. Planar vs periodic Betti pair differed in all 105; beta0 changed in 19 and beta1 in 104 (counts overlap). This reflects both seam connectivity and legitimate circumferential cycles, not necessarily 105 distinct broken components. 4/8 adjacency changed the pair in 21 fields. Across 16 segmentation threshold pairs, total beta varied in 61 fields. The 15-level and 57-level integrated curves differed in at least one integral in 103 fields (absolute difference >1e-10); nonzero difference alone is not necessarily important, but the numerical values below show material examples.

Final time, CFL 0.2, default [0.1,0.9] mask:

|Case|32 x 33|64 x 65|128 x 129|256 x 257|Range of beta0+beta1 across thresholds at finest tested grid|
|---|---|---|---|---|---|
|low unforced|(1,1)|(1,2)|(1,5)|(1,2)|2–5|
|mid pulse|(1,1)|(1,2)|(1,1)|—|2–4|
|high unforced|(1,1)|(2,4)|(1,3)|—|4–21|
|high static|(1,2)|(1,2)|(1,1)|—|2–3|

Example: low unforced 128 vs 256 has W=0.867832 vs 0.877729 (historical factor 6) and beta1=5 vs 2. At high unforced 64 vs 128, pairs are (2,4) and (1,3); the 128 solution sampled only at the 64 grid nodes yields (1,14). Restriction by point sampling is not filtering; it demonstrates that representation affects topology, not an estimate of a continuum invariant. Low unforced 128: integrated beta0=3.342857 (15 levels) vs 2.571429 (57 levels). All data remain diagnostic only. High Atwood cases also carry the previously documented Boussinesq model limitations.

## Diagnostic interpretation and scope decisions

A thin smooth horizontal transition and fully homogeneous c=0.5 have identical (1,1) on the cylinder. The new absolute mixedness M=(1/area) integral 4c(1-c) separates them (approximately 0.08 versus 1 for the analytic test); W likewise 0.24 vs 3. Separate heavy/light phase-rich masks at 0.9 and 0.1 identify connected excursion sets, not individual physical plumes. The threshold 0.9 and 8/4 convention are explicit choices, not calibrated physical thresholds. The penetration mask excludes equality at 0.5; a half-domain majority-phase area is not a plume count. Sample fraction in threshold sensitivity differs from nodal physical area quadrature. No arbitrary minimum-size filter is activated because a constant pixel cutoff changes its physical meaning across grids. A physically justified scale and convergence tolerance must be established before choosing a robust objective. Betti activity entropy is Shannon entropy of sampled activity and has no birth-death pairing; the misleading legacy key is removed, with no current production consumers. Full persistent homology remains optional; not implemented.

The solver grid and legacy result generation workflow are unchanged, except that analysis callers now explicitly use the corrected periodic metrics. The 12-column production CSV schema remains unchanged; additional diagnostics are recorded separately. Existing manuscript text remains a marked legacy draft, not a description of the new code. Do not compare archived optimization costs with new costs. The next phase should specify a physical mixing constraint or matched-mixing comparison, a resolution-aware topology objective, equal squared-field controls, and generalization testing. No final production optimization is authorized until numerical/topological convergence has been assessed for the proposed conditions. This is self-review with independent algorithms, not independent human peer review.
