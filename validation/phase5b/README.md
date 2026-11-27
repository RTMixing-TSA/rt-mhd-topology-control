# Phase 5B — cross-discretization and high-resolution verification

Development-only outputs. The production gate remains closed. `summary.json` contains raw-field hashes, run metadata and numerical comparisons; `scale_sensitivity.json` contains the separate five-scale analysis of the authenticated Phase 5 fields. Raw NPZ arrays are supplied separately, not stored in Git. `docs/phase5b_protocol.md` is a proposed design, not an approved preregistration.

Run commands in the repository root. Install core dependencies (Python 3.11/3.12 with NumPy 2 and SciPy 1.14+); optional Numba acceleration: `python -m pip install -e ".[verify-fast]"`. Use `finite` instead of `fast-zero` if Numba is unavailable. The accelerator preserves the original numerical scheme in the zero-field invariant subspace only; no magnetized runs use it. Each command creates a new directory and will fail if the directory already exists. The `runs/` tree is ignored by Git.

```bash
python scripts/phase5b_verify.py run --case no_field --grid 512 --seed 42 --method fast-zero --output runs/phase5b/no42_512
python scripts/phase5b_verify.py run --case no_field --grid 512 --seed 43 --method fast-zero --output runs/phase5b/no43_512
python scripts/phase5b_verify.py run --case weak_static --grid 512 --seed 42 --method finite --output runs/phase5b/weak_static42_512
python scripts/phase5b_verify.py run --case weak_ramp --grid 512 --seed 42 --method finite --output runs/phase5b/weak_ramp42_512
```

The last two commands are outstanding high-resolution checks, not completed results. Repeat for additional development seeds and weak schedules before proposing any weak-budget confirmation. The solver can run on a CPU; 512-grid calculations are expensive. Use one process per independent run and distinct output directories; do not run multiple processes with the same output path.

To compare two completed runs with matching physical configuration and nested grids:

```bash
python scripts/phase5b_verify.py compare --a runs/phase5b/weak_static42_256 --b runs/phase5b/weak_static42_512 --output runs/phase5b/weak_static42_comparison.json
```

Alternatively use the previously downloaded Phase 5 raw archive (extract and substitute its actual folder containing the NPZ files):

```bash
python scripts/phase5b_verify.py compare --phase5-raw path/to/phase5/raw --phase5-grid 256 --b runs/phase5b/no42_512 --output runs/phase5b/no42_comparison.json
python scripts/phase5b_scale_sensitivity.py --raw path/to/phase5/raw --output runs/phase5b/scales.json --workers 2
```

Independent spectral reference (constant magnetic field only):

```bash
python scripts/phase5b_verify.py run --case no_field --grid 256 --seed 42 --method spectral --steps 960 --output runs/phase5b/ref_no42_256
python scripts/phase5b_verify.py run --case static --grid 256 --seed 42 --method spectral --steps 960 --output runs/phase5b/ref_static42_256
```

The original executed drivers, logs and raw checksums are included in the separate raw archive. The portable runner reproduces the same computational settings; source hashes for the original wrappers were captured after their execution (the computational modules did not change). The earlier weak-static runner version is also retained because the subsequent revision added the diffusion-length scale to the comparison routine; this does not alter the simulation. Raw checksum authenticates a recorded artifact, not the truth of unverified physics. Do not use spectral topology results when scalar bounds are violated, and do not compare with unrelated phase/configuration files.
