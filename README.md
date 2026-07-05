# rt-mhd-topology-control
# Topology-Aware Magnetic Control of Rayleigh-Taylor Mixing

This repository contains the simulation, analysis, optimization, and manuscript code for a computational research project on topology-aware magnetic control of Rayleigh-Taylor mixing.

## Project Summary

Rayleigh-Taylor instability occurs when a dense fluid accelerates into a lighter fluid, producing bubbles, spikes, plumes, and complex mixing. This project investigates whether time-dependent magnetic fields can control not only the amount of mixing, but also the topology of the mixing morphology.

The project includes:

- Magnetohydrodynamic simulation
- Rayleigh-Taylor instability modeling
- Topological data analysis
- Betti number extraction
- Optimization of time-dependent magnetic-field schedules
- Reproducible computational research workflows

## Team Roles

### Avi — MHD Solver Lead
Responsible for configuring and running the PLUTO MHD solver, implementing time-dependent magnetic-field schedules, compiling with MPI, and generating simulation data.

### Shubam — Topology Analysis Lead
Responsible for processing simulation output, converting density fields into binary masks, computing Betti numbers and related topology metrics, and building the analysis interface.

### Tristan — Optimization and Integration Lead
Responsible for connecting the solver and analysis pipelines, building the Optuna optimization loop, maintaining the GitHub repository, managing experiment metadata, and preparing the LaTeX manuscript.

## Repository Structure

```text
rt-mhd-topology-control/
  configs/
  solver_interface/
  topology_analysis/
  optimization/
  scripts/
  docs/
  manuscript/
  figures/
  tests/
