# Coding Standards

This document defines basic coding and collaboration standards for the Rayleigh-Taylor MHD topology-control project.

## Purpose

The goal of these standards is to keep the codebase readable, reproducible, and easy for all team members to understand. This project combines MHD simulation, topology analysis, optimization, and manuscript generation, so code organization is extremely important.

## General Rules

1. Write code that another team member can understand.
2. Use clear file names and function names.
3. Avoid hard-coding important parameters inside scripts.
4. Store important parameters in configuration files when possible.
5. Keep raw simulation data out of GitHub.
6. Document major decisions in `docs/experiment_log.md`.
7. Do not push broken code to `main` or `dev`.
8. Run `pytest -v` and confirm all unit and integration tests pass before committing.

## Branch Workflow

The main branches are:

```text
main
dev
tristan/optimization
avi/solver
shubam/topology
```
