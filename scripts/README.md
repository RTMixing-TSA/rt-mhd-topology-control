# scripts

Command-line reproducibility scripts for regenerating all benchmark datasets and manuscript figures from the project root or `scripts/` directory.

## Usage

```bash
# 1. Regenerate parameter sweep and optimization CSV datasets in manuscript/
python scripts/generate_publication.py

# 2. Regenerate all 60 density snapshots and summary analytical PDFs in figures/
python scripts/plot_publication_figures.py
```
