# Decision log

What we tried, what we found, what we decided and why. Newest entries at the bottom of each phase.

## Phase 1: data preparation

### Setup
- Python 3.13 virtualenv in `.venv`, pinned versions in `requirements.txt`.
- All settings in `configs/config.yaml`, fixed seed 42.
- Data files are git-ignored (`data/raw/*`, `data/processed/*`); `.gitkeep` keeps the empty folders in a fresh clone.
