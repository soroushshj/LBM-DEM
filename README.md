# LBM-DEM: asphaltene deposition and formation damage (2D, PhD project)

2D lattice-Boltzmann (D2Q9, TRT) + discrete-element model of asphaltene deposition in porous media (300x150 cells, dx = 1.5 um).
Case matrix: 3 facies (low_quality / medium / high_quality) x 3 oils (light / medium / heavy) x 6 geometries = 54 cases.
Geometries: stag_circle, stag_square, circular, elliptical, angular, elongated_angular.

## Layout
- `src/`      current code (v28.1): solver `LBM_DEM_HCZ_v28_gpu.py`, per-case drivers `run_<oil>_<facies>_<geometry>.py`, campaign runner `run_campaign_v28.py`, READMEs.
- `colab/`    Colab notebooks and `run_elliptical9_cpu.py` (CPU run of the 9 elliptical cases).
- `docs/`     report (Persian PDF), English presentation (PPTX), case matrix PDF, older reports.
- `history/`  earlier code versions (v14 ... v30) and packages.
- `STATUS.md` what has been run, what has not, known problems. **Read this first.**

## Run (GPU, 9 cases of one geometry)
```
cd src
python gpu_selfcheck.py
python run_campaign_v28.py --workers 4 --target-pvi 5 --only <tag> <tag> ...     # tags: <oil>_<facies>_<geometry>
```
CPU only: add `--allow-cpu --workers 2` (about 5 steps/s per job; days per case).
Outputs go to `src/outputs_v28_plug/` (not tracked). Runs resume from their 30-min checkpoints.
