@echo off
rem v28 - independent stochastic realisations (particle births, Brownian motion, capture events) of the SAME geometry; the spread of FDI/PPR between seeds is the statistical error bar of one run
rem results go to outputs_v28_seed<k>\
setlocal enabledelayedexpansion
for %%S in (0 1 2 3 4) do (
  set LBM_SEED_OFFSET=%%S
  set LBM_OUT_SUFFIX=_seed%%S
  python run_medium_low_quality_stag_circle.py
  python run_heavy_low_quality_stag_circle.py
)
pause
