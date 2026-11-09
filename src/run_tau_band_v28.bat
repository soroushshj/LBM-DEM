@echo off
rem v28 - sensitivity band of the precipitation time constant TAU_PREC_S (literature: seconds ... months) for the two key oils
rem results go to outputs_v28_tau<value>\ ; core upstream distance 0.05 m (edit LBM_CORE_UPSTREAM_M to test another)
set LBM_CORE_UPSTREAM_M=0.05
setlocal enabledelayedexpansion
for %%T in (5 60 600 3600) do (
  set LBM_TAU_PREC_S=%%T
  set LBM_OUT_SUFFIX=_tau%%T
  python run_medium_low_quality_stag_circle.py
  python run_heavy_low_quality_stag_circle.py
)
pause
