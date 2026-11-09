@echo off
rem v28 - pore-scale window runs WITH A HIGH PARTICLE LOAD, to reach the large deposit states (sigma up to ~0.05, K/K0 -> 0.3 and below)
rem that a laboratory core reaches near its inlet.  LBM_FPRE_OVERRIDE = fraction of the feed asphaltene that enters the window as particles
rem (natural: light 0.26, medium 0.19, heavy 0.03).  For the medium oil K(sigma) of a x4.3-loaded run agreed with the natural-load run within 1 %
rem in the overlapping range (README 8).  TESTED: medium at 0.8 (stable to PVI=8).  NOT stable: heavy at 0.8 (NaN at PVI=5, README 10) -> 0.3 here (untested).
rem Edit LBM_TARGET_PVI: 40 is a good start on the GPU (see gpu_speed_v28.py for the cost).  Results -> outputs_v28_loaded\
set LBM_TARGET_PVI=40
rem the old hard cap of 2 million steps stopped runs at PVI ~8-12 BEFORE plugging; raised here (see run_campaign_v28.py for the full 7-run campaign)
set LBM_MAX_ITER=12000000
set LBM_OUT_SUFFIX=_loaded
set LBM_FPRE_OVERRIDE=0.8
python run_medium_low_quality_stag_circle.py
set LBM_FPRE_OVERRIDE=0.3
python run_heavy_low_quality_stag_circle.py
python run_light_low_quality_stag_circle.py
pause
