@echo off
rem v28 - all 9 (oil x facies) runs for grain shape: elliptical
python run_light_low_quality_elliptical.py
python run_light_medium_elliptical.py
python run_light_high_quality_elliptical.py
python run_medium_low_quality_elliptical.py
python run_medium_medium_elliptical.py
python run_medium_high_quality_elliptical.py
python run_heavy_low_quality_elliptical.py
python run_heavy_medium_elliptical.py
python run_heavy_high_quality_elliptical.py
pause
