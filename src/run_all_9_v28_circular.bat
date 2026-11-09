@echo off
rem v28 - all 9 (oil x facies) runs for grain shape: circular
python run_light_low_quality_circular.py
python run_light_medium_circular.py
python run_light_high_quality_circular.py
python run_medium_low_quality_circular.py
python run_medium_medium_circular.py
python run_medium_high_quality_circular.py
python run_heavy_low_quality_circular.py
python run_heavy_medium_circular.py
python run_heavy_high_quality_circular.py
pause
