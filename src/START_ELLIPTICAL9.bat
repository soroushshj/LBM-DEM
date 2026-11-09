@echo off
rem v28.1: the 9 elliptical cases (3 oils x 3 facies) on a GPU PC
python run_campaign_v28.py --workers 4 --target-pvi 5 --only light_low_quality_elliptical light_medium_elliptical light_high_quality_elliptical medium_low_quality_elliptical medium_medium_elliptical medium_high_quality_elliptical heavy_low_quality_elliptical heavy_medium_elliptical heavy_high_quality_elliptical
pause
