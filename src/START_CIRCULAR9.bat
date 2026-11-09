@echo off
rem v28: the 9 circular cases (3 oils x 3 facies) on THIS PC's GPU, in parallel, each until plugging (or PVI 5).
rem Safe to close and start again: resumes from checkpoints. Progress (second window):  python run_campaign_v28.py --status --only light_low_quality_circular light_medium_circular light_high_quality_circular medium_low_quality_circular medium_medium_circular medium_high_quality_circular heavy_low_quality_circular heavy_medium_circular heavy_high_quality_circular
python run_campaign_v28.py --workers 4 --target-pvi 5 --only light_low_quality_circular light_medium_circular light_high_quality_circular medium_low_quality_circular medium_medium_circular medium_high_quality_circular heavy_low_quality_circular heavy_medium_circular heavy_high_quality_circular
pause
