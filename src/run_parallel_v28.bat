@echo off
rem v28 - all 54 runs, several processes at once on the GPU (edit --workers; try 4..6)
python run_parallel_v28.py --workers 4
pause
