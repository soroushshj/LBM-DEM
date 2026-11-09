@echo off
rem v28 campaign: 7 loaded-feed window runs in parallel, each until plugging (K/K0 < 0.02), then an automatic report.
rem   1) python gpu_selfcheck.py      (once; send me the output)
rem   2) double-click this file.  Safe to close/stop and start again: it resumes from the checkpoints.
rem   Progress at any time (second window):  python run_campaign_v28.py --status
rem   Workers: 4 is a safe start; use 7 if GPU-Util stays below ~90 % and no CPU core is at 100 % beyond its own process.
python run_campaign_v28.py --workers 4
pause
