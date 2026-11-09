#!/usr/bin/env python3
"""
Measures the speed of the production loop on THIS machine and projects the run time, so that LBM_TARGET_PVI can be chosen sensibly.
One pore volume (PVI = 1, = one replacement of the 450 um window) takes about 100 000-160 000 steps (depends on the facies; 160 000 is used below = conservative).

  python gpu_speed_v28.py                 # GPU (cupy)
  LBM_USE_GPU=0 python gpu_speed_v28.py   # CPU
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from LBM_DEM_HCZ_v28_gpu import OIL_LIBRARY, run_simulation, stable_seed
use_gpu = os.environ.get("LBM_USE_GPU", "1") != "0"
STEPS_PER_PVI = 160000


def timed(n):
    t0 = time.time()
    run_simulation("low_quality", OIL_LIBRARY["medium"], max_iter=n, seed=1, out_dir=None, run_tag="speed", snapshot_interval=10**9,
                   target_pvi=None, checkpoint_path=None, max_wall_seconds=None, use_gpu=use_gpu, grain_shape="stag_circle")
    return time.time() - t0


a = timed(1500)       # warm-up to the steady flow (~11 000 steps) + 1500 damage steps
b = timed(5500)       # same warm-up + 5500 damage steps
per = (b - a) / 4000.0
print(f"\n{'GPU' if use_gpu else 'CPU'}: {1.0/per:.0f} damage-steps/s  ({per*1e3:.2f} ms/step)")
print(f"one PVI (~{STEPS_PER_PVI} steps): {per*STEPS_PER_PVI/3600:.2f} h")
for pvi in (1, 5, 10, 20):
    print(f"  PVI = {pvi:2d}: {per*STEPS_PER_PVI*pvi/3600:7.1f} h per run  (54 runs one after the other: {54*per*STEPS_PER_PVI*pvi/3600/24:6.1f} days; several processes in parallel on the GPU are faster, see run_parallel_v28.py)")
