#!/usr/bin/env python3
"""Prints porosity / percolation / narrowest throat for all 18 geometries (no GPU needed)."""
import os, sys
import numpy as np
from scipy import ndimage
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from LBM_DEM_HCZ_v28_gpu import generate_rock_geometry, geometry_seed_for, ALL_GRAIN_SHAPES

def percolates(g):
    t = np.concatenate([g, g, g], axis=1); lab, _ = ndimage.label(t)
    return len(set(lab[0][t[0] == 1]) & set(lab[-1][t[-1] == 1])) > 0

def narrowest(g):
    t = np.concatenate([g, g, g], axis=1); edt = ndimage.distance_transform_edt(t); lo, hi = 0.0, float(edt.max())
    for _ in range(30):
        mid = 0.5 * (lo + hi); m = (edt >= mid).astype(int); lab, _ = ndimage.label(m)
        if len(set(lab[0][m[0] == 1]) & set(lab[-1][m[-1] == 1])) > 0: lo = mid
        else: hi = mid
    return 2 * lo

bad = 0
print(f"{'shape':18s}{'facies':14s}{'phi':>7s}{'throat':>8s}  percolates")
for sh in ALL_GRAIN_SHAPES:
    for rc in ("low_quality", "medium", "high_quality"):
        g = generate_rock_geometry(rc, seed=geometry_seed_for(rc), grain_shape=sh)
        th = narrowest(g); ok = percolates(g) and th >= 3.99; bad += (not ok)
        print(f"{sh:18s}{rc:14s}{g.mean():7.3f}{th:8.1f}  {percolates(g)}{'' if ok else '   <-- PROBLEM'}")
print("ALL OK" if bad == 0 else f"{bad} PROBLEM(S)")
sys.exit(1 if bad else 0)
