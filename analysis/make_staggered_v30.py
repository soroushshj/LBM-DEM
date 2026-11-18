#!/usr/bin/env python3
"""v30 staggered geometries: stag_circle and stag_square at porosity just below 0.20, 0.30, 0.40.
usage: python make_staggered_v30.py OUT_DIR
1 = pore, 0 = solid, [x, y] 300x150, flow along x, periodic in y.  ncol columns, n equal grains per column, equal vertical
gaps; odd columns shifted by half a period.  Accepted only if: throat metric >= 4 cells, the 4-cell-wide pore space is one
inlet->outlet region, no passage < 4 cells, >= 3 independent flow paths.  Among accepted designs the one closest below the
target is kept (ties: more grains)."""
import sys, os, json, itertools
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_packed_v29 as P, make_matrix_v29d as Mx, check_flow_paths_v29 as F
NX, NY = 300, 150

def stag(shape, r, n, ncol):
    gap = (NY - n * 2 * r) / n
    yc = gap / 2 + r + np.arange(n) * (2 * r + gap); mid = yc + (2 * r + gap) / 2
    sx = NX / ncol; g = np.ones((NX, NY), np.uint8)
    ii = np.arange(NX)[:, None] + 0.5; jj = np.arange(NY)[None, :] + 0.5
    for k in range(ncol):
        xc = sx * k + sx / 2
        for c in (yc if k % 2 == 0 else mid):
            dy = (jj - c + NY / 2) % NY - NY / 2
            if shape == "stag_circle":
                g[((ii - xc) ** 2 + dy ** 2) <= r * r] = 0
            else:
                g[(np.abs(ii - xc) <= r) & (np.abs(dy) <= r)] = 0
    return g, gap, sx

def ok(g):
    p = g.astype(bool)
    return (P.percolates(g) and P.narrowest(g) >= 3.99 and Mx.core_ok(p) and int(p.sum() - P.keep_connected(p).sum()) == 0)

if __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True); G = {}; rows = []
    for shape in ("stag_circle", "stag_square"):
        cands = []
        for n in range(2, 9):
            for ncol in range(3, 17):
                for r in np.arange(8.0, 40.0, 0.25):
                    gap = (NY - n * 2 * r) / n; sx = NX / ncol
                    if gap < 4.0: break
                    if shape == "stag_square" and sx - 2 * r < 4.0: continue
                    if shape == "stag_circle" and np.hypot(sx, (2 * r + gap) / 2) - 2 * r < 4.0: continue
                    if 2 * sx - 2 * r < 4.0: continue                       # same row, two columns apart
                    g, gap, sx = stag(shape, r, n, ncol)
                    gd = (np.hypot(sx, (2 * r + gap) / 2) - 2 * r) if shape == "stag_circle" else (sx - 2 * r)
                    cands.append((float(g.mean()), n, ncol, float(r), gap, sx, g, abs(gap - gd)))
        for tgt in ((0.20, 0.30, 0.40) if shape == 'stag_square' else (0.20, 0.30, 0.40, 0.26)):
            if tgt == 0.26:
                pool = sorted([c for c in cands if c[1] >= 3], key=lambda c: c[0])         # lowest porosity reachable
            else:                                                                           # just below the target, most uniform gaps
                pool = sorted([c for c in cands if tgt - 0.02 <= c[0] < tgt - 0.002 and c[1] >= 3], key=lambda c: (round(c[7]), tgt - c[0]))
            for c in pool:
                g = c[6]
                if not ok(g): continue
                npth = F.n_paths(g, True)
                if npth < 3: continue
                key = f"{shape}__phi{int(round(tgt * 100)) - 1}" if tgt != 0.26 else f"{shape}__phi_min"
                G[key] = g
                rows.append({"key": key, "porosity": round(c[0], 4), "grains_per_column": c[1], "columns": c[2], "half_size_cells": c[3],
                             "vertical_gap_cells": round(c[4], 2), "column_spacing_cells": c[5], "throat_metric_cells": round(P.narrowest(g), 2),
                             "independent_paths_4cells_wide": npth})
                print(rows[-1], flush=True); break
            else:
                print("NO DESIGN for", shape, tgt, flush=True)
    np.savez_compressed(os.path.join(out, "staggered_v30.npz"), **G)
    json.dump(rows, open(os.path.join(out, "staggered_v30.json"), "w"), indent=1)
