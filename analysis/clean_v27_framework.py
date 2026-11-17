#!/usr/bin/env python3
"""Clean a v27 library geometry so that it obeys the v29 rules before matrix grains are added:
 (1) isolated pores are filled; (2) pore regions reached only through passages < 4 cells are filled (their narrow access
 stays as a dead-end corner); (3) narrow shortcut slits (< 4 cells, connecting the wide pore space at two places) are filled.
Nothing is removed from the grains."""
import sys, os
import numpy as np
from scipy import ndimage
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_packed_v29 as P
import make_matrix_v29d as Mx

NX, NY = P.NX, P.NY

def clean(g):
    pore = P.keep_connected(g.astype(bool)); log = []
    for it in range(20):
        t = Mx.tile(pore); D = ndimage.distance_transform_edt(t); core = D >= 2.0
        lab, n = ndimage.label(core)
        midlab = lab[:, NY:2 * NY]; ids = [i for i in np.unique(midlab[core[:, NY:2 * NY]]) if i]
        main = [i for i in ids if (lab[0] == i).any() and (lab[-1] == i).any()]
        if not main: raise RuntimeError("no 4-cell-wide inlet->outlet path")
        main = max(main, key=lambda i: (lab == i).sum())
        side = core & (lab != main) & (lab > 0)
        changed = 0
        if side.any():                                   # fill the side wide regions (opened halo of their core)
            halo = (ndimage.distance_transform_edt(~side) < 2.0) & t
            mainhalo = (ndimage.distance_transform_edt(~(lab == main)) < 2.0)
            fill = (halo & ~mainhalo)[:, NY:2 * NY]
            pore = P.keep_connected(pore & ~fill); changed += int(fill.sum())
        pc = Mx.passage_cells(pore)
        if pc.any():
            pore = P.keep_connected(pore & ~pc); changed += int(pc.sum())
        log.append(changed)
        if changed == 0: break
    return pore, log

if __name__ == "__main__":
    lib = np.load(sys.argv[1]); out = sys.argv[2]
    for k in sys.argv[3:]:
        p, log = clean(lib[k]); g = p.astype(np.uint8)
        print(k, "porosity", round(float(lib[k].mean()), 4), "->", round(float(g.mean()), 4), "filled per pass", log, "core_ok", Mx.core_ok(p),
              "narrowest", round(P.narrowest(g), 2), "paths", Mx.n_paths(g, True))
        np.save(os.path.join(out, k + "_clean.npy"), g)
