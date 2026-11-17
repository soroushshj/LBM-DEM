#!/usr/bin/env python3
"""Number of independent inlet->outlet flow paths of each v29 geometry.
usage: python check_flow_paths_v29.py geometry_library_v29.npz [table.json]
Method: skeleton (medial axis) of the pore space, periodic in y; maximum number of node-disjoint skeleton paths from the
inlet side (x < 8) to the outlet side (x > nx-9) by max-flow with unit node capacity: two paths never share a pore body
or a throat. 'wide' repeats it using only skeleton points that are >= 2 cells from every grain (passages >= 4 cells)."""
import sys, json
import numpy as np, networkx as nx
from scipy import ndimage
from skimage.morphology import skeletonize

def n_paths(g, wide):
    NX, NY = g.shape; t = np.concatenate([g.astype(bool)] * 3, axis=1)
    sk = skeletonize(t); 
    if wide: sk &= ndimage.distance_transform_edt(t) >= 2.0
    sk = sk[:, NY:2 * NY]
    G = nx.DiGraph(); pts = [tuple(p) for p in np.argwhere(sk)]; S = set(pts)
    for (x, y) in pts:
        G.add_edge(("i", x, y), ("o", x, y), capacity=1)
        if x < 8: G.add_edge("S", ("i", x, y), capacity=1)
        if x > NX - 9: G.add_edge(("o", x, y), "T", capacity=1)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                q = (x + dx, (y + dy) % NY)
                if (dx or dy) and q in S: G.add_edge(("o", x, y), ("i",) + q, capacity=1)
    if "S" not in G or "T" not in G: return 0
    return int(nx.maximum_flow_value(G, "S", "T"))

if __name__ == "__main__":
    lib = np.load(sys.argv[1]); out = {}
    for k in lib.files:
        out[k] = {"independent_paths": n_paths(lib[k], False), "independent_paths_4cells_wide": n_paths(lib[k], True)}
        print(k, out[k], flush=True)
    if len(sys.argv) > 2:
        rows = json.load(open(sys.argv[2]))
        for r in rows: r.update(out[r["key"]])
        json.dump(rows, open(sys.argv[2], "w"), indent=1)
