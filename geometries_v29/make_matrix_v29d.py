#!/usr/bin/env python3
"""v29d: framework grains + matrix grains.
usage: python make_matrix_v29d.py OUT_DIR [case ...]
1 = pore, 0 = solid, [x, y] 300x150, flow along x, periodic in y.
Framework: separate grains (circles: jammed random packing with a gap of GAP cells between every pair; ellipses: the
approved v29b 'option A' geometry). Matrix: small grains (radius MATRIX_R cells) attached to the framework (contact
overlap 0.3-1 cell) inside the pore bodies, added one by one at random positions until the target porosity is reached.
A matrix grain is accepted only if
  (a) no pore cell is cut off from the inlet->outlet pore space, and
  (b) it does not create or narrow a passage below 4 cells: a 'passage' is any part of the pore space that is not covered
      by a 4-cell-wide opening AND connects two wide regions (or one wide region at two places). Corners at grain contacts
      that lead nowhere (cusps) are allowed, as in every earlier geometry."""
import sys, os, json
import numpy as np
from scipy import ndimage
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_packed_v29 as P
import make_grains_v29c as C
from check_flow_paths_v29 import n_paths

NX, NY = P.NX, P.NY
ST8 = np.ones((3, 3), bool)

def tile(a): return np.concatenate([a, a, a], axis=1)

def opened_mask(t):
    core = ndimage.distance_transform_edt(t) >= 2.0
    return (ndimage.distance_transform_edt(~core) < 2.0) & t

def passage_cells(pore):
    """pore cells in passages narrower than 4 cells (see module doc); periodic in y."""
    t = tile(pore); op = opened_mask(t); nar = t & ~op
    nl, nn = ndimage.label(nar, structure=ST8)
    if nn == 0: return np.zeros_like(pore)
    wl, _ = ndimage.label(op, structure=ST8)
    bad = np.zeros(nn + 1, bool)
    for k, sl in enumerate(ndimage.find_objects(nl), 1):
        sl2 = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in sl)
        comp = nl[sl2] == k
        ring = ndimage.binary_dilation(comp, structure=ST8) & ~comp
        w = wl[sl2][ring]; w = w[w > 0]
        if len(np.unique(w)) >= 2: bad[k] = True; continue
        if len(w):
            patches = ndimage.label(ring & (wl[sl2] > 0), structure=ST8)[1]
            if patches >= 2: bad[k] = True
        # a narrow component touching the inlet or outlet face and a wide region is also a passage
        if (sl[0].start == 0 or sl[0].stop == NX) and len(w): bad[k] = True
    return bad[nl][:, NY:2 * NY]

def core_ok(pore):
    """the 4-cell-wide part of the pore space (cells >= 2 cells from every solid) must be ONE connected region that touches
    the inlet and the outlet: then every pore body is reached through passages at least 4 cells wide."""
    t = tile(pore); core = ndimage.distance_transform_edt(t) >= 2.0
    lab, _ = ndimage.label(core)                       # 4-connectivity: same rule as the throat metric (no diagonal shortcuts)
    mid = np.unique(lab[:, NY:2 * NY][core[:, NY:2 * NY]])
    if len(mid) != 1: return False
    return bool((lab[0] == mid[0]).any() and (lab[-1] == mid[0]).any())

def local_passages(pore, x, y, w):
    """passage cells (as in passage_cells) inside a window of half-width w around (x, y); conservative at the window edge"""
    xs = np.arange(max(int(x) - w, 0), min(int(x) + w, NX)); ys = np.arange(int(y) - w, int(y) + w) % NY
    sub = pore[np.ix_(xs, ys)]
    op = opened_mask(sub); nar = sub & ~op
    nl, nn = ndimage.label(nar, structure=ST8); bad = 0
    for k, sl in enumerate(ndimage.find_objects(nl), 1):
        sl2 = tuple(slice(max(q.start - 1, 0), q.stop + 1) for q in sl)
        comp = nl[sl2] == k
        ring = ndimage.binary_dilation(comp, structure=ST8) & ~comp & op[sl2]
        if ndimage.label(ring, structure=ST8)[1] >= 2: bad += int(comp.sum())
    return bad

def disc_mask(cx, cy, r):
    ii = np.arange(NX)[:, None] + 0.5; jj = np.arange(NY)[None, :] + 0.5
    dy = (jj - cy + NY / 2.0) % NY - NY / 2.0
    return (ii - cx) ** 2 + dy ** 2 <= r * r

def add_matrix(pore, phi, rmin, rmax, seed, max_try=20000, log=None, min_paths=0):
    rng = np.random.default_rng(seed); pore = pore.copy(); n_add = 0; tries = 0
    if not core_ok(pore): raise RuntimeError("framework: the 4-cell-wide pore space is not one connected inlet->outlet region")
    if min_paths and n_paths(pore, True) < min_paths: raise RuntimeError(f"framework has fewer than {min_paths} independent flow paths")
    while pore.mean() > phi and tries < max_try:
        tries += 1
        r = rng.uniform(rmin, rmax)
        D = ndimage.distance_transform_edt(tile(pore))[:, NY:2 * NY]
        cand = np.argwhere(pore & (D >= r - 1.0) & (D <= r - 0.3))
        cand = cand[(cand[:, 0] > r + 2) & (cand[:, 0] < NX - r - 3)]          # keep the inlet / outlet faces free
        if len(cand) == 0: continue
        x, y = cand[rng.integers(len(cand))] + 0.5
        m = disc_mask(x, y, r) & pore
        trial = pore & ~m
        kept = P.keep_connected(trial)
        if int(trial.sum()) - int(kept.sum()) > 0: continue                      # (a) nothing may be cut off
        if not core_ok(trial): continue                                          # (b1) every pore body still reached through >= 4 cells
        w = int(r) + 16
        if local_passages(trial, x, y, w) > local_passages(pore, x, y, w): continue   # (b2) no new narrow slit/shortcut
        if min_paths and n_paths(trial, True) < min_paths: continue                 # (c) keep >= min_paths independent inlet->outlet paths
        pore = trial; n_add += 1
        if log and n_add % 50 == 0: print(f"  matrix grains {n_add}, porosity {pore.mean():.4f}, tries {tries}", flush=True)
    return pore, n_add, tries

def framework_circles(n, rmin, rmax, seed):
    st, _ = P.pack(n, rmin, rmax, (1.0, 1.0), C.GAP, seed)
    st, s = C.grow(st, np.zeros((n, n), bool), 0.6, step=1.002)
    lab = P.raster(P.grains_of(st)); pore = P.keep_connected(lab == 0)
    return pore, {"framework_grains": n, "framework_r_cells": [round(rmin * s, 2), round(rmax * s, 2)], "framework_gap_cells": C.GAP}

def finish(name, pore, phi, mr, seed, fw_info):
    pore, n_add, tries = add_matrix(pore, phi, mr[0], mr[1], seed, log=True)
    g = pore.astype(np.uint8)
    info = dict(fw_info, key=name, target_porosity=phi, matrix_grains=n_add, matrix_r_cells=list(mr), matrix_tries=tries,
                porosity=round(float(g.mean()), 4), percolates=bool(P.percolates(g)), throat_metric_cells=round(P.narrowest(g), 2),
                passage_cells_below_4=int(passage_cells(pore).sum()), isolated_pore_cells=int(pore.sum() - P.keep_connected(pore).sum()))
    return g, info

if __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True); which = sys.argv[2:] or ["circular__phi40", "circular__phi24", "elliptical__phi24"]
    fw_c = None
    for name in which:
        if name.startswith("circular"):
            if fw_c is None: fw_c = framework_circles(64, 8.0, 13.0, 21); print("framework porosity", round(fw_c[0].mean(), 4), fw_c[1], flush=True)
            pore0, fwi = fw_c
            phi = 0.40 if name.endswith("40") else 0.235
        else:
            ell = os.environ.get("V29_ELL_FRAMEWORK", os.path.join(os.path.dirname(__file__), "..", "geometries_v29", "candidates_v29b", "elliptical__phi24_optionA.npy"))
            pore0 = np.load(ell).astype(bool); fwi = {"framework": "v29b elliptical option A (approved)", "framework_porosity": round(float(pore0.mean()), 4)}
            phi = 0.235
        g, info = finish(name, pore0, phi, (3.0, 5.0), 7 + len(name), fwi); print(info, flush=True)
        np.save(os.path.join(out, name + ".npy"), g); json.dump(info, open(os.path.join(out, name + ".json"), "w"), indent=1)
