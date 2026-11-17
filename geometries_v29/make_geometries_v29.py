#!/usr/bin/env python3
"""v29 geometry set: 3 shapes (stag_circle, circular, elliptical) x 2 porosities (~0.24, ~0.40).
usage: python make_geometries_v29.py  SRC_DIR(with geometry_library_v27.npz)  OUT_DIR
1 = pore, 0 = solid, array [x, y] 300x150, flow along x, y periodic (random shapes have solid rows y=0, y=ny-1).
  stag_circle : equal discs on a staggered lattice (deterministic).
  circular / elliptical, phi40 : the approved v27 library 'low_quality' geometry, unchanged.
  circular / elliptical, phi24 : the same geometry after uniform grain overgrowth (cementation) by t cells;
        the pore skeleton (medial axis, spurs pruned) is kept open as narrow channels so that no throat closes."""
import sys, os, json
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize, disk

NX, NY = 300, 150

def staggered(r, gaps, ncol):
    n = len(gaps); sx = NX / ncol
    assert abs(sum(gaps) + n * 2 * r - NY) < 1e-9
    yc = []; y = gaps[-1] / 2.0 + r
    for j in range(n):
        yc.append(y); y += 2 * r + gaps[j]
    yc = np.array(yc); mid = (yc + np.roll(yc, -1)) / 2.0; mid[-1] = (yc[-1] + yc[0] + NY) / 2.0
    g = np.ones((NX, NY), dtype=np.uint8)
    ii = np.arange(NX)[:, None] + 0.5; jj = np.arange(NY)[None, :] + 0.5
    for k in range(ncol):
        xc = sx * k + sx / 2.0
        for c in (yc if k % 2 == 0 else mid):
            dy = (jj - c + NY / 2.0) % NY - NY / 2.0
            g[((ii - xc) ** 2 + dy ** 2) <= r * r] = 0
    return g

def percolates(g):
    t = np.concatenate([g, g, g], axis=1); lab, _ = ndimage.label(t)
    return len(set(lab[0][t[0] == 1]) & set(lab[-1][t[-1] == 1])) > 0

def narrowest(g):   # same metric as check_geometries_v28.py
    t = np.concatenate([g, g, g], axis=1); edt = ndimage.distance_transform_edt(t); lo, hi = 0.0, float(edt.max())
    for _ in range(30):
        mid = 0.5 * (lo + hi); m = (edt >= mid).astype(int); lab, _ = ndimage.label(m)
        if len(set(lab[0][m[0] == 1]) & set(lab[-1][m[-1] == 1])) > 0: lo = mid
        else: hi = mid
    return 2 * lo

def connected_fraction(g):
    lab, _ = ndimage.label(g); keep = set(lab[0][g[0] == 1]) & set(lab[-1][g[-1] == 1])
    return float(np.isin(lab, list(keep)).sum()) / max(1, int(g.sum()))

def prune(sk, n_iter):
    sk = sk.copy(); k = np.ones((3, 3), int)
    for _ in range(n_iter):
        nb = ndimage.convolve(sk.astype(int), k, mode="constant") - sk
        end = sk & (nb <= 1); end[:3, :] = False; end[-3:, :] = False     # keep the inlet / outlet ends
        if not end.any(): break
        sk &= ~end
    return sk

def cement(g0, phi_target, prune_iter=25, chan_r=2.5):
    pore = g0.astype(bool)
    D = ndimage.distance_transform_edt(pore)
    sk = prune(skeletonize(pore), prune_iter)
    prot = (ndimage.distance_transform_edt(~sk) <= chan_r) & pore
    def build(t):
        p = (D > t) | prot
        lab, _ = ndimage.label(p); keep = set(lab[0][p[0]]) & set(lab[-1][p[-1]]); keep.discard(0)
        return np.isin(lab, list(keep))
    lo, hi = 0.0, float(D.max())
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if build(mid).mean() > phi_target: lo = mid
        else: hi = mid
    return build(lo).astype(np.uint8), lo

if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
    lib = np.load(os.path.join(src, "geometry_library_v27.npz"))
    G = {}; info = {}
    G["stag_circle__phi40"] = staggered(16.4, [4.0, 4.4, 5.0, 5.4], 8)
    G["stag_circle__phi24"] = staggered(22.75, [4.5, 4.5, 4.5], 7)
    for sh in ("circular", "elliptical"):
        g0 = lib[f"{sh}__low_quality"].astype(np.uint8)
        G[f"{sh}__phi40"] = g0
        for cr in (2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5):      # narrowest protected channel that still gives throat metric >= 4
            g, t = cement(g0, 0.24, chan_r=cr)
            if narrowest(g) >= 3.99: break
        G[f"{sh}__phi24"] = g
        info[f"{sh}__phi24"] = {"overgrowth_cells": round(t, 3), "protected_channel_halfwidth_cells": cr}
    rows = []
    for k, g in G.items():
        r = {"key": k, "porosity": round(float(g.mean()), 4), "percolates": bool(percolates(g)),
             "throat_metric_cells": round(narrowest(g), 2), "connected_pore_fraction": round(connected_fraction(g), 4)}
        r.update(info.get(k, {})); rows.append(r); print(r)
    np.savez_compressed(os.path.join(out, "geometry_library_v29.npz"), **G)
    json.dump(rows, open(os.path.join(out, "geometry_table_v29.json"), "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 2, figsize=(13, 10.5))
    for i, sh in enumerate(("stag_circle", "circular", "elliptical")):
        for j, ph in enumerate(("phi24", "phi40")):
            k = f"{sh}__{ph}"; r = [x for x in rows if x["key"] == k][0]
            ax[i, j].imshow(G[k].T, cmap="gray", origin="lower", interpolation="nearest")
            ax[i, j].set_title(f"{sh} | porosity {r['porosity']:.3f} | throat metric {r['throat_metric_cells']:.1f} cells", fontsize=11)
            ax[i, j].set_xlabel("x (cells), flow ->"); ax[i, j].set_ylabel("y (cells)")
    fig.suptitle("v29 geometries (black = grain, white = pore; 1 cell = 1.5 um)", fontsize=13)
    fig.tight_layout(); fig.savefig(os.path.join(out, "geometries_v29.png"), dpi=130)
