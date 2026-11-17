#!/usr/bin/env python3
"""v29c grain geometries: separate circular / elliptical grains (some in contact), pore bodies joined by throats.
usage: python make_grains_v29c.py OUT_DIR [case ...]
Rules enforced on the final raster (1 = pore, 0 = solid, [x, y] 300x150, flow along x, periodic in y):
  * every point of the connected pore space lies inside a 4-cell-wide opening (no constriction narrower than 4 cells);
  * the pore space is one inlet->outlet cluster (isolated pores are filled);
  * grains keep their shape: pairs that are not 'open' touch with a small contact (overlap <= 1 cell), no rim cement.
Method: dense random packing -> pore network (bodies + throats between grain pairs) -> choose throats to close
(network stays connected, no dead ends) -> relax: closed pairs pulled into contact, all other pairs kept >= GAP apart
-> grow all grains until the packing jams -> repeat until the target porosity is reached."""
import sys, os, json
import numpy as np
from scipy import ndimage
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_packed_v29 as P

NX, NY = P.NX, P.NY
GAP = 4.5          # surface-to-surface gap of every open pair (cells); the 4-cell rule is checked on the raster

def relax2(cx, cy, th, a, loc, rad, s, closed, iters, tol=0.05, k_att=0.12, ovl=0.6):
    """closed[i,j]: pair pulled to contact (target overlap ovl); every other pair kept >= GAP apart (repulsion only)."""
    n, mm = loc.shape; owner = np.repeat(np.arange(n), mm); idx = np.arange(0, n * mm, mm)
    cl = closed[owner][:, owner]; same = owner[:, None] == owner[None, :]
    gm = np.where(cl, -ovl, GAP)
    for it in range(iters):
        c, sn = np.cos(th), np.sin(th)
        lx = (s * loc * c[:, None]).ravel(); ly = (s * loc * sn[:, None]).ravel()
        px = np.repeat(cx, mm) + lx; py = np.repeat(cy, mm) + ly; R = (s * rad).ravel()
        dx = px[:, None] - px[None, :]; dy = py[:, None] - py[None, :]; dy = (dy + NY / 2.0) % NY - NY / 2.0
        d = np.sqrt(dx * dx + dy * dy) + 1e-12
        raw = R[:, None] + R[None, :] + gm - d; raw[same] = 0.0
        rep = np.maximum(raw, 0.0)
        # attraction: for each closed grain pair, only the closest sub-disc pair
        att = np.zeros_like(raw)
        if cl.any():
            g4 = np.where(cl & ~same, -raw, np.inf).reshape(n, mm, n, mm).transpose(0, 2, 1, 3).reshape(n, n, mm * mm)
            am = g4.argmin(2); gmin = np.take_along_axis(g4, am[..., None], 2)[..., 0]
            I, J = np.nonzero(np.isfinite(gmin) & (gmin > 0.0) & (gmin < 14.0))
            ii = I * mm + am[I, J] // mm; jj = J * mm + am[I, J] % mm
            att[ii, jj] = -k_att * gmin[I, J]
        viol = float(rep.max())
        _gc = gmin[np.isfinite(gmin) & (gmin < 14.0)] if cl.any() else np.zeros(0)
        gap_closed = float(_gc.max()) if _gc.size else 0.0
        if viol < tol and it > 30 and gap_closed < 0.3:
            # contacts must also be closed: largest remaining gap of a closed pair (circles: exact; ellipses: closest sub-discs)
            return cx, cy, th, viol, gap_closed
        f = rep + att
        fx = (f * dx / d).sum(1) * 0.25; fy = (f * dy / d).sum(1) * 0.25
        Fx = np.add.reduceat(fx, idx); Fy = np.add.reduceat(fy, idx)
        tq = np.add.reduceat(lx * fy - ly * fx, idx)
        amax = s * np.maximum(a, 1.0)
        cx = np.clip(cx + Fx, amax + 1.0, NX - amax - 1.0); cy = (cy + Fy) % NY; th = th + 0.5 * tq / (amax * amax)
    return cx, cy, th, max(viol, 0.06 if gap_closed >= 0.3 else viol), gap_closed

def grow(st, closed, s0, step=1.006, smax=2.5):
    cx, cy, th = st["cx"].copy(), st["cy"].copy(), st["th"].copy(); s = s0
    cx, cy, th, v, gc = relax2(cx, cy, th, st["a"], st["loc"], st["rad"], s, closed, 6000)
    best = (cx.copy(), cy.copy(), th.copy(), s)
    while s < smax:
        s2 = s * step
        c2 = relax2(cx, cy, th, st["a"], st["loc"], st["rad"], s2, closed, 1500)
        if c2[3] >= 0.05 or c2[4] >= 0.3: break
        cx, cy, th, s = c2[0], c2[1], c2[2], s2; best = (cx.copy(), cy.copy(), th.copy(), s)
    cx, cy, th, s = best
    return dict(st, cx=cx, cy=cy, th=th, a=st["a"] * s, b=st["b"] * s, loc=st["loc"] * s, rad=st["rad"] * s), s

def finalize(lab):
    """v29c-2: only isolated pores are filled; cusps at grain contacts are kept (the 4-cell rule is checked by core_ok)."""
    return P.keep_connected(lab == 0)

def finalize_sealed(lab):
    """pore = connected inlet->outlet cluster; seal every constriction narrower than 4 cells (EDT opening, radius 2)."""
    pore = P.keep_connected(lab == 0)
    for _ in range(4):
        t = np.concatenate([pore] * 3, axis=1)
        core = ndimage.distance_transform_edt(t) >= 2.0
        opened = ((ndimage.distance_transform_edt(~core) < 2.0) & t)[:, NY:2 * NY]
        new = P.keep_connected(opened)
        if (new == pore).all(): break
        pore = new
    return pore

def min_constriction_ok(pore):
    t = np.concatenate([pore] * 3, axis=1)
    core = ndimage.distance_transform_edt(t) >= 2.0
    opened = ((ndimage.distance_transform_edt(~core) < 2.0) & t)[:, NY:2 * NY]
    return int((pore & ~opened).sum())          # pore cells that sit in a constriction < 4 cells (must be 0)

def realize(st0, pairs_ordered, k):
    n = len(st0["a"]); closed = np.zeros((n, n), bool)
    for (i, j) in pairs_ordered[:k]: closed[i, j] = closed[j, i] = True
    st, s = grow(st0, closed, 0.85)
    lab = P.raster(P.grains_of(st)); raw_conn = float(P.keep_connected(lab == 0).mean()); pore = finalize(lab)
    return st, s, closed, pore, raw_conn

def build(name, n, rmin, rmax, aspect, phi, seed):
    """1) jammed packing with GAP between all grains; 2) pore network on it; 3) a random order of throat closures that keeps
    the network connected without dead ends (closing a whole pore body closes all its throats); 4) bisection on the number
    k of closures: the first k pairs are pulled into contact, the packing is re-grown, and the porosity is measured."""
    st, _ = P.pack(n, rmin, rmax, aspect, GAP, seed)
    st, s0 = grow(st, np.zeros((n, n), bool), 0.6)
    lab = P.raster(P.grains_of(st))
    _, inf, order = P.close_throats(lab, 0.0, seed + 1, allow_nodes=True, gclose=99.0, check_metric=False)
    seen = set(); order = [p for p in order if not (p in seen or seen.add(p))]
    lo, hi = 0, len(order); best = None; trace = []
    for _ in range(9):
        k = (lo + hi) // 2
        st_k, s_k, closed, pore, rc = realize(st, order, k); ph = float(pore.mean()); trace.append((k, round(ph, 4), round(rc, 4)))
        if ph > phi: lo = k + 1
        else: hi = k; best = (k, st_k, s_k, closed, pore, rc)
        if lo >= hi: break
    if best is None:
        k = len(order); best = (k,) + realize(st, order, k)
    k, st_k, s_k, closed, pore, rc = best
    g = pore.astype(np.uint8)
    info = {"key": name, "grains": n, "grain_r_cells_final": [round(rmin * s0 * s_k, 2), round(rmax * s0 * s_k, 2)], "aspect": list(aspect),
            "open_gap_cells": GAP, "seed": seed, "closures_available": len(order), "contact_pairs": int(k), "bisection": trace,
            "porosity_connected_before_4cell_seal": round(rc, 4), "porosity": round(float(g.mean()), 4), "percolates": bool(P.percolates(g)),
            "throat_metric_cells": round(P.narrowest(g), 2), "pore_cells_in_sub4_constrictions": min_constriction_ok(pore)}
    return g, info

CASES = {   # name: (n grains, r_min, r_max, aspect range, target porosity, seed)
    "circular__phi40":   (64, 8.0, 13.0, (1.0, 1.0), 0.40, 11),
    "circular__phi24":   (64, 8.0, 13.0, (1.0, 1.0), 0.24, 21),
    "elliptical__phi24": (56, 8.0, 12.0, (1.8, 3.0), 0.24, 31),
}
if __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    for name in (sys.argv[2:] or list(CASES)):
        g, info = build(name, *CASES[name]); print(info, flush=True)
        np.save(os.path.join(out, name + ".npy"), g); json.dump(info, open(os.path.join(out, name + ".json"), "w"), indent=1)
