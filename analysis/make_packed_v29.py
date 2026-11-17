#!/usr/bin/env python3
"""v29b grain-based geometries: many separate grains, pore bodies joined by throats, no dead-end channels.
usage: python make_packed_v29.py OUT_DIR
1 = pore, 0 = solid, [x, y] 300x150, flow along x, periodic in y.
Method: (1) dense random packing of non-overlapping grains (discs, or ellipses built from rigid chains of discs) with a
minimum gap g between any two grains; (2) the pore space is split into pore bodies and throats (one throat per pair of
neighbouring grains); (3) throats are closed at random by a contact bridge (cement at the grain contact) until the target
porosity is reached, under the rules: the pore network stays connected inlet->outlet, and every pore body keeps >= 2 open
throats (no dead ends); (4) pore that lost its connection is filled."""
import sys, os, json
import numpy as np
import networkx as nx_
from scipy import ndimage

NX, NY = 300, 150

# ---------------------------------------------------------------- packing
def subdiscs(a, b, m):
    """inscribed discs along the major axis of an ellipse (a >= b): centres (local x) and radii"""
    if a - b < 1e-9: return np.array([0.0]), np.array([b])
    xm = (a * a - b * b) / a
    xs = np.linspace(-xm, xm, m)
    return xs, b * np.sqrt(np.maximum(1.0 - xs ** 2 / (a * a - b * b), 0.0)) if m > 1 else (np.array([0.0]), np.array([b]))

def _geom(a, b, m):
    n = len(a); loc = np.zeros((n, m)); rad = np.zeros((n, m))
    for i in range(n):
        xs, rs = subdiscs(a[i], b[i], m); loc[i] = xs; rad[i] = rs
    return loc, rad

def _relax(cx, cy, th, a, loc, rad, s, gapm, iters, tol, min_it=0):
    n, mm = loc.shape; owner = np.repeat(np.arange(n), mm); idx = np.arange(0, n * mm, mm)
    gm = gapm[owner][:, owner] if np.ndim(gapm) else gapm
    for it in range(iters):
        c, sn = np.cos(th), np.sin(th)
        px = (cx[:, None] + s * loc * c[:, None]).ravel(); py = (cy[:, None] + s * loc * sn[:, None]).ravel()
        R = (s * rad).ravel()
        dx = px[:, None] - px[None, :]; dy = py[:, None] - py[None, :]; dy = (dy + NY / 2.0) % NY - NY / 2.0
        d = np.sqrt(dx * dx + dy * dy) + 1e-12
        raw = R[:, None] + R[None, :] + gm - d
        raw[owner[:, None] == owner[None, :]] = 0.0; ov = np.maximum(raw, 0.0)
        if ov.max() < tol and it >= min_it: return cx, cy, th, float(ov.max())
        f = ov
        if np.ndim(gm) and it < min_it:                   # contact pairs (gap 0) attract each other (first min_it sweeps of a growth step)
            f = ov + (0.15 / mm) * np.where((gm == 0.0) & (raw < 0.0) & (raw > -8.0), raw, 0.0)
        fx = (f * dx / d).sum(1) * 0.25; fy = (f * dy / d).sum(1) * 0.25
        Fx = np.add.reduceat(fx, idx); Fy = np.add.reduceat(fy, idx)
        lx = (s * loc * c[:, None]).ravel(); ly = (s * loc * sn[:, None]).ravel()
        tq = np.add.reduceat(lx * fy - ly * fx, idx)
        cx = np.clip(cx + Fx, s * a + 2.0, NX - s * a - 2.0); cy = (cy + Fy) % NY; th = th + 0.5 * tq / (a * a)   # 2-cell open strip at inlet / outlet
    return cx, cy, th, float(ov.max())

def pack(n, rmin, rmax, aspect, gap, seed, m=7):
    """random start, grow from 35 % to full size with a uniform gap"""
    rng = np.random.default_rng(seed)
    r = rng.uniform(rmin, rmax, n); k = rng.uniform(aspect[0], aspect[1], n)
    a = r * np.sqrt(k); b = r / np.sqrt(k); th = rng.uniform(0, np.pi, n) if aspect[1] > 1 else np.zeros(n)
    cx = rng.uniform(0, NX, n); cy = rng.uniform(0, NY, n)
    loc, rad = _geom(a, b, m if aspect[1] > 1 else 1)
    for s in np.linspace(0.35, 1.0, 66):
        cx, cy, th, ov = _relax(cx, cy, th, a, loc, rad, s, gap, 60, 0.02)
    cx, cy, th, ov = _relax(cx, cy, th, a, loc, rad, 1.0, gap, 3000, 0.02)
    return dict(cx=cx, cy=cy, th=th, a=a, b=b, loc=loc, rad=rad), ov

def jam(st, gapm, step=1.004, iters=6000, tol=0.05, smax=2.0, s0=0.75):
    """grow all grains together (pair-specific gaps) until the packing jams; returns the last overlap-free state"""
    cx, cy, th = st["cx"].copy(), st["cy"].copy(), st["th"].copy(); s = s0; best = (cx, cy, th, s)
    cx, cy, th, ov = _relax(cx, cy, th, st["a"], st["loc"], st["rad"], s, gapm, 3000, tol)
    if ov >= tol: raise RuntimeError("initial state with pair gaps cannot be relaxed")
    while s < smax:
        best = (cx.copy(), cy.copy(), th.copy(), s)
        s2 = s * step
        cx2, cy2, th2, ov = _relax(cx, cy, th, st["a"], st["loc"], st["rad"], s2, gapm, iters, tol, min_it=40)
        if ov >= tol: break
        cx, cy, th, s = cx2, cy2, th2, s2
    cx, cy, th, s = best
    return dict(st, cx=cx, cy=cy, th=th, a=st["a"] * s, b=st["b"] * s, loc=st["loc"] * s, rad=st["rad"] * s), s

def grains_of(st):
    return [(st["cx"][i], st["cy"][i], st["a"][i], st["b"][i], st["th"][i]) for i in range(len(st["a"]))]

def raster(grains):
    ii = np.arange(NX)[:, None] + 0.5; jj = np.arange(NY)[None, :] + 0.5
    lab = np.zeros((NX, NY), dtype=np.int32)
    for gi, (cx, cy, a, b, th) in enumerate(grains, 1):
        dx = ii - cx; dy = (jj - cy + NY / 2.0) % NY - NY / 2.0
        c, s = np.cos(th), np.sin(th); xr = dx * c + dy * s; yr = -dx * s + dy * c
        lab[(xr / a) ** 2 + (yr / b) ** 2 <= 1.0] = gi
    return lab

# ---------------------------------------------------------------- checks (same metric as check_geometries_v28.py)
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

def plabel(mask):
    """connected components with periodic y"""
    lab, n = ndimage.label(mask)
    par = list(range(n + 1))
    def f(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for x in range(NX):
        a_, b_ = lab[x, 0], lab[x, -1]
        if a_ and b_: par[f(a_)] = f(b_)
    m = np.array([f(i) for i in range(n + 1)]); return m[lab]

def wide_path(pore, half=2.0):
    """True if an inlet->outlet path exists whose throat metric is >= 2*half (same metric as narrowest())"""
    t = np.concatenate([pore] * 3, axis=1); m = ndimage.distance_transform_edt(t) >= half; lab, _ = ndimage.label(m)
    return len((set(lab[0][m[0]]) & set(lab[-1][m[-1]])) - {0}) > 0

def keep_connected(pore):
    lab = plabel(pore); keep = (set(lab[0][pore[0]]) & set(lab[-1][pore[-1]])) - {0}
    return np.isin(lab, list(keep))

# ---------------------------------------------------------------- throat closing
def close_throats(lab, phi_target, seed, gmax=11.0, beta_node=1.5, beta_fill=5.0, allow_nodes=True, max_close=None, gclose=7.0, check_metric=True, force=(), sparse=False):
    rng = np.random.default_rng(seed); n = int(lab.max()); pore = lab == 0
    D = np.empty((n, NX, NY))
    for gi in range(1, n + 1):
        t = np.concatenate([lab != gi] * 3, axis=1)
        D[gi - 1] = ndimage.distance_transform_edt(t)[:, NY:2 * NY]
    o = np.argsort(D, axis=0)[:2]; i1, i2 = np.minimum(o[0], o[1]), np.maximum(o[0], o[1])
    s = np.take_along_axis(D, o, 0).sum(0); pid = i1 * n + i2
    thro = {}
    for p in np.unique(pid[pore]):
        m = pore & (pid == p); gp = s[m].min()
        if gp <= gmax: thro[p] = (m, gp)
    nodecut = np.zeros_like(pore)
    for p, (m, gp) in thro.items(): nodecut |= m & (s <= gp + beta_node)
    bodies = plabel(pore & ~nodecut)
    G = nx_.Graph(); G.add_nodes_from(["IN", "OUT"])
    for bl in np.unique(bodies[bodies > 0]): G.add_node(("b", int(bl)))
    for bl in np.unique(bodies[0][bodies[0] > 0]): G.add_edge("IN", ("b", int(bl)))
    for bl in np.unique(bodies[-1][bodies[-1] > 0]): G.add_edge("OUT", ("b", int(bl)))
    st = np.ones((3, 3), bool); fill = {}; gapd = {}
    for p, (m, gp) in thro.items():
        reg = m & (s <= gp + beta_node)
        dil = ndimage.binary_dilation(np.concatenate([reg] * 3, axis=1), structure=st)
        dil = dil[:, :NY] | dil[:, NY:2 * NY] | dil[:, 2 * NY:]
        tb = np.unique(bodies[dil & (bodies > 0)]); tn = ("t", int(p)); G.add_node(tn)
        for bl in tb: G.add_edge(tn, ("b", int(bl)))
        if reg[0].any(): G.add_edge(tn, "IN")
        if reg[-1].any(): G.add_edge(tn, "OUT")
        fill[tn] = m & (s <= gp + beta_fill); gapd[tn] = gp
    closed = np.zeros_like(pore)
    def current():
        return keep_connected(pore & ~closed)
    def ok_after(H):
        live = [v for v in H if H.degree(v) > 0 or v in ("IN", "OUT")]
        Hs = H.subgraph(live)
        if not nx_.is_connected(Hs): return False
        return all(Hs.degree(v) >= 2 for v in Hs if isinstance(v, tuple))
    def remove(tns):
        nonlocal closed
        for tn in tns: closed |= fill[tn]; G.remove_node(tn)
    n_forced = 0
    for (i, j) in force:                                  # designated grain contacts: seal the residual gap with a thin neck
        tn = ("t", int(min(i, j) * n + max(i, j)))
        if tn in G and tn in fill and gapd[tn] <= 6.0:
            trial = closed | fill[tn]
            if keep_connected(pore & ~trial).sum():
                closed = trial; G.remove_node(tn); n_forced += 1
    if check_metric:                                      # seal slits narrower than the 4-cell throat metric (EDT opening, half-width 2)
        p = pore & ~closed; t = np.concatenate([p] * 3, axis=1)
        core = ndimage.distance_transform_edt(t) >= 2.0
        opened = (ndimage.distance_transform_edt(~core) < 2.0) & t
        closed |= (p & ~opened[:, NY:2 * NY])
        for tn in [v for v in G if isinstance(v, tuple) and v[0] == "t"]:
            reg = fill[tn]
            if reg.sum() == 0 or (reg & closed).sum() >= 0.5 * reg.sum(): G.remove_node(tn)
    # prune dead ends first
    changed = True
    while changed:
        changed = False
        for v in list(G.nodes):
            if v in G and isinstance(v, tuple) and G.degree(v) <= 1:
                if v[0] == "t":
                    before = current(); trial = closed | fill[v]; after = keep_connected(pore & ~trial)
                    if after.sum() and int(before.sum()) - int(after.sum()) - int((before & fill[v]).sum()) <= 25: closed = trial
                G.remove_node(v); changed = True
    n_edge = n_node = 0; pairs = []
    for stage in (("edge", "node") if allow_nodes else ("edge",)):
        cand = [v for v in G if isinstance(v, tuple) and v[0] == ("t" if stage == "edge" else "b")]
        rng.shuffle(cand)
        for v in cand:
            if current().mean() <= phi_target: break
            if max_close is not None and n_edge >= max_close: break
            if v not in G: continue
            if stage == "edge" and gapd[v] > gclose: continue
            tns = [v] if stage == "edge" else [u for u in G[v] if isinstance(u, tuple)]
            H = G.copy(); H.remove_nodes_from(tns)
            if stage == "node": H.remove_node(v)
            for u in [u for u in H if isinstance(u, tuple) and H.degree(u) == 0]: H.remove_node(u)
            if ok_after(H):
                trial = closed.copy()
                for tn in tns: trial |= fill[tn]
                before = current(); after = keep_connected(pore & ~trial)          # raster check: nothing else may be cut off
                lost = int(before.sum()) - int(after.sum()) - int((before & trial).sum())
                if after.sum() == 0 or lost > (25 if stage == "edge" else 400): continue
                if check_metric and not wide_path(after): continue
                remove(tns)
                if stage == "node": G.remove_node(v); n_node += 1; pairs += [divmod(u[1], n) for u in tns]
                else: n_edge += 1; pairs.append(divmod(v[1], n))
                for u in [u for u in G if isinstance(u, tuple) and G.degree(u) == 0]: G.remove_node(u)
    n_sparse = 0
    if sparse and current().mean() > phi_target:          # thin the network: drop a throat, then the dead-end branch it leaves
        cand = [v for v in G if isinstance(v, tuple) and v[0] == "t" and gapd[v] <= 9.0]; rng.shuffle(cand)
        for v in cand:
            if current().mean() <= phi_target: break
            if v not in G: continue
            H = G.copy(); H.remove_node(v); gone = [v]; ch = True
            while ch:
                ch = False
                for u in list(H.nodes):
                    if isinstance(u, tuple) and H.degree(u) <= 1:
                        if u[0] == "t": gone.append(u)
                        H.remove_node(u); ch = True
            if not nx_.has_path(H, "IN", "OUT") or any(gapd[u] > 9.0 for u in gone): continue
            trial = closed.copy()
            for u in gone: trial |= fill[u]
            after = keep_connected(pore & ~trial)
            if after.sum() == 0 or after.mean() < phi_target - 0.008 or (check_metric and not wide_path(after)): continue
            closed = trial; G.remove_nodes_from([u for u in list(G.nodes) if u not in H]); n_sparse += 1
    p = current()
    sl, ns = ndimage.label(~np.concatenate([p] * 3, axis=1))                    # remove solid specks that are not part of a grain
    sizes = ndimage.sum(np.ones_like(sl), sl, index=np.arange(1, ns + 1)) if ns else []
    small = np.isin(sl, 1 + np.flatnonzero(np.asarray(sizes) < 40))[:, NY:2 * NY]
    g = (p | small).astype(np.uint8)
    return g, {"throats_total": len(thro), "throats_closed": n_edge, "pore_bodies_removed": n_node, "contact_necks": n_forced, "branches_removed": n_sparse}, pairs

def rim_cement(g, phi_target, chan=2.25, prune_iter=12):
    """uniform overgrowth of all grains by t cells (rim cement), found by bisection to reach phi_target; the pore skeleton
    is kept open (half-width chan) so that no throat is closed. Periodic in y."""
    from skimage.morphology import skeletonize
    pore = np.concatenate([g.astype(bool)] * 3, axis=1)
    D = ndimage.distance_transform_edt(pore); sk = skeletonize(pore); k = np.ones((3, 3), int)
    for _ in range(prune_iter):
        nb = ndimage.convolve(sk.astype(int), k, mode="constant") - sk
        end = sk & (nb <= 1); end[:3, :] = False; end[-3:, :] = False; end[:, :2] = False; end[:, -2:] = False
        if not end.any(): break
        sk &= ~end
    prot = (ndimage.distance_transform_edt(~sk) <= chan) & pore
    def make(t): return keep_connected(((D > t) | prot)[:, NY:2 * NY])
    lo, hi = 0.0, 6.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if make(mid).mean() > phi_target: lo = mid
        else: hi = mid
    return make(lo).astype(np.uint8), lo

def build(name, n, rmin, rmax, aspect, gap_open, phi, close_frac, seed, rounds=1, fuse=True):
    """pack -> [choose throats to turn into grain contacts (network rules) -> re-pack to the jammed state: contact pairs
    touch, every other pair keeps gap_open] x rounds -> thin contact necks -> final trim to the target porosity"""
    st, ov = pack(n, rmin, rmax, aspect, 2.5, seed)
    gapm = np.full((n, n), float(gap_open)); ncont = 0; sc = 1.0; allp = []
    for rd in range(rounds):
        lab = raster(grains_of(st))
        if rd > 0 and (lab == 0).mean() <= phi + 0.02: break
        _, i0, _ = close_throats(lab, 0.0, seed + 1, allow_nodes=False, max_close=0, check_metric=False)
        _, _, pairs = close_throats(lab, 0.0, seed + 10 + rd, allow_nodes=False, gclose=99.0, check_metric=False,
                                    max_close=max(1, int(close_frac * i0["throats_total"])))
        for (i, j) in pairs: gapm[i, j] = gapm[j, i] = 0.0
        ncont += len(pairs); allp += pairs
        st, s1 = jam(st, gapm, s0=0.75 if rd == 0 else 0.92); sc *= s1
    lab = raster(grains_of(st)); base = float((lab == 0).mean())
    if not keep_connected(lab == 0).any(): raise RuntimeError(f"{name}: jammed packing does not percolate")
    g, info, _ = close_throats(lab, phi, seed + 2, beta_fill=2.0, force=allp, sparse=fuse); info["_p"] = float(g.mean())
    t_rim = 0.0
    if fuse and g.mean() > phi + 0.004: g, t_rim = rim_cement(g, phi)
    info.update({"rim_cement_cells": round(t_rim, 2), "porosity_before_rim": round(float(info.get("_p", 0)), 4), "key": name, "grains": n, "grain_r_cells": [round(rmin * sc, 2), round(rmax * sc, 2)], "aspect": list(aspect),
                 "open_gap_cells": gap_open, "seed": seed, "contacts_requested": ncont, "jam_scale": round(sc, 3),
                 "porosity_before_trim": round(base, 4), "porosity": round(float(g.mean()), 4),
                 "percolates": bool(percolates(g)), "throat_metric_cells": round(narrowest(g), 2)})
    info.pop("_p"); return g, info

CASES = {   # name: (n grains, r_min, r_max, aspect range, open gap, target porosity, fraction of throats closed, seed)
    "circular__phi40":   (64, 8.0, 12.5, (1.0, 1.0), 5.0, 0.40, 0.12, 11),
    "circular__phi24":   (64, 8.0, 12.5, (1.0, 1.0), 5.0, 0.24, 0.60, 21),
    "elliptical__phi24": (56, 8.0, 12.0, (1.8, 3.0), 5.5, 0.24, 0.60, 31),
}
if __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True); only = sys.argv[2:] or list(CASES)
    fuse = os.environ.get("V29_FUSE", "1") == "1"      # 0: keep every grain separate (stops at the porosity the rules allow)
    for name in only:
        g, info = build(name, *CASES[name], fuse=fuse); info["fuse"] = fuse; print(info)
        np.save(os.path.join(out, name + ".npy"), g); json.dump(info, open(os.path.join(out, name + ".json"), "w"), indent=1)
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 4.2)); plt.imshow(g.T, cmap="gray", origin="lower", interpolation="nearest")
        plt.title(f"{name} phi={info['porosity']} throat={info['throat_metric_cells']}"); plt.tight_layout()
        plt.savefig(os.path.join(out, name + ".png"), dpi=110); plt.close()
