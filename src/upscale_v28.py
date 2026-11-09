#!/usr/bin/env python3
"""
v28 two-scale model: from the pore-scale window (LBM-DEM, 450 um) to the real core (default 7 cm, 100+ pore volumes).

Step 1  (pore scale)   python upscale_v28.py tables  Results_A.csv [Results_B.csv ...] -o table_medium_low_quality_stag_circle.json
        Reads window results (any PVI, any particle loading) and extracts the CONSTITUTIVE LAWS of one window as functions of its
        own deposit state sigma (= deposited volume / window area, column Deposited_Volume_Fraction):
            fc(sigma)   fraction of the particulate flux arriving at the window that is captured in it (incremental, from the mass ledger)
            K(sigma)    K/K0 of the window          phi(sigma)  porosity ratio of the window
        No fitting constant is introduced: the tables are binned statistics of the LBM-DEM output (K made monotone).
Step 2  (core scale)   python upscale_v28.py core --table table_...json --oil medium --tau-prec 600 --pv 100 [--length 0.07] [--out core.csv]
        The core is a series of N = L / 450 um windows.  Plug flow at constant interstitial velocity (U_REAL), one step = one window
        residence time; the precipitable asphaltene is converted to particles with the same first-order kinetics (TAU_PREC_S) as in the
        window code; each window captures fc(sigma_i) of the particles that reach it and its K follows K(sigma_i).
        Core permeability = harmonic mean of the windows; FDI = 1-K/K0, PPR = 1-phi/phi0 (same definitions as the window code).
Step 3  (check)        python upscale_v28.py check --table ... --oil medium --window-csv Results_...csv
        Runs the core model with ONE window and compares it with the pore-scale run (implementation check, same inputs).

Honest limits (printed in every run):
  * the tables are valid only up to sigma_max of the window runs; beyond it the result is flagged EXTRAPOLATED (the fraction of windows
    outside the table is reported) -- create windows with a high particle load (LBM_FPRE_OVERRIDE) to extend the range (README);
  * every window is fed with the particle population of the window run (fresh primary particles), not with the size-selected survivors
    of the upstream windows;
  * 2D, alpha = 1, tau_prec are the same uncertainties as in the window runs.
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L_WINDOW_M = 450e-6          # 300 cells x 1.5 um
RHO_ASPH = 1150.0
DX = 1.5e-6
NXNY = 300 * 150


def pava_nonincreasing(y, w=None):
    """Pool-adjacent-violators: closest non-increasing sequence to y (least squares)."""
    y = np.asarray(y, float); n = len(y); w = np.ones(n) if w is None else np.asarray(w, float)
    v = list(-y); ww = list(w); cnt = [1] * n          # non-decreasing fit of -y
    i = 0
    vals, wts, cn = [], [], []
    for k in range(n):
        vals.append(-y[k]); wts.append(w[k]); cn.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            tv = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / (wts[-2] + wts[-1])
            tw = wts[-2] + wts[-1]; tc = cn[-2] + cn[-1]
            vals[-2:] = [tv]; wts[-2:] = [tw]; cn[-2:] = [tc]
    out = np.concatenate([[ -v] * c for v, c in zip(vals, cn)])
    return out


def build_tables(csvs, nbins=14, dpvi=0.25):
    import pandas as pd
    rows = []; min_per_pvi = []
    for f in csvs:
        d = pd.read_csv(f)
        # drop everything from the first row on where the deposit state collapses (numerical blow-up / invalid tail of a failed run)
        _cm = d.Deposited_Volume_Fraction.cummax()
        _bad = np.where((d.Deposited_Volume_Fraction < 0.8 * _cm) & (_cm > 0))[0]
        if len(_bad): d = d.iloc[:_bad[0]]; print(f"  note: {os.path.basename(f)}: rows from step {int(d.Step.iloc[-1])} on discarded (invalid tail)")
        d = d[d.PVI > 0.6].reset_index(drop=True)       # skip the filling transient of the window (no particle has crossed it yet)
        # intervals of at least dpvi window-pore-volumes
        idx = [0]
        for i in range(1, len(d)):
            if d.PVI[i] - d.PVI[idx[-1]] >= dpvi: idx.append(i)
        for a, b in zip(idx[:-1], idx[1:]):
            ra, rb = d.iloc[a], d.iloc[b]
            dep = (rb.Mass_Deposited_kg + rb.Mass_Trapped_kg) - (ra.Mass_Deposited_kg + ra.Mass_Trapped_kg)
            ex = rb.Mass_Exited_kg - ra.Mass_Exited_kg
            if dep + ex <= 0: continue
            sig = 0.5 * (ra.Deposited_Volume_Fraction + rb.Deposited_Volume_Fraction)
            rows.append((sig, dep / (dep + ex), 0.5 * (ra.Permeability_Ratio + rb.Permeability_Ratio),
                         0.5 * (ra.Porosity_Ratio + rb.Porosity_Ratio)))
            min_per_pvi.append((rb.Mass_In_kg - ra.Mass_In_kg) / (rb.PVI - ra.PVI))
    R = np.array(rows)
    if len(R) < 6: raise SystemExit("too few intervals in the window results")
    R = R[np.argsort(R[:, 0])]
    # equal-count bins in sigma
    edges = np.unique(np.quantile(R[:, 0], np.linspace(0, 1, nbins + 1)))
    sg, fc, K, ph, cnt = [], [], [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (R[:, 0] >= lo) & (R[:, 0] <= hi if hi == edges[-1] else R[:, 0] < hi)
        if m.sum() == 0: continue
        sg.append(np.median(R[m, 0])); fc.append(np.median(R[m, 1])); K.append(np.median(R[m, 2])); ph.append(np.median(R[m, 3])); cnt.append(m.sum())
    sg = np.array(sg); fc = np.array(fc); K = np.array(K); ph = np.array(ph)
    # state at sigma = 0 (clean window)
    sg = np.concatenate([[0.0], sg]); fc = np.concatenate([[fc[0]], fc]); K = np.concatenate([[1.0], pava_nonincreasing(K, np.array(cnt, float))])
    ph = np.concatenate([[1.0], pava_nonincreasing(ph, np.array(cnt, float))])
    K = np.minimum.accumulate(K); ph = np.minimum.accumulate(ph)
    return dict(sigma=sg.tolist(), fc=fc.tolist(), K=K.tolist(), phi=ph.tolist(), sigma_max=float(sg[-1]),
                min_per_pvi=float(np.median(min_per_pvi)), n_intervals=int(len(R)), source=[os.path.basename(c) for c in csvs])


class Laws:
    def __init__(self, t, extrap="flag"):
        self.t = t; self.s = np.array(t["sigma"]); self.fc = np.array(t["fc"]); self.K = np.array(t["K"]); self.ph = np.array(t["phi"])
        self.smax = t["sigma_max"]
        # beyond the table: fc and phi stay at the last value; K continues with the last logarithmic slope (flagged), floored
        i = max(len(self.s) - 3, 0)
        ds = self.s[-1] - self.s[i]
        self.kslope = (np.log(max(self.K[-1], 1e-3)) - np.log(max(self.K[i], 1e-3))) / ds if ds > 0 else 0.0
        self.extrap = extrap

    def get(self, sig):
        fc = np.interp(sig, self.s, self.fc); K = np.interp(sig, self.s, self.K); ph = np.interp(sig, self.s, self.ph)
        out = sig > self.smax
        if out.any():
            K = np.where(out, np.maximum(self.K[-1] * np.exp(self.kslope * (sig - self.smax)), 1e-4), K)
        return fc, K, ph, out


def oil_kinetics(oil_key, tau_prec, t_up):
    """f_max (precipitable fraction of the feed asphaltene) and the inlet particulate fraction of the window code."""
    os.environ["LBM_TAU_PREC_S"] = str(tau_prec)
    os.environ.setdefault("LBM_CORE_UPSTREAM_M", "0.05")
    import LBM_DEM_HCZ_v28_gpu as M
    oil = M.OIL_LIBRARY[oil_key]
    S = float(oil.precipitation_envelope_field(np.array(float(oil.P_bubble))))
    return float(oil.stab_fraction * S), M.U_REAL_M_S


def run_core(laws, f_max, U, tau_prec, length_m=0.07, pv_core=100.0, t_up_s=714.0, n_windows=None, out=None, p_in_override=None, verbose=True, phi0=0.456):
    N = n_windows if n_windows is not None else int(round(length_m / L_WINDOW_M))
    tau_w = L_WINDOW_M / U                          # residence time of one window [s]
    conv = 1.0 - np.exp(-tau_w / tau_prec)          # fraction of the remaining excess converted per window
    exc0 = f_max * np.exp(-t_up_s / tau_prec)       # precipitable fraction still dissolved at the core inlet
    p0 = f_max - exc0 if p_in_override is None else p_in_override
    sig = np.zeros(N)                               # deposit state of each window
    exc = np.full(N, exc0)                          # dissolved excess flux entering each window [fraction of the feed]
    p = np.zeros(N)                                 # particulate flux entering each window
    p[:] = 0.0
    n_steps = int(round(pv_core * N))
    rec = []; every = max(n_steps // 800, 1)
    exc_in = np.zeros(N); p_in = np.zeros(N)
    exc_in[0], p_in[0] = exc0, p0
    # fluxes advance one window per step (courant = 1, exact plug flow)
    flux_exc = np.full(N, exc0) * 0.0; flux_p = np.zeros(N)
    flux_exc = np.zeros(N); flux_p = np.zeros(N)    # flux ARRIVING at window i at this step
    first = True
    for step in range(1, n_steps + 1):
        arr_exc = np.concatenate([[exc0], flux_exc[:-1]]); arr_p = np.concatenate([[p0], flux_p[:-1]])
        fc, K, ph, out_t = laws.get(sig)
        born = arr_exc * conv
        cap = fc * (arr_p + born)
        k_sig = laws.t["min_per_pvi"] / (RHO_ASPH * DX ** 3 * NXNY)
        cap = np.minimum(cap, np.maximum(phi0 - sig, 0.0) / k_sig)      # a window cannot hold more deposit than its pore volume (sigma <= phi0)
        ex_exc = arr_exc - born
        ex_p = arr_p + born - cap
        sig = sig + cap * k_sig
        flux_exc, flux_p = ex_exc, ex_p
        if step % every == 0 or step == n_steps:
            fc, K, ph, out_t = laws.get(sig)
            Kc = N / np.sum(1.0 / K)
            rec.append((step / N, 100 * (1 - Kc), 100 * (1 - ph.mean()), 1.0 / Kc, float(sig.max()), float((1.0 / K)[out_t].sum() / (1.0 / K).sum()), float(sig[0]), float(sig[N // 2]), float(sig[-1])))
    rec = np.array(rec)
    if out:
        with open(out, "w") as fh:
            fh.write("PV_core,FDI_Percent,PPR_Percent,dP_over_dP0,sigma_max_window,resistance_share_extrapolated,sigma_inlet,sigma_mid,sigma_outlet\n")
            for r in rec: fh.write(",".join(f"{x:.6g}" for x in r) + "\n")
    return rec, sig, N


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("tables"); a.add_argument("csv", nargs="+"); a.add_argument("-o", "--out", required=True)
    b = sub.add_parser("core")
    b.add_argument("--table", required=True); b.add_argument("--oil", required=True, choices=["light", "medium", "heavy"])
    b.add_argument("--tau-prec", type=float, default=600.0); b.add_argument("--pv", type=float, default=100.0)
    b.add_argument("--length", type=float, default=0.07); b.add_argument("--upstream", type=float, default=0.05)
    b.add_argument("--out", default=None); b.add_argument("--phi0", type=float, default=0.456, help="clean porosity of the window (log line eps=...) = hard cap of the deposit volume fraction")
    c = sub.add_parser("check")
    c.add_argument("--table", required=True); c.add_argument("--oil", required=True); c.add_argument("--window-csv", required=True)
    c.add_argument("--tau-prec", type=float, default=600.0)
    args = ap.parse_args()

    if args.cmd == "tables":
        t = build_tables(args.csv)
        json.dump(t, open(args.out, "w"))
        print(f"{args.out}: {t['n_intervals']} intervals, sigma_max = {t['sigma_max']:.4g}, window input per PVI = {t['min_per_pvi']:.3e} kg")
        for s, f, k, p in zip(t["sigma"], t["fc"], t["K"], t["phi"]):
            print(f"  sigma {s:9.3e}  fc {f:5.3f}  K/K0 {k:6.4f}  phi/phi0 {p:7.5f}")
        return 0
    laws = Laws(json.load(open(args.table)))
    from_oil = oil_kinetics(args.oil, args.tau_prec, 0)
    f_max, U = from_oil
    if args.cmd == "core":
        t_up = args.upstream / U
        rec, sig, N = run_core(laws, f_max, U, args.tau_prec, args.length, args.pv, t_up, out=args.out, phi0=args.phi0)
        print(f"core {args.length*100:.1f} cm = {N} windows, U = {U:.2e} m/s, tau_prec = {args.tau_prec:g} s, precipitable fraction {f_max:.4f}, upstream {args.upstream} m")
        for pv in (0.01, 0.1, 0.5, 1, 2, 5, 10, 20, 50, 100):
            if pv <= args.pv:
                r = rec[np.argmin(np.abs(rec[:, 0] - pv))]
                print(f"  PV = {r[0]:7.3f}: FDI {r[1]:6.2f} %  PPR {r[2]:6.3f} %  dP/dP0 {r[3]:8.2f}  max sigma {r[4]:.3g}  share of the flow resistance from windows OUTSIDE the table: {100*r[5]:.0f} %")
        if rec[-1, 5] > 0:
            print("  !! EXTRAPOLATED: part of the core is beyond the sigma range of the window runs (sigma_max = %.3g); trust only the rows with 0 %%." % laws.smax)
        return 0
    if args.cmd == "check":
        import pandas as pd
        d = pd.read_csv(args.window_csv)
        t_up = 0.05 / U
        rec, sig, N = run_core(laws, f_max, U, args.tau_prec, n_windows=1, pv_core=float(d.PVI.max()), t_up_s=t_up)
        print("window run vs 1-window core model (same inputs):")
        for pvi in (1, 2, 3, 4, 5):
            if pvi <= d.PVI.max():
                w = d.iloc[(d.PVI - pvi).abs().idxmin()]; r = rec[np.argmin(np.abs(rec[:, 0] - pvi))]
                print(f"  PVI {pvi}: window FDI {w.FDI_Percent:6.2f}  PPR {w.PPR_Percent:6.3f} | model FDI {r[1]:6.2f}  PPR {r[2]:6.3f}")
        return 0


if __name__ == "__main__":
    sys.exit(main())
