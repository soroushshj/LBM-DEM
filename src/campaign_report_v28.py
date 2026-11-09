#!/usr/bin/env python3
"""
Report of a finished (or partly finished) campaign / any folder of window-run results.

  python campaign_report_v28.py --root outputs_v28_plug
  python campaign_report_v28.py --root outputs_v28_loaded --core-pv 3

For every <root>/<tag>/Results_<tag>.csv it writes into <root>/report/ :
  summary_campaign.csv   one row per run (final PVI, FDI, sigma, stop reason, fits ...)
  table_<tag>.json       constitutive laws fc(sigma), K(sigma), phi(sigma)  (input of upscale_v28.py)
  core_<tag>.csv         two-scale core model (7 cm, 156 windows) built from that table
  REPORT_campaign.md     the same in readable form, with the trusted core range of every run
Nothing here is invented: every number is computed from the Results_*.csv files; rows after a NaN are dropped.
"""
import argparse, glob, json, os, re, subprocess, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def stop_reason(root, tag, df, max_iter_hint):
    log = os.path.join(root, "parallel_logs", f"{tag}.log")
    txt = ""
    if os.path.exists(log):
        with open(log, "rb") as f:
            f.seek(0, 2); n = f.tell(); f.seek(max(0, n - 400000)); txt = f.read().decode("utf-8", "replace")
    if "NUMERICAL BLOW-UP" in txt: return "NUMERICAL BLOW-UP (rows after the last finite one dropped)"
    if "Flow path lost" in txt: return "plugged (K/K0 < 0.02 or no percolating path)"
    if re.search(r"Target PVI=\S+ reached at step", txt): return "target PVI reached"
    if txt:
        return "step cap reached (not plugged) or still running"
    last = df.iloc[-1]
    k = float(last["Permeability_Ratio"])
    return ("plugged? (no log; last K/K0=%.3f < 0.03)" % k) if k < 0.03 else ("no log: ended before plugging (step cap or target PVI); last K/K0=%.3f" % k)


def analyse(csv, root):
    tag = os.path.basename(os.path.dirname(csv))
    raw = pd.read_csv(csv)
    num = raw.select_dtypes("number")
    finite = np.isfinite(num).all(axis=1).values
    if not finite.all():                       # keep only the rows before the first non-finite one
        first_bad = int(np.argmin(finite)); df = raw.iloc[:first_bad].copy()
    else:
        df = raw.copy()
    nbad = len(raw) - len(df)
    # rows logged after a numerical blow-up can be finite junk (K/K0 = 0 exactly, FDI = 100 %): drop that trailing block too
    z = (df["Permeability_Ratio"].values <= 1e-9)
    keep = len(df) if not z.any() else (int(np.where(~z)[0].max()) + 1 if (~z).any() else 0)
    nzero = len(df) - keep
    df = df.iloc[:keep].copy()
    oil, rock = df["Oil"].iloc[0], df["RockClass"].iloc[0]
    oil_key = tag.split("_")[0]
    late = df.tail(200)
    sig = late["Deposited_Volume_Fraction"].median(); ppr = late["PPR_Percent"].median()
    phi0 = sig / (ppr / 100.0) if ppr > 0.05 else float("nan")   # PPR = sigma/phi0  (checked on the real data)
    s = df[(df.PVI > 0.6) & (df.Permeability_Ratio > 0.03)]
    n_fit = r2 = float("nan")
    if len(s) > 100 and np.isfinite(phi0):
        x = np.log(np.clip(1 - s.Deposited_Volume_Fraction.values / phi0, 1e-9, None)); y = np.log(s.Permeability_Ratio.values)
        n_fit = float((x * y).sum() / (x * x).sum()); r2 = float(1 - ((y - n_fit * x) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    k_all = k_second = float("nan")
    if len(s) > 100:
        k_all = float(np.polyfit(s.PVI.values, s.Deposited_Volume_Fraction.values, 1)[0])
        h = s.iloc[len(s) // 2:]; k_second = float(np.polyfit(h.PVI.values, h.Deposited_Volume_Fraction.values, 1)[0])
    shear = df["Max_WallShear_Pa_lab"]; coh = df["Cohesive_Strength_Pa"].iloc[-1]
    row = dict(tag=tag, oil=oil_key, rock=rock, rows=len(df), rows_dropped_nonfinite=nbad, rows_dropped_zeroK_tail=nzero,
               final_step=int(df.Step.iloc[-1]), final_PVI=round(float(df.PVI.iloc[-1]), 3),
               final_FDI_pct_median200=round(float(late.FDI_Percent.median()), 2), final_KK0=round(float(late.Permeability_Ratio.median()), 4),
               final_PPR_pct=round(float(ppr), 3), final_sigma=round(float(sig), 5), phi0_est=round(float(phi0), 4),
               max_suspended=int(df.Suspended_Particles.max()), max_abs_ledger_err_pct=round(float(df.Mass_Conservation_Error_Percent.abs().max()), 4),
               n_power_KK0_vs_1_minus_sigma_over_phi0=round(n_fit, 2), n_fit_R2=round(r2, 4),
               dsigma_dPVI_all=k_all, dsigma_dPVI_second_half=k_second,
               shear_median_Pa=round(float(shear.median()), 3), shear_max_Pa=round(float(shear.max()), 1), shear_rows_over_10Pa=int((shear > 10).sum()),
               cohesive_Pa=float(coh), erosion_possible=bool(shear.max() > 0.1 * coh))
    row["stop_reason"] = stop_reason(root, tag, df, None)
    return row, df, oil_key, phi0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--core-pv", type=float, default=3.0, help="core pore volumes for the two-scale model")
    ap.add_argument("--length", type=float, default=0.07)
    ap.add_argument("--upstream", type=float, default=0.05)
    a = ap.parse_args()
    root = os.path.abspath(a.root); rep = os.path.join(root, "report"); os.makedirs(rep, exist_ok=True)
    csvs = sorted(glob.glob(os.path.join(root, "*", "Results_*.csv")))
    if not csvs: print("no Results_*.csv in", root); return 1
    rows, md = [], []
    for csv in csvs:
        tag = os.path.basename(os.path.dirname(csv))
        try:
            row, df, oil_key, phi0 = analyse(csv, root)
        except Exception as e:
            print(f"[skip] {tag}: {e!r}"); continue
        tj = os.path.join(rep, f"table_{tag}.json"); cc = os.path.join(rep, f"core_{tag}.csv")
        # table (rows after NaN are not in the csv passed here -> write the cleaned csv)
        clean = os.path.join(rep, f"clean_{tag}.csv"); df.to_csv(clean, index=False)
        r1 = subprocess.run([sys.executable, os.path.join(HERE, "upscale_v28.py"), "tables", clean, "-o", tj], capture_output=True, text=True)
        row["table"] = "ok" if (r1.returncode == 0 and os.path.exists(tj)) else "FAILED: " + (r1.stderr or r1.stdout)[-200:]
        row["table_sigma_max"] = float("nan"); row["core_trusted_PV"] = row["core_trusted_FDI_pct"] = row["core_trusted_dPdP0"] = float("nan")
        if row["table"] == "ok":
            try:
                t = json.load(open(tj)); row["table_sigma_max"] = float(np.max(t["sigma"])) if "sigma" in t else float("nan")
            except Exception: pass
            cmd = [sys.executable, os.path.join(HERE, "upscale_v28.py"), "core", "--table", tj, "--oil", oil_key, "--pv", str(a.core_pv),
                   "--length", str(a.length), "--upstream", str(a.upstream), "--out", cc]
            if np.isfinite(phi0): cmd += ["--phi0", f"{phi0:.4f}"]
            r2 = subprocess.run(cmd, capture_output=True, text=True)
            if r2.returncode == 0 and os.path.exists(cc):
                c = pd.read_csv(cc); v = c[c.resistance_share_extrapolated <= 0.05]
                if len(v):
                    q = v.iloc[-1]; row.update(core_trusted_PV=round(float(q.PV_core), 3), core_trusted_FDI_pct=round(float(q.FDI_Percent), 2), core_trusted_dPdP0=round(float(q.dP_over_dP0), 3))
            else:
                row["table"] += " | core FAILED: " + (r2.stderr or r2.stdout)[-200:]
        rows.append(row); print(f"[ok] {tag}: PVI {row['final_PVI']}, FDI {row['final_FDI_pct_median200']}%, n={row['n_power_KK0_vs_1_minus_sigma_over_phi0']}, {row['stop_reason']}")
    S = pd.DataFrame(rows); S.to_csv(os.path.join(rep, "summary_campaign.csv"), index=False)
    L = ["# Campaign report (window runs, loaded feed)", "",
         "Every number is computed from the Results_*.csv files. FDI = median of the last 200 logged rows (single-row spikes excluded).", "",
         "| run | final PVI | FDI % | K/K0 | sigma | n (K/K0=(1-sigma/phi0)^n) | stop reason | trusted core range |", "|---|---|---|---|---|---|---|---|"]
    for _, r in S.iterrows():
        tr = ("PV<=%.2f: FDI %.1f%%, dP/dP0 %.2f" % (r.core_trusted_PV, r.core_trusted_FDI_pct, r.core_trusted_dPdP0)) if np.isfinite(r.core_trusted_PV) else "n/a"
        L.append(f"| {r.tag} | {r.final_PVI} | {r.final_FDI_pct_median200} | {r.final_KK0} | {r.final_sigma} | {r.n_power_KK0_vs_1_minus_sigma_over_phi0} (R2 {r.n_fit_R2}) | {r.stop_reason} | {tr} |")
    L += ["", "Notes", "- 'trusted core range' = rows of the two-scale core model where <=5 % of the flow resistance comes from windows beyond the sigma range of the window runs;",
          "  anything after it is extrapolation and must not be quoted as a result.",
          "- A run that ended by 'step cap reached (not plugged)' has not covered K(sigma) down to plugging: continue it with a larger --max-iter if the core model still extrapolates.",
          "- erosion_possible=True would mean wall shear above 10 % of the cohesive strength (not the case in the earlier runs; single transient spikes are counted in shear_rows_over_10Pa)."]
    open(os.path.join(rep, "REPORT_campaign.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\nreport ->", os.path.join(rep, "REPORT_campaign.md"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
