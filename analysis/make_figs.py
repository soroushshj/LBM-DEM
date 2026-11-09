"""Figures + summary table for the accepted runs (circular medium facies, elliptical light oil). Usage: python make_figs.py Z1_DIR Z2_DIR OUT_DIR
Z1_DIR = .../LBM_DEM_v28_colab/outputs_v28_plug of the circular campaign; Z2_DIR = outputs_v28_plug of the elliptical campaign."""
import sys, re, glob, os, shutil
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
Z1, Z2, OUT = sys.argv[1:4]
os.makedirs(OUT + "/figs", exist_ok=True); os.makedirs(OUT + "/csv", exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"], "font.size": 12, "axes.grid": True, "grid.alpha": .25})
NAVY, GOLD, TEAL, RED = "#14305e", "#C9A227", "#2a9d8f", "#b5413c"

def from_csv(root, tag):
    d = pd.read_csv(f"{root}/{tag}/Results_{tag}.csv")
    return d.PVI.values, d.Permeability_Ratio.values, d.FDI_Percent.values, d.PPR_Percent.values

def from_log(root, tag):
    P, K, F, R = [], [], [], []
    for l in open(f"{root}/parallel_logs/{tag}.log", errors="ignore"):
        m = re.search(r"Step\s+\d+.*PVI=\s*([\d.]+)\s*\|\s*K/K0:\s*([\d.]+)\s*\|\s*FDI:\s*([\d.-]+)%\s*\|\s*PPR:\s*([\d.-]+)%", l)
        if m: P.append(float(m[1])); K.append(float(m[2])); F.append(float(m[3])); R.append(float(m[4]))
    return np.array(P), np.array(K), np.array(F), np.array(R)

def panel(runs, fn, title):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    for lab, (P, K, F, R), col, ls in runs:
        for a, y in zip(ax, (K, F, R)): a.plot(P, y, color=col, ls=ls, lw=2.2, label=lab)
    for a, t in zip(ax, ("K/K$_0$", "FDI  (%)", "PPR  (%)")): a.set_xlabel("PVI"); a.set_ylabel(t)
    ax[0].legend(frameon=False, loc="lower left"); fig.suptitle(title, color=NAVY, fontsize=14)
    fig.tight_layout(); fig.savefig(f"{OUT}/figs/{fn}", dpi=170); plt.close(fig)

c_l = from_csv(Z1, "light_medium_circular"); c_m = from_csv(Z1, "medium_medium_circular"); c_h = from_log(Z1, "heavy_medium_circular")
panel([("light (PVI 5.0)", c_l, TEAL, "-"), ("medium (PVI 5.0)", c_m, NAVY, "-"), ("heavy* (PVI 4.27, still running)", c_h, GOLD, "--")],
      "circ_medium_oils.png", "Circular packing, medium facies: three oils")
e_l = from_csv(Z2, "light_low_quality_elliptical"); e_h = from_csv(Z2, "light_high_quality_elliptical")
panel([("low quality", e_l, RED, "-"), ("high quality", e_h, TEAL, "-")], "ell_light_facies.png", "Elliptical grains, light oil: low vs high quality facies (to PVI 2)")

def row(geom, fac, oil, status, P, K, F, R, note=""):
    return dict(geometry=geom, facies=fac, oil=oil, status=status, PVI=round(float(P), 3), K_K0=round(float(K), 3), FDI_pct=round(float(F), 1), PPR_pct=round(float(R), 2), note=note)
rows = []
def add(geom, fac, oil, status, data, note=""):
    P, K, F, R = data; rows.append(row(geom, fac, oil, status, P[-1], K[-1], F[-1], R[-1], note))
add("circular", "medium", "light", "valid, target PVI 5 reached", c_l, "K/K0 drops 1.00->0.96 at PVI 0.10 with zero deposited cells (cause unknown, flow transient); curve is offset by ~4% FDI")
add("circular", "medium", "medium", "valid, target PVI 5 reached", c_m, "one K/K0 upturn of +0.012 near PVI 3.5, not investigated")
add("circular", "medium", "heavy", "partial (still running at last status)", c_h, "feed fraction 0.3 (others 0.8)")
add("elliptical", "low_quality", "light", "valid, target PVI 2 reached", e_l)
add("elliptical", "high_quality", "light", "valid, target PVI 2 reached", e_h)
for tag, fac, oil in (("medium_low_quality_elliptical", "low_quality", "medium"), ("medium_medium_elliptical", "medium", "medium")):
    add("elliptical", fac, oil, "partial (running at last status)", from_log(Z2, tag))
pd.DataFrame(rows).to_csv(f"{OUT}/summary_accepted.csv", index=False)
for tag in ("light_medium_circular", "medium_medium_circular", "light_low_quality_elliptical", "light_high_quality_elliptical"):
    src = glob.glob(f"{Z1}/{tag}/Results_{tag}.csv") + glob.glob(f"{Z2}/{tag}/Results_{tag}.csv")
    shutil.copy(src[0], f"{OUT}/csv/")
print(pd.DataFrame(rows).to_string())
