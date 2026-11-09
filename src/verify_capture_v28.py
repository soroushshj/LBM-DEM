#!/usr/bin/env python3
"""
v28 verification of the particle-capture model against colloid-filtration theory (Tufenkji & Elimelech 2004).

N monodisperse test parcels (default 3000, 600 nm) are released at the inlet of the CLEAN, frozen steady flow field and tracked with
exactly the production DEM step until they deposit or leave.  The captured fraction must reproduce the theoretical capture over the
window length  1-exp(-lambda*L)  (printed at the start of each run), and no parcel may leave through the inlet face.
Reference (this code, 3000 parcels, low_quality / stag_circle, d=600 nm):  light 68.0 % (theory 68.3),  medium 27.4 % (27.4),
heavy 15.3 % (14.6).  Differences of a few % are binomial noise of the 3000 parcels.

  python verify_capture_v28.py                 # all three oils, 3000 parcels (GPU: minutes, CPU: ~1 h each)
  python verify_capture_v28.py --oils medium --n 1000 --rock medium --shape angular
"""
import argparse, json, os, re, subprocess, sys

ap = argparse.ArgumentParser()
ap.add_argument("--oils", nargs="+", default=["light", "medium", "heavy"])
ap.add_argument("--rock", default="low_quality")
ap.add_argument("--shape", default="stag_circle")
ap.add_argument("--n", type=int, default=3000)
ap.add_argument("--d-nm", type=float, default=600.0)
a = ap.parse_args()
here = os.path.dirname(os.path.abspath(__file__))
bad = 0
for oil in a.oils:
    tag = f"{oil}_{a.rock}_{a.shape}"
    env = dict(os.environ, LBM_FILTRATION_TEST=str(a.n), LBM_FT_D_NM=str(a.d_nm), PYTHONUNBUFFERED="1")
    wd = os.path.join(here, "outputs_v28", "verify_capture"); os.makedirs(wd, exist_ok=True)
    p = subprocess.run([sys.executable, os.path.join(here, f"run_{tag}.py")], cwd=wd, env=env, capture_output=True, text=True)
    out = p.stdout + p.stderr
    m = re.search(r"-> ([0-9.]+)% of the suspended particles captured", out)
    theory = float(m.group(1)) if m else float("nan")
    try:
        r = json.load(open(os.path.join(wd, f"filtration_{tag}.json")))
    except Exception:
        print(f"{tag}: FAILED (no result file)\n{out[-2000:]}"); bad += 1; continue
    meas = 100.0 * r["capture_fraction_completed"]
    tol = 3.0 * 100.0 * (max(theory / 100, 1e-3) * (1 - theory / 100) / a.n) ** 0.5 + 3.0     # 3 sigma binomial + 3 % absolute
    inlet = re.search(r"through the inlet face (\d+)", out)
    n_in = int(inlet.group(1)) if inlet else -1
    ok = abs(meas - theory) <= tol and n_in == 0 and r["still_suspended"] <= max(5, a.n // 100)
    bad += (not ok)
    print(f"{tag}: captured {meas:5.1f} %  | theory {theory:5.1f} %  | exits through the inlet: {n_in} | still suspended: {r['still_suspended']}  ->  {'OK' if ok else 'MISMATCH'}")
sys.exit(1 if bad else 0)
