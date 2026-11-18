#!/usr/bin/env python3
"""v30 single case: one of the 10 approved geometries x light / heavy oil, depressurisation scenario with Damkoehler
time compression (1 window-PVI = 1 core-PVI of reaction progress), up to PVI 5.
usage:  python run_case_v30.py OIL GEOMETRY        e.g.  python run_case_v30.py heavy stag_square__phi29
  OIL       : light | heavy
  GEOMETRY  : stag_circle__phi24 stag_circle__phi29 stag_circle__phi39 stag_square__phi19 stag_square__phi29 stag_square__phi39
              elliptical__phi24 elliptical__phi40 random_circular__phi24 random_circular__phi40   (geometry_library_v30.npz)
Scenario (LBM_DEPRESS, default "1.0,0.05,300,0.5,4700,24000"): both oils enter at the SAME pressure 4700 psi (above both onset
pressures) until the pore space has been filled once (PVI 1); the pressure of the whole domain then falls uniformly at the
SAME rate (24000 psi per PVI) to P_bubble + 0.5 (P_AOP - P_bubble) of each oil (light 3500, heavy 2400 psi) and stays.
The light oil (AOP 4400) crosses its onset at PVI 1.0125, the heavy oil (AOP 3000) at PVI 1.071.
The run checkpoints every LBM_CKPT_SECONDS (default 1800 s) and RESUMES automatically when started again.
env: LBM_WALL_BUDGET (seconds; exit after the next checkpoint)  LBM_TARGET_PVI (5)  LBM_USE_GPU (1)  LBM_MAX_ITER (safety cap, 20e6)"""
import os, sys, time, json
if len(sys.argv) != 3:
    sys.exit(__doc__)
OIL_KEY, GEOM = sys.argv[1], sys.argv[2]
os.environ["LBM_GEOM_V29"] = GEOM
os.environ["LBM_GEOM_LIB"] = "geometry_library_v30.npz"
os.environ.setdefault("LBM_DA_COMPRESS", "auto")
os.environ.setdefault("LBM_DEPRESS", "1.0,0.05,300,0.5,4700,24000")   # common path: start 4700 psi, 24000 psi per PVI
os.environ.setdefault("LBM_OUT_SUFFIX", "_v30")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import LBM_DEM_HCZ_v28_gpu as M

if OIL_KEY not in ("light", "heavy"):
    sys.exit("OIL must be light or heavy")
with np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "geometry_library_v30.npz")) as _lib:
    if GEOM not in _lib.files:
        sys.exit(f"unknown geometry {GEOM}; available: {_lib.files}")

if __name__ == "__main__":
    oil = M.OIL_LIBRARY[OIL_KEY]
    TARGET_PVI = float(os.environ.get("LBM_TARGET_PVI", "5"))
    MAX_ITER = int(float(os.environ.get("LBM_MAX_ITER", "20e6")))
    USE_GPU = os.environ.get("LBM_USE_GPU", "1") != "0"
    run_tag = f"{OIL_KEY}__{GEOM}"
    out_dir = os.path.join(M.OUTPUT_ROOT, run_tag); os.makedirs(out_dir, exist_ok=True)
    ckpt = os.path.join(M.OUTPUT_ROOT, f"checkpoint_{run_tag}.pkl")
    seed = M.stable_seed(run_tag); np.random.seed(seed)
    print(f"===== v30 case {run_tag}: {oil.name} | AOP {oil.P_AOP_psi:.0f} psi, bubble {oil.P_bubble_psi:.0f} psi | "
          f"scenario {os.environ['LBM_DEPRESS']} | Da compression {os.environ['LBM_DA_COMPRESS']} | target PVI {TARGET_PVI} | GPU={USE_GPU} | resume={os.path.exists(ckpt)} =====", flush=True)
    t0 = time.time()
    while True:
        df, geom, orig, parts = M.run_simulation("low_quality", oil, max_iter=MAX_ITER, seed=seed, out_dir=out_dir, run_tag=run_tag,
                                                 snapshot_interval=50000, target_pvi=TARGET_PVI, checkpoint_path=ckpt,
                                                 max_wall_seconds=int(os.environ.get("LBM_CKPT_SECONDS", "1800")),
                                                 use_gpu=USE_GPU, grain_shape="circular")
        if not os.path.exists(ckpt):
            break
        if time.time() - t0 > float(os.environ.get("LBM_WALL_BUDGET", "1e18")):      # stop cleanly after a checkpoint; rerun to resume
            print("===== WALL BUDGET reached; checkpoint saved, run again to resume", flush=True); sys.exit(3)
    if len(df):
        df.to_csv(os.path.join(out_dir, f"Results_{run_tag}.csv"), index=False)
        last = df.iloc[-1]
        summ = {"case": run_tag, "PVI": float(last["PVI"]), "K_K0": float(last["Permeability_Ratio"]), "FDI_pct": float(last["FDI_Percent"]),
                "PPR_pct": float(last["PPR_Percent"]), "mass_err_pct": float(last["Mass_Conservation_Error_Percent"]),
                "births_above_AOP": int(last.get("Births_above_AOP", -1)), "minutes": round((time.time() - t0) / 60, 1)}
        json.dump(summ, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
        print("===== DONE", json.dumps(summ), flush=True)
    else:
        print("No results produced.", flush=True)
