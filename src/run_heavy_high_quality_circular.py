#!/usr/bin/env python3
"""
Single-run driver for LBM-DEM v28 (colloid-filtration capture + Damkoehler/Stokes similarity + closed mass ledger)
Oil: heavy   |   Rock: high_quality   |   Grain shape: circular
"""
import os, sys, time
import numpy as np
# same settings as the campaign (run_campaign_v28.py): feed fraction entering the window as particles = 0.3 (0.8 gave NaN for heavy oil); override with the env var
os.environ.setdefault("LBM_FPRE_OVERRIDE", "0.3")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from LBM_DEM_HCZ_v28_gpu import (
    OIL_LIBRARY, run_simulation, stable_seed,
    fit_civan_damage_model, fit_power_law_damage_model,
    fit_concentration_exp_model, fit_concentration_saturating_model,
    OUTPUT_ROOT,
)

if __name__ == "__main__":
    OIL_KEY = "heavy"
    ROCK_CLASS = "high_quality"
    GRAIN_SHAPE = "circular"
    USE_GPU = os.environ.get("LBM_USE_GPU", "1") != "0"   # set LBM_USE_GPU=0 to run on the CPU (slow)
    WEIGHTS = (0.5, 0.35, 0.15)
    MAX_ITER = int(float(os.environ.get("LBM_MAX_ITER", "2000000")))   # safety cap; campaign sets it higher
    SNAPSHOT_INTERVAL = 50000
    TARGET_PVI = float(os.environ.get("LBM_TARGET_PVI", "5.0"))   # window pore volumes; see README (1 core-PV = 156 window-PV for a 7 cm core)
    MAX_WALL_SECONDS = int(os.environ.get("LBM_CKPT_SECONDS", "1800"))   # checkpoint interval (wall seconds)

    oil = OIL_LIBRARY[OIL_KEY]
    run_tag = f"{OIL_KEY}_{ROCK_CLASS}_{GRAIN_SHAPE}"
    out_dir = os.path.join(OUTPUT_ROOT, run_tag)
    os.makedirs(out_dir, exist_ok=True)
    ckpt_path = os.path.join(OUTPUT_ROOT, f"checkpoint_{run_tag}.pkl")
    seed = stable_seed(run_tag)
    np.random.seed(seed)

    print(f"===== v28 single run ({GRAIN_SHAPE} grains): {oil.name} on {ROCK_CLASS} | target PVI={TARGET_PVI} =====")
    t0 = time.time()

    while True:
        df, geom, orig_geom, particles = run_simulation(
            ROCK_CLASS, oil, weights=WEIGHTS, max_iter=MAX_ITER, seed=seed,
            out_dir=out_dir, run_tag=run_tag, snapshot_interval=SNAPSHOT_INTERVAL,
            target_pvi=TARGET_PVI, checkpoint_path=ckpt_path,
            max_wall_seconds=MAX_WALL_SECONDS, use_gpu=USE_GPU,
            grain_shape=GRAIN_SHAPE,
        )
        if not os.path.exists(ckpt_path):
            break

    if len(df) > 0:
        df.to_csv(os.path.join(out_dir, f"Results_{run_tag}.csv"), index=False)
        alpha, beta, flag = fit_civan_damage_model(df)
        n_power, r2_power = fit_power_law_damage_model(df)
        alpha_conc, r2_conc = fit_concentration_exp_model(df)
        alpha_sat, K_inf_sat, r2_sat, sat_status = fit_concentration_saturating_model(df)
        import pandas as pd
        pd.DataFrame([{
            "Oil": OIL_KEY, "RockClass": ROCK_CLASS, "GrainShape": GRAIN_SHAPE,
            "civan_alpha": alpha, "civan_beta": beta, "civan_status": flag,
            "n_power_law": n_power, "r2_power_law": r2_power,
            "alpha_concentration": alpha_conc, "r2_concentration": r2_conc,
            "alpha_saturating": alpha_sat, "K_inf_saturating": K_inf_sat,
            "r2_saturating": r2_sat, "saturating_status": sat_status,
        }]).to_csv(os.path.join(out_dir, f"Params_{run_tag}.csv"), index=False)
        last = df.iloc[-1]
        print(f"\n===== DONE {run_tag} in {(time.time()-t0)/60:.1f} min =====")
        print(f"  Final FDI={last['FDI_Percent']:.2f}%   PPR={last['PPR_Percent']:.2f}%   "
              f"Mass err={last['Mass_Conservation_Error_Percent']:+.2f}%")
    else:
        print("No results produced.")
