#!/usr/bin/env python3
"""AOP verification test (v29).  Geometry: stag_circle__phi40.
The pressure is imposed:  P(x) = P_AOP + dP*(1 - x/(frac*L))  -> above the onset pressure for the first `frac` of the window,
below it afterwards.  The feed enters fully dissolved (no upstream precipitation).  PASS = no precipitation event in any
column with P >= P_AOP.
  env: LBM_OIL (light|heavy, default light)   LBM_AOP_TEST (default "0.3333333,300")   LBM_MAX_ITER (default 30000)
       LBM_USE_GPU (default 0)"""
import os, sys, json, time
os.environ.setdefault("LBM_AOP_TEST", "0.3333333,300")
os.environ.setdefault("LBM_GEOM_V29", "stag_circle__phi40")
os.environ.setdefault("LBM_OUT_SUFFIX", "_aop_test")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import LBM_DEM_HCZ_v28_gpu as M

if __name__ == "__main__":
    oil_key = os.environ.get("LBM_OIL", "light"); oil = M.OIL_LIBRARY[oil_key]
    max_iter = int(float(os.environ.get("LBM_MAX_ITER", "30000")))
    run_tag = f"aoptest_{oil_key}_stag_circle_phi40"
    out_dir = os.path.join(M.OUTPUT_ROOT, run_tag); os.makedirs(out_dir, exist_ok=True)
    seed = M.stable_seed(run_tag); np.random.seed(seed)
    frac, dP = M.AOP_TEST; nx = 300
    P = M.to_numpy(M.aop_test_pressure(oil, nx, 1, np))[:, 0]
    above = P >= oil.P_AOP
    print(f"===== AOP test: {oil.name} | P_AOP={oil.P_AOP_psi:.0f} psi | P_in={P[0]/M.PSI_TO_PA:.0f} psi, P_out={P[-1]/M.PSI_TO_PA:.0f} psi "
          f"(bubble {oil.P_bubble_psi:.0f}) | P >= AOP in columns 0..{int(above.sum())-1} of {nx} | {max_iter} steps =====")
    if P[-1] <= oil.P_bubble:
        raise SystemExit("outlet pressure is at or below the bubble point: reduce dP")
    t0 = time.time()
    df, geom, orig, parts = M.run_simulation("low_quality", oil, max_iter=max_iter, seed=seed, out_dir=out_dir, run_tag=run_tag,
                                             snapshot_interval=max(max_iter // 2, 1), target_pvi=None,
                                             use_gpu=os.environ.get("LBM_USE_GPU", "0") != "0", grain_shape="stag_circle")
    B = M.AOP_BIRTH
    cnt = B["count"] if B["count"] is not None else np.zeros(nx); mass = B["mass_kg"] if B["mass_kg"] is not None else np.zeros(nx)
    n_above, n_below = float(cnt[above].sum()), float(cnt[~above].sum())
    first = int(np.flatnonzero(cnt > 0)[0]) if cnt.sum() > 0 else None
    verdict = "PASS" if (n_above == 0 and n_below > 0) else ("INCONCLUSIVE (no precipitation at all)" if n_below == 0 and n_above == 0 else "FAIL")
    res = {"oil": oil_key, "P_AOP_psi": oil.P_AOP_psi, "P_in_psi": float(P[0] / M.PSI_TO_PA), "P_out_psi": float(P[-1] / M.PSI_TO_PA),
           "last_column_above_AOP": int(above.sum()) - 1, "steps": max_iter, "births_above_AOP": n_above, "births_below_AOP": n_below,
           "first_birth_column": first, "max_excess_wt_above_AOP": B["max_excess_wt_above_aop"],
           "max_excess_wt_below_AOP": B["max_excess_wt_below_aop"], "verdict": verdict, "wall_seconds": round(time.time() - t0, 1)}
    json.dump(res, open(os.path.join(out_dir, "aop_test_result.json"), "w"), indent=1)
    np.savetxt(os.path.join(out_dir, "birth_profile.csv"), np.c_[np.arange(nx), P / M.PSI_TO_PA, cnt, mass], delimiter=",",
               header="x_cell,P_psi,precipitation_events,precipitated_mass_kg", comments="")
    if len(df) > 0: df.to_csv(os.path.join(out_dir, f"Results_{run_tag}.csv"), index=False)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
    ax[0].plot(np.arange(nx), P / M.PSI_TO_PA, color="#14305e"); ax[0].axhline(oil.P_AOP_psi, color="#C9A227", ls="--", label="AOP")
    ax[0].axvline(above.sum() - 0.5, color="grey", ls=":"); ax[0].set_ylabel("imposed pressure (psi)"); ax[0].legend()
    ax[1].bar(np.arange(nx), cnt, width=1.0, color="#b03030"); ax[1].axvline(above.sum() - 0.5, color="grey", ls=":")
    ax[1].set_ylabel("precipitation events"); ax[1].set_xlabel("x (cells), flow ->")
    ax[0].set_title(f"AOP test, {oil_key} oil, stag_circle phi40: {verdict}  (events above AOP: {n_above:.0f}, below: {n_below:.0f})")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "aop_test.png"), dpi=130)
    print(json.dumps(res, indent=1))
    sys.exit(0 if verdict == "PASS" else 2)
