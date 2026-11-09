#!/usr/bin/env python3
"""
گام اول قبل از هر اجرای طولانی:  python gpu_selfcheck.py
  1) نصب بودن cupy و دیده‌شدن GPU را بررسی می‌کند،
  2) هر ۹ کرنل CUDA را روی GPU شما با پیاده‌سازی مرجع مقایسه می‌کند (self-test)،
  3) یک اجرای کوتاه (~300 گام) را روی CPU و روی GPU زمان می‌گیرد و سرعت واقعی را چاپ می‌کند.
خروجی این اسکریپت را (کامل) برای من بفرستید.
"""
import os, sys, time, traceback
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import LBM_DEM_HCZ_v28_gpu as M

print("=" * 70)
print("cupy imported :", M._CUPY_IMPORTED)
print("GPU available :", M.gpu_is_available())
if M._CUPY_IMPORTED:
    try:
        import cupy as cp
        print("cupy version  :", cp.__version__)
        dev = cp.cuda.Device()
        props = cp.cuda.runtime.getDeviceProperties(dev.id)
        print("GPU           :", props["name"].decode() if isinstance(props["name"], bytes) else props["name"],
              "| compute capability", dev.compute_capability)
        print("CUDA runtime  :", cp.cuda.runtime.runtimeGetVersion(), "| driver:", cp.cuda.runtime.driverGetVersion())
    except Exception as e:
        print("(device info unavailable:", type(e).__name__, str(e)[:120], ")")
if not M.gpu_is_available():
    print("reason reported by CUDA:", M._GPU_ERROR)
    print("\nGPU دیده نشد -> کد روی CPU اجرا می‌شود. نصب:  pip install cupy-cuda12x   (و درایور NVIDIA به‌روز)")
    sys.exit(1)

print("=" * 70)
print("Kernel self-test on the real device ...")
try:
    be = M.get_backend(M.cp, use_kernels=True, verbose=True)
except Exception:
    traceback.print_exc()
    print("\nساخت backend روی GPU شکست خورد (متن خطا بالاست) -> آن را برای من بفرستید.")
    sys.exit(2)
n_ok = sum(be.kernel_ok.values())
print(f"kernels passing self-test: {n_ok}/{len(be.kernel_ok)}  {be.kernel_ok}")

print("=" * 70)
print("Short benchmark (rock=medium, oil=heavy, 300 steps after a shortened warm-up) ...")
M.STEADY_MIN_STEP, M.STEADY_TOL = 40, 1e9      # only for this benchmark


def bench(use_gpu, steps, tag):
    np.random.seed(1)
    t0 = time.time()
    df, *_ = M.run_simulation("medium", M.OIL_LIBRARY["heavy"], max_iter=steps, run_tag=tag, use_gpu=use_gpu)
    return time.time() - t0, df


try:
    bench(True, 60, "gpu_warmup")                  # kernel compilation / cache warm-up, not timed
    t_gpu, df_gpu = bench(True, 301, "gpu")
    t_cpu, df_cpu = bench(False, 301, "cpu")
    rg, rc = df_gpu.iloc[-1], df_cpu.iloc[-1]
    print("\n" + "=" * 70)
    print(f"CPU : {t_cpu:7.1f} s  ({t_cpu/301*1000:6.1f} ms/step)  K/K0={rc.Permeability_Ratio:.4f}  "
          f"particles={int(rc.Suspended_Particles)}  mass err={rc.Mass_Conservation_Error_Percent:+.2e}%")
    print(f"GPU : {t_gpu:7.1f} s  ({t_gpu/301*1000:6.1f} ms/step)  K/K0={rg.Permeability_Ratio:.4f}  "
          f"particles={int(rg.Suspended_Particles)}  mass err={rg.Mass_Conservation_Error_Percent:+.2e}%")
    print(f"speed-up GPU/CPU = {t_cpu / t_gpu:.1f}x")
    print("(K/K0 و تعداد ذرات GPU و CPU باید نزدیک باشند ولی بیت‌به‌بیت برابر نیستند: مولد تصادفی cupy متفاوت است.)")
    print("خطای ترازنامهٔ جرم باید در حد 1e-10 درصد یا کمتر باشد.")
except Exception:
    traceback.print_exc()
    print("\nاجرای benchmark روی GPU خطا داد (متن بالا) -> آن را برای من بفرستید.")
    sys.exit(3)

# ---------------------------------------------------------------------------------------------------------------------------
# v28: the particle phase (capture law, no-slip wall velocity, aggregation, ledger) only starts after ~1400 damage steps, so the 300-step
# benchmark above never touches it.  The two tests below run it on the real device.
print("=" * 70)
print("v28 particle-phase smoke test on the GPU (4000 damage steps after a shortened warm-up) ...")
try:
    np.random.seed(2)
    df_p, *_ = M.run_simulation("low_quality", M.OIL_LIBRARY["medium"], max_iter=4000, run_tag="gpu_particles", use_gpu=True,
                                grain_shape="stag_circle")
    rp = df_p.iloc[-1]
    print(f"particles={int(rp.Suspended_Particles)}  deposited cells={int(rp.Deposited_Cells)}  mass err={rp.Mass_Conservation_Error_Percent:+.2e}%")
    assert int(rp.Suspended_Particles) > 0, "no particle was born -> the particle phase did not run"
    assert abs(rp.Mass_Conservation_Error_Percent) < 1e-6, "mass ledger not closed"
    print("OK (the particle phase runs on the GPU and the mass ledger is closed)")
except Exception:
    traceback.print_exc()
    print("\nتست فاز ذرات روی GPU خطا داد (متن بالا) -> آن را برای من بفرستید.")
    sys.exit(4)

print("=" * 70)
print("v28 capture-model check on the GPU: 300 test parcels of 600 nm (medium oil, low_quality, stag_circle) ...")
try:
    import json
    M.STEADY_MIN_STEP, M.STEADY_TOL = 5000, 1e-6      # converged flow for this test
    M.FILTRATION_TEST_N = 300
    np.random.seed(3)
    t0 = time.time()
    M.run_simulation("low_quality", M.OIL_LIBRARY["medium"], max_iter=60000, run_tag="gpu_ft", use_gpu=True, grain_shape="stag_circle")
    M.FILTRATION_TEST_N = 0
    r = json.load(open("filtration_gpu_ft.json"))
    f = 100.0 * r["capture_fraction_completed"]
    print(f"captured {f:.1f} %  (theory for the window ~27 %, binomial sigma ~2.6 %)  | deposited {r['deposited']}, exited {r['exited']}, "
          f"still suspended {r['still_suspended']}  | {time.time()-t0:.0f} s")
    assert 15.0 < f < 40.0, "capture fraction far from the filtration-theory value"
    print("OK")
except Exception:
    traceback.print_exc()
    print("\nتست مدل جذب روی GPU خطا داد (متن بالا) -> آن را برای من بفرستید.")
    sys.exit(5)
print("\nهمهٔ آزمون‌ها گذشت.")
