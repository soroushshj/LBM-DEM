#!/usr/bin/env python3
"""
LBM-DEM v28.1 - runs the 9 elliptical cases (3 oils x 3 facies) on the CPU (Colab or any PC).

Usage (Colab):
    cell 1:  from google.colab import drive; drive.mount('/content/drive')
    cell 2:  !python /content/drive/MyDrive/run_elliptical9_cpu.py
(put LBM_DEM_v28_elliptical9.zip and this file in the root of My Drive.)

Other usage:  python run_elliptical9_cpu.py [--zip PATH] [--work DIR] [--workers 2] [--target-pvi 5] [--dry-run]
Safe to re-run after a disconnect: nothing is overwritten, runs resume from their checkpoints.
"""
import argparse, os, subprocess, sys, zipfile

OILS = ("light", "medium", "heavy")
FACIES = ("low_quality", "medium", "high_quality")
TAGS = [f"{o}_{r}_elliptical" for o in OILS for r in FACIES]


def find_zip(cli):
    cands = [cli] if cli else []
    cands += ["/content/drive/MyDrive/LBM_DEM_v28_elliptical9.zip", "/content/LBM_DEM_v28_elliptical9.zip",
              os.path.join(os.getcwd(), "LBM_DEM_v28_elliptical9.zip"),
              os.path.join(os.path.dirname(os.path.abspath(__file__)), "LBM_DEM_v28_elliptical9.zip")]
    for c in cands:
        if c and os.path.exists(c):
            return c
    sys.exit("ERROR: LBM_DEM_v28_elliptical9.zip not found. Put it in the root of My Drive (or pass --zip PATH).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=None)
    ap.add_argument("--work", default=None, help="folder for the unpacked package + outputs (default: MyDrive/elliptical9 on Colab, else ./elliptical9)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--target-pvi", type=float, default=5.0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    base = a.work or ("/content/drive/MyDrive/elliptical9" if os.path.isdir("/content/drive/MyDrive") else os.path.abspath("elliptical9"))
    if base.startswith("/content/drive") and not os.path.isdir("/content/drive/MyDrive"):
        sys.exit("ERROR: Drive is not mounted. Run first in a cell:  from google.colab import drive; drive.mount('/content/drive')")
    os.makedirs(base, exist_ok=True)
    pkg = os.path.join(base, "LBM_DEM_v28_colab")
    if not os.path.exists(os.path.join(pkg, "run_campaign_v28.py")):
        z = find_zip(a.zip)
        print("unpacking", z, "->", base, flush=True)
        zipfile.ZipFile(z).extractall(base)
    src = open(os.path.join(pkg, "LBM_DEM_HCZ_v28_gpu.py"), encoding="utf-8").read()
    print("package:", pkg)
    print("CuPy-compat fix present:", "seg = xp.searchsorted(ends, kk" in src)
    print("v28.1 coupling fix present:", "LBM_EXPLICIT_COUPLING" in src)
    print("CPUs:", os.cpu_count(), "| workers:", a.workers, "| target PVI:", a.target_pvi, flush=True)
    cmd = [sys.executable, "-u", "run_campaign_v28.py", "--allow-cpu", "--workers", str(a.workers),
           "--target-pvi", str(a.target_pvi), "--only"] + TAGS
    if a.dry_run:
        cmd.insert(3, "--dry-run")
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    sys.exit(subprocess.call(cmd, cwd=pkg, env=env))


if __name__ == "__main__":
    main()
