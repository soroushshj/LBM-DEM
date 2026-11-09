#!/usr/bin/env python3
"""
Run many v28 runners CONCURRENTLY on the one GPU.

Why: the grid is only 300x150, so a single simulation cannot fill an RTX 5080 -- it is limited by
kernel-launch latency and by one CPU thread feeding the GPU. Several independent processes
overlap their launches and keep the GPU busy, so the whole 54-run campaign finishes much sooner.
Each process is a normal runner (USE_GPU=True, own checkpoint, own output folder), so a crash or
Ctrl+C is safe: just start this script again and finished runs are skipped, unfinished ones resume.

Examples
  python run_parallel_v28.py                                  # all 54 runs, 4 at a time
  python run_parallel_v28.py --workers 6
  python run_parallel_v28.py --shapes stag_circle stag_square # only the staggered geometries
  python run_parallel_v28.py --oils light heavy --rocks medium
  python run_parallel_v28.py --dry-run                        # just list what would run
Tuning: start with 4; watch `nvidia-smi` (GPU-Util) and Task Manager (CPU). Raise --workers while
GPU-Util keeps rising and no CPU core is pegged at 100% by more than its own process; stop raising
when throughput per run drops.
"""
import argparse, os, subprocess, sys, time, shutil, glob

OILS = ["light", "medium", "heavy"]
ROCKS = ["low_quality", "medium", "high_quality"]
SHAPES = ["circular", "elliptical", "angular", "elongated_angular", "stag_circle", "stag_square"]


def gpu_status():
    exe = shutil.which("nvidia-smi")
    if not exe:
        return "nvidia-smi not found"
    try:
        out = subprocess.run([exe, "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
        u, mu, mt = [x.strip() for x in out.split(",")]
        return f"GPU {u}% | {mu}/{mt} MiB"
    except Exception as e:
        return f"nvidia-smi error: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--oils", nargs="+", default=OILS, choices=OILS)
    ap.add_argument("--rocks", nargs="+", default=ROCKS, choices=ROCKS)
    ap.add_argument("--shapes", nargs="+", default=SHAPES, choices=SHAPES)
    ap.add_argument("--script-dir", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--output-root", default=None, help="default: <script-dir>/outputs_v28")
    ap.add_argument("--no-skip-done", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--allow-cpu", action="store_true", help="do not abort when no CUDA GPU/cupy is usable (runs would be CPU-slow)")
    a = ap.parse_args()

    # pre-flight: refuse to start a long GPU campaign that would silently run on the CPU
    if not a.dry_run and not a.allow_cpu:
        try:
            import cupy as cp
            _ = float((cp.arange(1000, dtype=cp.float64) ** 2).sum())
            print(f"cupy {cp.__version__} OK | device: {cp.cuda.runtime.getDeviceProperties(0)['name'].decode()}")
        except Exception as e:
            print("ERROR: CUDA GPU / cupy is not usable in this Python:", repr(e))
            print("Fix cupy first (python gpu_selfcheck.py shows details), or pass --allow-cpu to run on the CPU anyway.")
            return 2

    root = a.output_root or os.path.join(a.script_dir, "outputs_v28")
    logdir = os.path.join(root, "parallel_logs"); os.makedirs(logdir, exist_ok=True)
    jobs = []
    for sh in a.shapes:
        for o in a.oils:
            for r in a.rocks:
                tag = f"{o}_{r}_{sh}"
                script = os.path.join(a.script_dir, f"run_{tag}.py")
                if not os.path.exists(script):
                    print(f"[missing script] {script}"); continue
                done = os.path.exists(os.path.join(root, tag, f"Results_{tag}.csv"))
                if done and not a.no_skip_done:
                    continue
                jobs.append((tag, script))
    print(f"{len(jobs)} run(s) to do, {a.workers} at a time.  {gpu_status()}")
    if a.dry_run:
        for t, _ in jobs: print("  would run", t)
        return 0

    env = dict(os.environ)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[k] = "1"                      # one CPU thread per process: the GPU does the work
    env["PYTHONUNBUFFERED"] = "1"
    running, finished, failed = {}, [], []
    queue = list(jobs); t0 = time.time(); last = 0.0
    try:
        while queue or running:
            while queue and len(running) < a.workers:
                tag, script = queue.pop(0)
                lf = open(os.path.join(logdir, f"{tag}.log"), "ab")
                p = subprocess.Popen([sys.executable, script], cwd=a.script_dir, env=env, stdout=lf, stderr=subprocess.STDOUT)
                running[tag] = (p, lf, time.time()); print(f"[start] {tag}")
            for tag in list(running):
                p, lf, ts = running[tag]
                rc = p.poll()
                if rc is not None:
                    lf.close(); del running[tag]
                    (finished if rc == 0 else failed).append(tag)
                    print(f"[{'done' if rc == 0 else 'FAILED rc=%d' % rc}] {tag}  ({(time.time()-ts)/60:.1f} min)"
                          + ("" if rc == 0 else f"  -> see {os.path.join(logdir, tag + '.log')}"))
            if time.time() - last > 60:
                last = time.time()
                print(f"--- {(last-t0)/60:.1f} min | running {len(running)} | done {len(finished)} | failed {len(failed)} | queued {len(queue)} | {gpu_status()}")
            time.sleep(2)
    except KeyboardInterrupt:
        print("\nCtrl+C: stopping children (checkpoints are kept -- start again to resume) ...")
        for tag, (p, lf, ts) in running.items():
            p.terminate()
        for tag, (p, lf, ts) in running.items():
            try: p.wait(timeout=30)
            except Exception: p.kill()
            lf.close()
        return 130
    print(f"\nFinished: {len(finished)} ok, {len(failed)} failed, total {(time.time()-t0)/60:.1f} min")
    for t in failed: print("  FAILED:", t)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
