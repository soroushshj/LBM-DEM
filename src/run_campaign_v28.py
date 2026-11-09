#!/usr/bin/env python3
"""
v28 CAMPAIGN: loaded-feed pore-scale window runs, all in parallel, each run until the pore throats PLUG
(K/K0 < 0.02 -> the code stops by itself with "Flow path lost") -- so the K(sigma) laws cover the whole range the
two-scale core model (upscale_v28.py) needs.  Then the report is built automatically.

  python run_campaign_v28.py                 # all 7 jobs below, 4 at a time (see --workers)
  python run_campaign_v28.py --workers 7
  python run_campaign_v28.py --dry-run       # only list the jobs and the settings
  python run_campaign_v28.py --status        # progress of every job (can be run while the campaign runs)
  python run_campaign_v28.py --only medium_medium_stag_circle heavy_low_quality_stag_circle
  python run_campaign_v28.py --report-only   # only (re)build the report from whatever is finished

Safe to stop (Ctrl+C / power cut / reboot) and start again: finished jobs are skipped, unfinished ones resume from their
checkpoint (written every 30 min), a job that crashes is restarted automatically (up to --retries times).

Jobs (priority order).  FPRE = fraction of the feed asphaltene that enters the window as particles (loaded feed, README 8):
  medium oil 0.8  (TESTED: stable to PVI 8 and to K/K0 0.35)
  heavy  oil 0.3  (TESTED: stable to PVI 8.9; 0.8 gives NaN)
  light  oil 0.8  (NOT TESTED at 0.8 -- natural light load is 0.26; expected ~550 suspended particles, well below the ~4000 where NaN appeared;
                   if it blows up the code prints NUMERICAL BLOW-UP and the report uses only the valid rows)
Results go to outputs_v28_plug/ (separate from the earlier outputs_v28_loaded/).
"""
import argparse, os, re, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
JOBS = [  # (oil, rock, shape, fpre)   -- first 7 = the original campaign, then the 13 new cases (stag_circle gaps + all stag_square)
    ("medium", "low_quality",  "stag_circle", 0.8),
    ("heavy",  "low_quality",  "stag_circle", 0.3),
    ("light",  "low_quality",  "stag_circle", 0.8),
    ("medium", "medium",       "stag_circle", 0.8),
    ("medium", "high_quality", "stag_circle", 0.8),
    ("medium", "low_quality",  "circular",    0.8),
    ("medium", "low_quality",  "angular",     0.8),
    # --- new: complete the stag_circle 3x3 grid
    ("light",  "medium",       "stag_circle", 0.8),
    ("heavy",  "medium",       "stag_circle", 0.3),
    ("light",  "high_quality", "stag_circle", 0.8),
    ("heavy",  "high_quality", "stag_circle", 0.3),
    # --- new: circular 3x3 grid (medium/low_quality is above)
    ("light", "low_quality", "circular", 0.8),
    ("light", "medium", "circular", 0.8),
    ("light", "high_quality", "circular", 0.8),
    ("medium", "medium", "circular", 0.8),
    ("medium", "high_quality", "circular", 0.8),
    ("heavy", "low_quality", "circular", 0.3),
    ("heavy", "medium", "circular", 0.3),
    ("heavy", "high_quality", "circular", 0.3),
    # --- new: elliptical 3x3 grid
    ("light", "low_quality", "elliptical", 0.8),
    ("light", "medium", "elliptical", 0.8),
    ("light", "high_quality", "elliptical", 0.8),
    ("medium", "low_quality", "elliptical", 0.8),
    ("medium", "medium", "elliptical", 0.8),
    ("medium", "high_quality", "elliptical", 0.8),
    ("heavy", "low_quality", "elliptical", 0.3),
    ("heavy", "medium", "elliptical", 0.3),
    ("heavy", "high_quality", "elliptical", 0.3),
    # --- new: stag_square 3x3 grid (NOT tested before: may hit the numerical instability)
    ("medium", "low_quality",  "stag_square", 0.8),
    ("medium", "medium",       "stag_square", 0.8),
    ("medium", "high_quality", "stag_square", 0.8),
    ("light",  "low_quality",  "stag_square", 0.8),
    ("light",  "medium",       "stag_square", 0.8),
    ("light",  "high_quality", "stag_square", 0.8),
    ("heavy",  "low_quality",  "stag_square", 0.3),
    ("heavy",  "medium",       "stag_square", 0.3),
    ("heavy",  "high_quality", "stag_square", 0.3),
]
STEP_RE = re.compile(r"Step\s+(\d+)\s*\|\s*PVI=\s*([\d.]+)\s*\|\s*K/K0:\s*([\d.]+)\s*\|\s*FDI:\s*([\d.]+)%.*?Particles:\s*(\d+)")


def tag_of(j): return f"{j[0]}_{j[1]}_{j[2]}"


def gpu_status():
    exe = shutil.which("nvidia-smi")
    if not exe: return "nvidia-smi not found"
    try:
        out = subprocess.run([exe, "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
        u, mu, mt = [x.strip() for x in out.split(",")]
        return f"GPU {u}% | {mu}/{mt} MiB"
    except Exception as e:
        return f"nvidia-smi error: {e}"


def last_progress(logpath):
    """last 'Step | PVI | K/K0 | FDI | Particles' line of a log + the terminal message, read from the file tail."""
    if not os.path.exists(logpath): return None, ""
    with open(logpath, "rb") as f:
        f.seek(0, 2); n = f.tell(); f.seek(max(0, n - 60000)); txt = f.read().decode("utf-8", "replace")
    m = None
    for m in STEP_RE.finditer(txt): pass
    term = ""
    for key in ("NUMERICAL BLOW-UP", "Flow path lost", "Target PVI=", "Traceback"):   # (not "reached at step": the 30-min checkpoint message contains it)
        if key in txt: term = key
    return (m.groups() if m else None), term


def status_table(root, jobs):
    logdir = os.path.join(root, "parallel_logs"); lines = []
    for j in jobs:
        t = tag_of(j)
        done = os.path.exists(os.path.join(root, t, f"Results_{t}.csv"))
        g, term = last_progress(os.path.join(logdir, f"{t}.log"))
        if g:
            lines.append(f"{t:42s} {'DONE ' if done else 'run  '} step {int(g[0]):>8d}  PVI {float(g[1]):7.3f}  K/K0 {float(g[2]):.3f}  FDI {float(g[3]):6.2f}%  particles {g[4]:>5s}  {term}")
        else:
            lines.append(f"{t:42s} {'DONE ' if done else 'wait '} (no progress line yet) {term}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="+", default=None, help="run only these tags (oil_rock_shape)")
    ap.add_argument("--target-pvi", type=float, default=60.0, help="upper PVI limit (runs normally stop earlier, at plugging)")
    ap.add_argument("--max-iter", type=float, default=12e6, help="step cap (default 12 million; the old hard cap was 2 million)")
    ap.add_argument("--suffix", default="_plug")
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()

    root = os.path.join(HERE, "outputs_v28" + a.suffix)
    jobs = [j for j in JOBS if (a.only is None or tag_of(j) in a.only)]
    if a.only:
        unknown = [t for t in a.only if t not in [tag_of(j) for j in JOBS]]
        if unknown: print("ERROR unknown tag(s):", unknown, "\nvalid:", [tag_of(j) for j in JOBS]); return 2
    os.makedirs(os.path.join(root, "parallel_logs"), exist_ok=True)

    if a.status:
        print(status_table(root, jobs)); return 0
    if a.report_only:
        return subprocess.call([sys.executable, os.path.join(HERE, "campaign_report_v28.py"), "--root", root])
    if a.dry_run:
        print(f"output folder: {root}\ntarget PVI {a.target_pvi}, step cap {int(a.max_iter)}, {a.workers} workers")
        for j in jobs:
            print(f"  {tag_of(j):42s} LBM_FPRE_OVERRIDE={j[3]}   {'(already done)' if os.path.exists(os.path.join(root, tag_of(j), 'Results_' + tag_of(j) + '.csv')) else ''}")
        return 0

    if not a.allow_cpu:
        try:
            import cupy as cp
            _ = float((cp.arange(1000, dtype=cp.float64) ** 2).sum())
            print(f"cupy {cp.__version__} OK | device: {cp.cuda.runtime.getDeviceProperties(0)['name'].decode()}")
        except Exception as e:
            print("ERROR: CUDA GPU / cupy is not usable in this Python:", repr(e))
            print("Fix cupy first (python gpu_selfcheck.py), or pass --allow-cpu to run on the CPU (much slower).")
            return 2

    queue = []
    for j in jobs:
        t = tag_of(j)
        if os.path.exists(os.path.join(root, t, f"Results_{t}.csv")): continue
        script = os.path.join(HERE, f"run_{t}.py")
        if not os.path.exists(script): print("[missing script]", script); return 2
        queue.append((t, script, j[3], 0))
    print(f"{len(queue)} job(s) to run, {a.workers} at a time, outputs -> {root}   {gpu_status()}")

    base = dict(os.environ)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): base[k] = "1"
    base.update(PYTHONUNBUFFERED="1", LBM_OUT_SUFFIX=a.suffix, LBM_TARGET_PVI=str(a.target_pvi), LBM_MAX_ITER=str(int(a.max_iter)))
    if a.allow_cpu: base["LBM_USE_GPU"] = "0"
    running, ok, failed, blown = {}, [], [], []
    t0 = time.time(); last = 0.0
    try:
        while queue or running:
            while queue and len(running) < a.workers:
                t, script, fpre, tries = queue.pop(0)
                env = dict(base); env["LBM_FPRE_OVERRIDE"] = str(fpre)
                lf = open(os.path.join(root, "parallel_logs", f"{t}.log"), "ab")
                p = subprocess.Popen([sys.executable, script], cwd=HERE, env=env, stdout=lf, stderr=subprocess.STDOUT)
                running[t] = (p, lf, time.time(), script, fpre, tries); print(f"[start] {t}  (attempt {tries + 1}, FPRE {fpre})")
            for t in list(running):
                p, lf, ts, script, fpre, tries = running[t]
                rc = p.poll()
                if rc is None: continue
                lf.close(); del running[t]
                has_csv = os.path.exists(os.path.join(root, t, f"Results_{t}.csv"))
                if rc == 0 and has_csv:
                    ok.append(t)
                    _g, _term = last_progress(os.path.join(root, "parallel_logs", f"{t}.log"))
                    if _term == "NUMERICAL BLOW-UP":
                        blown.append(t); print(f"[DONE BUT NUMERICAL BLOW-UP] {t}  ({(time.time() - ts) / 3600:.2f} h) -- rows after the last finite one are INVALID; check the report")
                    else:
                        print(f"[done] {t}  ({(time.time() - ts) / 3600:.2f} h)")
                elif tries + 1 < a.retries + 1:
                    print(f"[crashed rc={rc}] {t} -> restarting from its checkpoint (attempt {tries + 2})"); queue.insert(0, (t, script, fpre, tries + 1))
                else:
                    failed.append(t); print(f"[FAILED] {t} after {tries + 1} attempts -> see {os.path.join(root, 'parallel_logs', t + '.log')}")
            if time.time() - last > 60:
                last = time.time()
                txt = status_table(root, jobs)
                open(os.path.join(root, "campaign_status.txt"), "w", encoding="utf-8").write(
                    f"{time.strftime('%Y-%m-%d %H:%M:%S')} | elapsed {(last - t0) / 3600:.2f} h | running {len(running)} | done {len(ok)} | failed {len(failed)} | queued {len(queue)} | {gpu_status()}\n{txt}\n")
                print(f"--- {(last - t0) / 3600:.2f} h | running {len(running)} | done {len(ok)} | failed {len(failed)} | queued {len(queue)} | {gpu_status()}")
            time.sleep(2)
    except KeyboardInterrupt:
        print("\nCtrl+C: stopping the runs (checkpoints are kept -- start again to resume) ...")
        for t, (p, lf, *_r) in running.items(): p.terminate()
        for t, (p, lf, *_r) in running.items():
            try: p.wait(timeout=30)
            except Exception: p.kill()
            lf.close()
        return 130
    print(f"\nAll jobs ended: {len(ok)} finished ({len(blown)} of them ended by NUMERICAL BLOW-UP: {blown}), {len(failed)} failed, {(time.time() - t0) / 3600:.2f} h.  Building the report ...")
    rc = subprocess.call([sys.executable, os.path.join(HERE, "campaign_report_v28.py"), "--root", root])
    return 1 if failed else rc


if __name__ == "__main__":
    sys.exit(main())
