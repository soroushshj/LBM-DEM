#!/usr/bin/env python3
"""Runs all 20 v30 cases (10 geometries x light/heavy) to PVI 5, N at a time, resuming any unfinished case.
usage: python run_campaign_v30.py [N_PARALLEL]      (default 1; on one GPU 2-3 is usually fastest)
Finished cases (summary.json present) are skipped; logs in outputs_v28_v30/logs/; status in outputs_v28_v30/campaign_status.txt"""
import os, sys, subprocess, time, json
HERE = os.path.dirname(os.path.abspath(__file__))
GEOMS = ["stag_circle__phi39", "stag_circle__phi29", "stag_circle__phi24", "stag_square__phi39", "stag_square__phi29",
         "stag_square__phi19", "elliptical__phi40", "elliptical__phi24", "random_circular__phi40", "random_circular__phi24"]
CASES = [(o, g) for g in GEOMS for o in ("light", "heavy")]
OUT = os.path.join(HERE, "outputs_v28_v30"); LOGS = os.path.join(OUT, "logs"); os.makedirs(LOGS, exist_ok=True)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1

def done(o, g): return os.path.exists(os.path.join(OUT, f"{o}__{g}", "summary.json"))
def status(running):
    lines = []
    for o, g in CASES:
        tag = f"{o}__{g}"
        if done(o, g): s = "DONE " + open(os.path.join(OUT, tag, "summary.json")).read().replace("\n", " ")
        elif tag in running: s = "running"
        else: s = "waiting"
        log = os.path.join(LOGS, tag + ".log")
        if os.path.exists(log) and not done(o, g):
            tail = [l for l in open(log, errors="ignore").read().splitlines() if "Step" in l or "Error" in l or "FAILURE" in l or "NaN" in l]
            if tail: s += " | " + tail[-1][:160]
        lines.append(f"{tag:34s} {s}")
    open(os.path.join(OUT, "campaign_status.txt"), "w").write(time.strftime("%Y-%m-%d %H:%M\n") + "\n".join(lines) + "\n")

todo = [c for c in CASES if not done(*c)]; running = {}
while todo or running:
    while todo and len(running) < N:
        o, g = todo.pop(0); tag = f"{o}__{g}"
        running[tag] = subprocess.Popen([sys.executable, "-u", os.path.join(HERE, "run_case_v30.py"), o, g],
                                        stdout=open(os.path.join(LOGS, tag + ".log"), "a"), stderr=subprocess.STDOUT, cwd=HERE)
        print("started", tag, flush=True)
    for tag, p in list(running.items()):
        if p.poll() is not None:
            print("finished", tag, "exit code", p.returncode, flush=True); running.pop(tag)
    status(running); time.sleep(30)
status({}); print("campaign finished; see", os.path.join(OUT, "campaign_status.txt"))
