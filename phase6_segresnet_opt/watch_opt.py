#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Waits for phase-6 Kaggle jobs, fetches their outputs when they finish, then exits (one event for the caller).

    python phase6_segresnet_opt/watch_opt.py <job1,job2,...> [--with-zip] [--stop-on-error] [--poll 300]

Exits when every listed job is finished (complete / error / cancelled), or at the first error with --stop-on-error,
or after 13 h. Nothing is relaunched automatically. Reads and updates runs_plan_opt.csv through launch_opt.py.
"""
import importlib.util
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("lo", HERE / "launch_opt.py")
lo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lo)
DONE = ("complete", "error", "cancel_acknowledged", "cancelled")


def main():
    names = [s for s in sys.argv[1].split(",") if s]
    with_zip = "--with-zip" in sys.argv
    stop_on_error = "--stop-on-error" in sys.argv
    poll = int(sys.argv[sys.argv.index("--poll") + 1]) if "--poll" in sys.argv else 300
    t0 = time.time()
    while True:
        jobs = lo.plan()
        by = {j["job"]: j for j in jobs}
        pending, failed = [], []
        for n in names:
            j = by[n]
            if j["statut"] in DONE:
                if j["statut"] != "complete":
                    failed.append(n)
                continue
            st = lo.status_of(j)
            if st in DONE:
                j["statut"], j["date_fin"] = st, time.strftime("%Y-%m-%d %H:%M")
                print(f"{time.strftime('%H:%M')} {n} : {st} ({j['kernel_id']})", flush=True)
                lo.fetch(j, with_zip and st == "complete")
                if st != "complete":
                    failed.append(n)
            else:
                if st in ("running", "queued"):
                    j["statut"] = st
                pending.append(n)
        lo.save(jobs)
        if not pending or (failed and stop_on_error) or time.time() - t0 > 13 * 3600:
            print(f"{time.strftime('%Y-%m-%d %H:%M')} | finished : {[n for n in names if n not in pending]} | "
                  f"running : {pending} | failed : {failed}", flush=True)
            return
        time.sleep(poll)


if __name__ == "__main__":
    main()
