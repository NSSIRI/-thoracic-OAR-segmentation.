# -*- coding: utf-8 -*-
"""Pilot rule of PROTOCOLE_DOSE_PLAN.md (section 4) : on the three pilot cases, the plan optimised on the reference
contours must give D95 of the target >= 90 % of D50 (primary threshold). While a case fails, b then a are halved in
turn (b, a, b, a, ...), the pilot notebook is pushed again and read. Only the target coverage is read here ; no
comparison between contour sets. Writes regle_pilote_journal.csv ; the retained values stay in launch_dose_plan.py.

    .venv\Scripts\python.exe -u phase8_mrlinac/dose_plan/regle_pilote.py
"""
import csv
import re
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
L = HERE / "launch_dose_plan.py"
RUN = [sys.executable, str(L)]
LOG = HERE / "regle_pilote_journal.csv"


def weights():
    m = re.search(r"(?m)^A_NORMAL, B_OAR = ([\d.e-]+), ([\d.e-]+)", L.read_text(encoding="utf-8"))
    return float(m.group(1)), float(m.group(2))


def read():
    i = pd.read_csv(HERE / "kaggle_outputs" / "pilot" / "dose_plan" / "plan_info_per_case.csv")
    x = i[(i.threshold == 0.8) & (i.plan == "OAR = reference")]
    assert len(x) == 3 and (x.status == "ok").all(), x
    return float(x.a.iloc[0]), float(x.b.iloc[0]), sorted((x.target_d95 / 70).round(4))


rows = list(csv.DictReader(open(LOG, encoding="utf-8"))) if LOG.exists() else []
for step in range(max(0, len(rows) - 1), 12):
    a, b, cov = read()
    if (a, b) != weights():                                   # weights already halved, notebook not rerun yet
        rows, (a, b), resume = rows[:step + 1], weights(), True
    else:
        resume = False
    ok = min(cov) >= 0.90 and not resume
    if not resume:
      rows = rows[:step]
      rows.append({"etape": step, "a": a, "b": b, "d95_sur_d50_des_3_cas": " / ".join(f"{c:.3f}" for c in cov), "reussi": ok})
      with open(LOG, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
      print(rows[-1], flush=True)
    if ok:
        print(f"PILOT RULE SATISFIED : a = {a}, b = {b}", flush=True)
        sys.exit(0)
    if not resume:
        a, b = (a, b / 2) if step % 2 == 0 else (a / 2, b)
    s = re.sub(r"(?m)^A_NORMAL, B_OAR = [\d.e-]+, [\d.e-]+", f"A_NORMAL, B_OAR = {a!r}, {b!r}", L.read_text(encoding="utf-8"), count=1)
    L.write_text(s, encoding="utf-8")
    p = subprocess.run(RUN + ["--push", "--job", "pilot"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if "successfully pushed" not in p.stdout:
        print("STOP : push refused\n" + p.stdout[-800:], flush=True)
        sys.exit(1)
    time.sleep(120)
    while True:
        st = subprocess.run(RUN + ["--status", "--job", "pilot"], capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
        if re.search(r"pilot : (complete|error|cancel)", st):
            break
        time.sleep(120)
    if "pilot : complete" not in st:
        print("STOP : pilot notebook in error", flush=True)
        sys.exit(1)
    subprocess.run(RUN + ["--fetch", "--job", "pilot"], capture_output=True, text=True, encoding="utf-8", errors="replace")
print("STOP : rule not satisfied after 12 steps", flush=True)
sys.exit(1)
