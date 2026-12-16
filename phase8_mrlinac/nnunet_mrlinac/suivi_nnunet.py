# -*- coding: utf-8 -*-
"""Follow-up of experiment N (protocol PROTOCOLE_NNUNET.md, section 7 bis). Every 10 minutes : status and fetch of the
finished notebooks (launch_nnunet.py --fetch), then push of the second session of every fold whose first session is
complete, fetched and checked (the launcher refuses otherwise). Stops on any notebook in error or cancelled, on a
refused push, or when the five second sessions are complete. Pushes nothing else ; changes no parameter.

    .venv\Scripts\python.exe -u phase8_mrlinac/nnunet_mrlinac/suivi_nnunet.py
"""
import csv
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
L = [sys.executable, str(HERE / "launch_nnunet.py")]


def plan():
    return {r["job"]: r for r in csv.DictReader(open(HERE / "runs_plan_nnunet.csv", encoding="utf-8"))}


while True:
    r = subprocess.run(L + ["--fetch"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    by = plan()
    full = {k: v for k, v in by.items() if k != "smoke"}
    st = {k: v["statut"] for k, v in full.items()}
    print(time.strftime("%d/%m %H:%M"), " ".join(f"{k[3:]}={v}" for k, v in st.items()), flush=True)
    bad = [k for k, v in st.items() if v in ("error", "cancel_acknowledged", "cancelled", "echec_push")]
    if bad:
        print("STOP : notebooks in error, cancelled or refused :", bad, flush=True)
        print(r.stdout[-1500:], flush=True)
        sys.exit(1)
    if all(st[f"nn-f{k}-p2"] == "complete" for k in range(5)):
        print("DONE : the five folds are complete and fetched", flush=True)
        sys.exit(0)
    todo = [f"nn-f{k}-p2" for k in range(5) if st[f"nn-f{k}-p1"] == "complete" and st[f"nn-f{k}-p2"] == "a_lancer"]
    if todo:
        p = subprocess.run(L + ["--push", "--jobs", ",".join(todo)], capture_output=True, text=True, encoding="utf-8",
                           errors="replace")
        print(p.stdout[-1200:], flush=True)
        if "REFUS" in p.stdout:
            print("STOP : push of part 2 refused", flush=True)
            sys.exit(1)
    time.sleep(600)
