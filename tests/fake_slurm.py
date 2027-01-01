#!/usr/bin/env python3
"""A tiny SLURM for tests/test_grind_plan.py: linked as sbatch, squeue, sacct, sinfo and scontrol.
Jobs are kept in $FAKE_SLURM/jobs.json: {id: {name, state, node, dep, comment, exit}}."""
import json
import os
import re
import sys
from pathlib import Path

me, a = Path(sys.argv[0]).name, sys.argv[1:]
db = Path(os.environ["FAKE_SLURM"]) / "jobs.json"
jobs = json.loads(db.read_text()) if db.exists() else {}


def opt(*names):
    return next((a[i + 1] for i, x in enumerate(a[:-1]) if x in names), "")


if me == "sbatch":
    fail = Path(os.environ["FAKE_SLURM"]) / "fail_at"
    jid = str(1000 + len(jobs))
    with open(db.parent / "sent", "a") as f:
        f.write(json.dumps({"id": jid, "args": a, "env": {k: os.environ.get(k) for k in (
            "GRIND_CHECKOUT", "GRIND_CONFIG", "SLURM_JOB_ID", "TMPDIR", "GRIND_CONTROL")}}) + "\n")
    lost = fail.exists() and fail.read_text() == opt("-J")
    jobs[jid] = {"name": opt("-J"), "state": "PENDING", "node": "", "dep": opt("-d"), "comment": "shape_grind", "exit": 0}
    db.write_text(json.dumps(jobs))
    if lost:                                     # accepted by SLURM, but the answer never arrives
        fail.unlink()
        sys.exit("socket timed out")
    print(jid)
elif me == "squeue":
    f = opt("-o")
    for i, j in jobs.items():
        if j["state"] in ("PENDING", "RUNNING", "COMPLETING"):
            out = f
            for k, v in {"%i": i, "%j": j["name"], "%T": j["state"], "%N": j["node"], "%E": j["dep"] or "(null)", "%k": j["comment"]}.items():
                out = out.replace(k, v)
            if opt("-t") != "R" or j["state"] == "RUNNING":
                print(out)
elif me == "sacct":
    for i, j in jobs.items():
        if i in opt("-j").split(",") or (opt("--name") and j["name"] == opt("--name")):
            if j.get("unlisted"):
                continue
            full = [i, j["state"] + (" by 1" if j["state"] == "CANCELLED" else ""), f"{j['exit']}:0", "01:00:00", j["node"] or "None assigned"]
            print(i if opt("-o") == "JobID" else "|".join(full))
elif me == "sinfo":
    drained = os.environ.get("FAKE_DRAINED", "").split()
    for n in os.environ["FAKE_NODES"].split():
        print(f"{n}|{'drained' if n in drained else 'idle'}" if "%T" in opt("-o") else n)
elif me == "scontrol":
    m = re.fullmatch(r"(\w+)\[([\d,]+)\]", a[-1])
    print("\n".join(m[1] + x for x in m[2].split(",")) if m else "\n".join(a[-1].split(",")))
else:
    sys.exit(f"{me}: not faked")
