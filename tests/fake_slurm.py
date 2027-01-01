#!/usr/bin/env python3
"""A tiny SLURM for tests/test_grind_plan.py: linked as sbatch, squeue, sacct, sinfo and scontrol, or called in-process.
Jobs are kept in $FAKE_SLURM/jobs.json: {id: {name, state, node, dep, comment, exit}}."""
import json
import os
import re
import sys
from pathlib import Path


def call(me: str, a: list[str], env) -> str:
    """The output of one command; SystemExit with a message if it fails."""
    root = Path(env["FAKE_SLURM"])
    db, out = root / "jobs.json", []
    jobs = json.loads(db.read_text()) if db.exists() else {}

    def opt(*names):
        return next((a[i + 1] for i, x in enumerate(a[:-1]) if x in names), "")

    if me == "sbatch":
        fail, jid = root / "fail_at", str(1000 + len(jobs))
        with open(root / "sent", "a") as f:
            f.write(json.dumps({"id": jid, "args": a, "env": {k: env.get(k) for k in (
                "GRIND_CHECKOUT", "GRIND_CONFIG", "SLURM_JOB_ID", "TMPDIR", "GRIND_CONTROL")}}) + "\n")
        jobs[jid] = {"name": opt("-J"), "state": "PENDING", "node": "", "dep": opt("-d"), "comment": "shape_grind", "exit": 0}
        db.write_text(json.dumps(jobs))
        if fail.exists() and fail.read_text() == opt("-J"):        # accepted by SLURM, but the answer never arrives
            fail.unlink()
            raise SystemExit("socket timed out")
        out = [jid]
    elif me == "squeue":
        for i, j in jobs.items():
            if j["state"] in ("PENDING", "RUNNING", "COMPLETING") and (opt("-t") != "R" or j["state"] == "RUNNING"):
                x = opt("-o")
                for k, v in {"%i": i, "%j": j["name"], "%T": j["state"], "%N": j["node"], "%E": j["dep"] or "(null)", "%k": j["comment"]}.items():
                    x = x.replace(k, v)
                out.append(x)
    elif me == "sacct":
        for i, j in jobs.items():
            if (i in opt("-j").split(",") or (opt("--name") and j["name"] == opt("--name"))) and not j.get("unlisted"):
                full = [i, j["state"] + (" by 1" if j["state"] == "CANCELLED" else ""), f"{j['exit']}:0", "01:00:00", j["node"] or "None assigned"]
                out.append(i if opt("-o") == "JobID" else "|".join(full))
    elif me == "sinfo":
        drained = env.get("FAKE_DRAINED", "").split()
        out = [f"{n}|{'drained' if n in drained else 'idle'}" if "%T" in opt("-o") else n for n in env["FAKE_NODES"].split()]
    elif me == "scontrol":
        m = re.fullmatch(r"(\w+)\[([\d,]+)\]", a[-1])
        out = [m[1] + x for x in m[2].split(",")] if m else a[-1].split(",")
    else:
        raise SystemExit(f"{me}: not faked")
    return "".join(x + "\n" for x in out)


if __name__ == "__main__":
    print(call(Path(sys.argv[0]).name, sys.argv[1:], os.environ), end="")
